"""Reranker option validation, cache aliasing guards and search concurrency messages."""

import contextlib
import hashlib
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from tests.sqlite_fixture import SQLiteFixture
from video_search.cache import EmbeddingStore
from video_search.models import DEFAULT_RERANKER, RERANKERS
from video_search.search import search
from yt_cli.search_session import SearchSession
from yt_web.config import WebConfig
from yt_web.http import create_http_app
from yt_workflows.search_config import SearchConfig

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {"X-YT-Request": "1"}


class RerankerOptionTests(unittest.TestCase):
    def test_config_rejects_custom_reranker_when_rerank_is_off_or_not_hybrid(self):
        for mode, rerank, reranker in (
            ("hybrid", False, "mmarco"),
            ("hybrid", False, RERANKERS["mmarco"]),
            ("keyword", None, "mmarco"),
            ("semantic", None, RERANKERS["mmarco"]),
            ("exact", True, "bge-m3"),
        ):
            config = SearchConfig(mode=mode, rerank=rerank, reranker=reranker)
            with self.subTest(config=config), self.assertRaises(ValueError):
                config.validate()

    def test_config_compares_normalized_default_reranker(self):
        for mode, rerank, reranker in (
            ("hybrid", False, "bge-m3"),
            ("hybrid", False, DEFAULT_RERANKER),
            ("keyword", None, DEFAULT_RERANKER),
            ("hybrid", None, "mmarco"),
        ):
            config = SearchConfig(mode=mode, rerank=rerank, reranker=reranker)
            with self.subTest(config=config):
                config.validate()

    def test_one_shot_search_rejects_ignored_reranker_before_loading_models(self):
        cache = MagicMock()
        for mode, rerank, reranker in (
            ("hybrid", False, "mmarco"),
            ("keyword", None, RERANKERS["mmarco"]),
        ):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                search(
                    [], cache, "query", mode=mode, rerank=rerank, reranker_name=reranker
                )
        cache.assert_not_called()


class CacheDatabaseGuardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "transcripts.sqlite3"
        self.other = self.root / "other.sqlite3"
        for path in (self.source, self.other):
            with contextlib.closing(SQLiteFixture(path)) as fixture, fixture.db:
                fixture.db.executescript(
                    "INSERT INTO channels VALUES('c','channel','url');"
                )

    def digest(self, path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def tables(self, path: Path) -> set[str]:
        with contextlib.closing(sqlite3.connect(path)) as db:
            return {
                row[0]
                for row in db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }

    def test_core_and_cli_session_refuse_transcript_database_as_cache(self):
        before, tables = self.digest(self.other), self.tables(self.other)
        config = SearchConfig(
            db=str(self.source), search_db=str(self.other), mode="keyword"
        )
        with self.assertRaisesRegex(ValueError, "transcript database"):
            SearchSession(config)
        with self.assertRaisesRegex(ValueError, "transcript database"):
            EmbeddingStore(str(self.other))
        self.assertEqual(self.digest(self.other), before)
        self.assertEqual(self.tables(self.other), tables)

    def test_core_accepts_missing_empty_and_existing_cache_files(self):
        empty = self.root / "empty.sqlite3"
        empty.touch()
        existing = self.root / "cache.sqlite3"
        with contextlib.closing(sqlite3.connect(existing)) as db, db:
            db.execute("CREATE TABLE search_state (name TEXT PRIMARY KEY, value TEXT)")
        for cache in (self.root / "missing.sqlite3", empty, existing):
            with self.subTest(cache=cache.name):
                SearchConfig(db=str(self.source), search_db=str(cache)).validate()
        self.assertFalse((self.root / "missing.sqlite3").exists())


class FakeSearch:
    def __init__(self):
        self.model_lock = threading.RLock()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False
        self.calls = []

    def search_with_options(self, query, options):
        self.calls.append((query, options))
        if self.block:
            self.entered.set()
            self.release.wait(5)
        return []

    def close(self):
        pass


class WebSearchGuardTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = WebConfig(
            ROOT,
            self.root / "transcripts.sqlite3",
            self.root / "search.sqlite3",
            self.root / "web.sqlite3",
        )
        self.other = self.root / "other.sqlite3"
        with contextlib.closing(SQLiteFixture(self.other)) as fixture, fixture.db:
            fixture.db.execute("INSERT INTO channels VALUES('c','channel','url')")
        self.search = FakeSearch()
        self.app = create_http_app(
            self.config,
            search_gateway=self.search,
            collector_factory=lambda: MagicMock(),
        )
        self.client = TestClient(self.app)

    def post(self, **fields):
        return self.client.post(
            "/api/search",
            json={"query": "caption", "mode": "keyword", **fields},
            headers=HEADERS,
        )

    def test_web_rejects_transcript_database_as_cache_without_writing(self):
        before = hashlib.sha256(self.other.read_bytes()).hexdigest()
        with self.client:
            response = self.post(search_db=str(self.other))
        self.assertEqual(response.status_code, 400, response.text)
        self.assertIn("transcript", response.json()["detail"])
        self.assertEqual(self.search.calls, [])
        self.assertEqual(hashlib.sha256(self.other.read_bytes()).hexdigest(), before)

    def test_web_rejects_known_collection_database_as_cache(self):
        # A collection job's custom db is an input even if it holds no tables yet.
        empty = self.root / "collection.sqlite3"
        with self.client:
            self.app.state.jobs.store.create(
                {"target": "x", "mode": "direct", "db": str(empty)}
            )
            response = self.post(search_db=str(empty))
        self.assertEqual(response.status_code, 400, response.text)
        self.assertEqual(self.search.calls, [])
        self.assertFalse(empty.exists())

    def test_web_accepts_separate_cache_and_default_reranker_values(self):
        with self.client:
            fresh = self.root / "fresh.sqlite3"
            self.assertEqual(self.post(search_db=str(fresh)).status_code, 200)
            ok = self.client.post(
                "/api/search",
                json={
                    "query": "caption",
                    "mode": "hybrid",
                    "rerank": False,
                    "reranker": "bge-m3",
                },
                headers=HEADERS,
            )
            self.assertEqual(ok.status_code, 200, ok.text)

    def test_concurrent_search_message_differs_from_generate_message(self):
        self.search.block = True
        with self.client:
            first = []
            thread = threading.Thread(target=lambda: first.append(self.post()))
            thread.start()
            try:
                self.assertTrue(self.search.entered.wait(5))
                second = self.post()
            finally:
                self.search.release.set()
                thread.join(5)
            self.assertEqual(first[0].status_code, 200)
            self.assertEqual(second.status_code, 409)
            self.assertIn("tìm kiếm khác", second.json()["detail"])
            self.assertNotIn("generate", second.json()["detail"])
            self.search.block = False

            held, done = threading.Event(), threading.Event()

            def hold_model():
                with self.search.model_lock:
                    held.set()
                    done.wait(5)

            holder = threading.Thread(target=hold_model)
            holder.start()
            try:
                self.assertTrue(held.wait(5))
                blocked = self.post()
            finally:
                done.set()
                holder.join(5)
            self.assertEqual(blocked.status_code, 409)
            self.assertIn("generate", blocked.json()["detail"])
            self.assertNotIn("tìm kiếm khác", blocked.json()["detail"])
            # The request slot is released after both rejections.
            self.assertEqual(self.post().status_code, 200)


if __name__ == "__main__":
    unittest.main()
