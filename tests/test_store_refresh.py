"""Direct-mode refresh replaces other tracks of the requested language family."""

import contextlib
import io
import sqlite3
import tempfile
import unittest
from pathlib import Path
from typing import cast
from unittest.mock import Mock

from transcript_collector.contracts import Channel, Segment, Video
from transcript_collector.pipeline import index_video
from transcript_collector.store import TranscriptStore

VIDEO = Video("vid", "UCtest", "Video")


class StoreRefreshTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = TranscriptStore(str(Path(tmp.name) / "t.sqlite3"))
        self.addCleanup(self.store.close)
        self.store.save_channel(Channel("UCtest", "K", "https://youtube.com/c/UCtest"))

    def put(self, language, mode, text, source="youtube", requested=None):
        self.store.save_video(
            VIDEO,
            source,
            "" if source == "youtube" else "cfg",
            [Segment(text, 0, 1)],
            language=language,
            source_mode=mode,
            requested_language=requested,
        )

    def keys(self, table="transcripts"):
        return sorted(
            tuple(r)
            for r in self.store.db.execute(
                f"SELECT DISTINCT language,source,source_mode FROM {table}"
            )
        )

    def texts(self):
        return sorted(
            tuple(r)
            for r in self.store.db.execute(
                "SELECT language,source_mode,text FROM transcript_parts"
            )
        )

    def test_manual_replaced_by_auto_generated(self):
        self.put("vi", "manual", "old", requested="vi")
        self.put("vi", "auto_generated", "new", requested="vi")
        self.assertEqual(self.keys(), [("vi", "youtube", "auto_generated")])
        self.assertEqual(self.keys("transcript_parts"), self.keys())
        self.assertEqual(self.texts(), [("vi", "auto_generated", "new")])
        self.assertTrue(self.store.cached("vid", "youtube", "", language="vi"))

    def test_regional_variant_replaced_under_requested_en(self):
        self.put("en-US", "manual", "old", requested="en")
        self.put("en", "manual", "new", requested="en")
        self.assertEqual(self.texts(), [("en", "manual", "new")])
        self.assertEqual(self.keys(), [("en", "youtube", "manual")])

    def test_requested_regional_language_is_strict(self):
        self.put("en", "manual", "plain")
        self.put("en-US", "manual", "us", requested="en-US")
        self.assertEqual(
            self.texts(), [("en", "manual", "plain"), ("en-US", "manual", "us")]
        )

    def test_generate_and_other_language_preserved(self):
        self.put("vi", "whisper", "gen", source="generate")
        self.put("en", "manual", "english", requested="en")
        self.put("vi", "manual", "old", requested="vi")
        self.put("vi", "auto_generated", "new", requested="vi")
        self.assertEqual(
            self.texts(),
            [
                ("en", "manual", "english"),
                ("vi", "auto_generated", "new"),
                ("vi", "whisper", "gen"),
            ],
        )

    def test_without_requested_language_nothing_extra_deleted(self):
        self.put("vi", "manual", "old")
        self.put("vi", "auto_generated", "new")
        self.assertEqual(len(self.texts()), 2)

    def test_failure_keeps_old_rows(self):
        self.put("vi", "manual", "old", requested="vi")
        bad = Segment("x", float("nan"), 1)
        with self.assertRaises(ValueError):
            self.store.save_video(
                VIDEO,
                "youtube",
                "",
                [bad],
                language="vi",
                source_mode="auto_generated",
                requested_language="vi",
            )
        self.assertEqual(self.texts(), [("vi", "manual", "old")])

    def test_exception_inside_transaction_rolls_back_deletions(self):
        self.put("vi", "manual", "old", requested="vi")

        # Force failure after the deletes: duplicate-position style insert error.
        original = self.store.db.executemany

        def failing(sql, rows):
            if "transcript_parts" in sql and "INSERT" in sql:
                raise RuntimeError("disk")
            return original(sql, rows)

        class DbProxy:
            def __init__(self, db):
                self._db = db

            def __getattr__(self, name):
                return getattr(self._db, name)

            def __enter__(self):
                return self._db.__enter__()

            def __exit__(self, *a):
                return self._db.__exit__(*a)

            executemany = staticmethod(failing)

        real = self.store.db
        self.store.db = cast(sqlite3.Connection, DbProxy(real))
        try:
            with self.assertRaises(RuntimeError):
                self.put("vi", "auto_generated", "new", requested="vi")
        finally:
            self.store.db = real
        self.assertEqual(self.texts(), [("vi", "manual", "old")])
        self.assertEqual(self.keys(), [("vi", "youtube", "manual")])

    def test_pipeline_refresh_passes_requested_language(self):
        self.put("vi", "manual", "old", requested="vi")
        source = Mock(transcript_mode="auto_generated", transcript_language="vi")
        source.transcript.return_value = [Segment("new", 0, 1)]
        with contextlib.redirect_stderr(io.StringIO()):
            counts = index_video(
                source, self.store, VIDEO, "vi", refresh=True, mode="direct"
            )
        self.assertEqual(counts["indexed"], 1)
        self.assertEqual(self.texts(), [("vi", "auto_generated", "new")])


if __name__ == "__main__":
    unittest.main()
