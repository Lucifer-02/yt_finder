import tempfile
import unittest
from pathlib import Path

from video_search.cache import EmbeddingStore, lexical_signature
from video_search.documents import validate_windowing


def doc(text, video):
    return {"video_id": video, "title": "", "text": text, "description": ""}


class LexicalCacheIsolationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = str(Path(self.tmp.name) / "search.sqlite3")
        self.docs = [doc("hố đen vũ trụ", "a"), doc("nấu ăn", "b"), doc("hố đen", "c")]

    def open(self):
        store = EmbeddingStore(self.path)
        self.addCleanup(store.close)
        return store

    def test_state_written_by_the_previous_release_does_not_mark_this_index_fresh(
        self,
    ):
        # 0.2.0 saved "lexical-v5" for its own v4 tables with this very fingerprint.
        old = self.open()
        old.db.execute(
            "INSERT INTO search_state VALUES('lexical-v5',?)",
            (lexical_signature(self.docs),),
        )
        old.db.commit()
        old.close()

        scores = self.open().lexical_scores("ho den", self.docs).tolist()
        self.assertGreater(scores[0], 0)
        self.assertEqual(scores[1], 0.0)

    def test_older_tables_and_state_are_left_untouched(self):
        store = self.open()
        store.db.execute(
            "CREATE TABLE lexical_rows_v4 (id INTEGER PRIMARY KEY, "
            "key TEXT NOT NULL UNIQUE, position INTEGER NOT NULL)"
        )
        store.db.execute("INSERT INTO lexical_rows_v4(key,position) VALUES('old',0)")
        store.db.execute("INSERT INTO search_state VALUES('lexical-v4','old')")
        store.db.commit()
        store.lexical_scores("ho den", self.docs)
        self.assertEqual(
            store.db.execute("SELECT key FROM lexical_rows_v4").fetchall(), [("old",)]
        )
        self.assertEqual(
            store.db.execute(
                "SELECT value FROM search_state WHERE name='lexical-v4'"
            ).fetchone()[0],
            "old",
        )


class WindowingValidationTests(unittest.TestCase):
    def test_validate_windowing_accepts_and_rejects(self):
        validate_windowing(60, 30)
        validate_windowing(30.0, 30.0)
        for window, stride in (
            (0, 0),
            (60, 0),
            (30, 40),
            (float("nan"), 1),
            (1, float("inf")),
        ):
            with (
                self.subTest(window=window, stride=stride),
                self.assertRaisesRegex(ValueError, "stride"),
            ):
                validate_windowing(window, stride)


if __name__ == "__main__":
    unittest.main()
