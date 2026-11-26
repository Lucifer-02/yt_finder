import tempfile
import unittest
from pathlib import Path

from video_search.cache import EmbeddingStore, bigrams, fold_text, tokens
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

    def test_legacy_row_table_mutation_does_not_corrupt_v3_index(self):
        store = self.open()
        expected = store.lexical_scores("ho den", self.docs).tolist()
        self.assertGreater(expected[0], 0)
        self.assertEqual(expected[1], 0.0)
        store.close()

        # Simulate older code rewriting the legacy row-mapping table and state.
        legacy = EmbeddingStore(self.path)
        legacy.db.execute(
            "CREATE TABLE lexical_rows (id INTEGER PRIMARY KEY, "
            "key TEXT NOT NULL UNIQUE, position INTEGER NOT NULL)"
        )
        for key in ("x", "y", "z"):
            legacy.db.execute(
                "INSERT INTO lexical_rows(key,position) VALUES(?,0)", (key,)
            )
        legacy.db.execute(
            "INSERT OR REPLACE INTO search_state VALUES('lexical-v2','legacy')"
        )
        legacy.db.commit()
        legacy.close()

        store = self.open()
        self.assertEqual(store.lexical_scores("ho den", self.docs).tolist(), expected)
        self.assertEqual(
            store.lexical_scores("ho den", self.docs, keyword_query=True).tolist()[1],
            0.0,
        )
        # Legacy state and rows were left untouched by the new code.
        self.assertEqual(
            store.db.execute("SELECT count(*) FROM lexical_rows").fetchone()[0], 3
        )
        self.assertEqual(
            store.db.execute(
                "SELECT value FROM search_state WHERE name='lexical-v2'"
            ).fetchone()[0],
            "legacy",
        )

    def test_stale_v3_state_from_shared_table_version_is_rebuilt(self):
        store = self.open()
        expected = store.lexical_scores("ho den", self.docs).tolist()
        store.close()

        # Cache as left by an older build: previous state key and stale v4 rows.
        buggy = EmbeddingStore(self.path)
        buggy.db.execute("DELETE FROM lexical_rows_v4")
        buggy.db.execute("DELETE FROM search_state WHERE name LIKE 'lexical-v5%'")
        buggy.db.execute(
            "INSERT INTO search_state VALUES('lexical-v4','stale-fingerprint')"
        )
        buggy.db.commit()
        buggy.close()

        store = self.open()
        self.assertEqual(store.lexical_scores("ho den", self.docs).tolist(), expected)


class TokenFoldingTests(unittest.TestCase):
    def test_tokens_match_recorded_output_for_vietnamese_and_compatibility_forms(self):
        # Expected values were recorded from the pre-refactor implementation.
        for text, expected in (
            ("Đường Đi Của Nắng", ["duong", "di", "cua", "nang"]),
            ("đại học Bách Khoa", ["dai", "hoc", "bach", "khoa"]),
            ("Hố đen vũ trụ", ["ho", "den", "vu", "tru"]),
            ("ﬁnance ＡＢＣ café ñandú", ["finance", "abc", "cafe", "nandu"]),
            ("Ǆ Ǳ ǆ", ["dz", "dz", "dz"]),
            ("e\u0301 caf\u00e9 Việt Nam!", ["e", "cafe", "viet", "nam"]),
            ("ß STRASSE İstanbul", ["ss", "strasse", "istanbul"]),
            ("Đ-đ_x 123", ["d", "d_x", "123"]),
        ):
            with self.subTest(text=text):
                self.assertEqual(tokens(text), expected)

    def test_fold_text_is_the_per_token_rule(self):
        self.assertEqual(fold_text("Đường"), "duong")
        self.assertEqual(fold_text("nam!"), "nam!")
        self.assertEqual(fold_text("d-d_x"), "d-d_x")

    def test_bigrams_are_adjacent_ordered_pairs_with_repeats(self):
        self.assertEqual(bigrams([]), [])
        self.assertEqual(bigrams(["a"]), [])
        self.assertEqual(
            bigrams(["a", "b", "a", "b"]), [("a", "b"), ("b", "a"), ("a", "b")]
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
