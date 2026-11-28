import contextlib
import unittest

from tests.test_search import window
from video_search.cache import EmbeddingStore
from video_search.lexical import (
    accented_tokens,
    canonical,
    folded_tokens,
    fts_expression,
    is_accented,
)


class CanonicalTests(unittest.TestCase):
    def test_tone_moves_to_second_vowel(self):
        for old, new in [
            ("hòa", "hoà"),
            ("Hòa", "hoà"),
            ("thủy", "thuỷ"),
            ("khỏe", "khoẻ"),
            ("hóa", "hoá"),
            ("hoạ", "hoạ"),
            ("họa", "hoạ"),
            ("thùy", "thuỳ"),
        ]:
            self.assertEqual(canonical(old), new)

    def test_other_syllables_unchanged(self):
        for word in ["hoàng", "quý", "thuyền", "hoà", "khoẻ", "ngoằn", "tôi", "gần"]:
            self.assertEqual(canonical(word), word)
        self.assertEqual(canonical("Hòa bình, thủy"), "hoà bình, thuỷ")

    def test_decomposed_input_is_normalized(self):
        self.assertEqual(canonical("hòa"), "hoà")

    def test_tokens(self):
        self.assertEqual(accented_tokens("Ung thư, gần"), ["ung", "thư", "gần"])
        self.assertEqual(
            folded_tokens("Ung thư, đau gần"), ["ung", "thu", "dau", "gan"]
        )

    def test_is_accented(self):
        self.assertTrue(is_accented("gần"))
        self.assertTrue(is_accented("đau"))
        self.assertFalse(is_accented("gan nhiem mo"))
        self.assertFalse(is_accented("NAD+"))


class ExpressionTests(unittest.TestCase):
    def test_hybrid(self):
        self.assertEqual(
            fts_expression("ung thư", False),
            'accented : "ung thư" OR accented : "ung" OR accented : "thư"',
        )
        self.assertEqual(
            fts_expression("gan nhiem", False),
            'folded : "gan nhiem" OR folded : "gan" OR folded : "nhiem"',
        )
        self.assertEqual(fts_expression("gần", False), 'accented : "gần"')
        self.assertEqual(fts_expression("!!!", False), "")

    def test_keyword(self):
        self.assertEqual(
            fts_expression('"ung thư" máu', True),
            'accented : "ung thư" AND accented : "máu"',
        )
        self.assertEqual(
            fts_expression("gan nhiem", True), 'folded : "gan" AND folded : "nhiem"'
        )
        with self.assertRaises(ValueError):
            fts_expression('"gần', True)
        self.assertEqual(fts_expression("--", True), "")


class IndexTests(unittest.TestCase):
    def setUp(self):
        self.store = EmbeddingStore(":memory:")
        self.addCleanup(self.store.close)

    def test_accented_query_is_sensitive_and_plain_is_loose(self):
        docs = [window("gần nhà", "a"), window("gan nhiễm", "b"), window("gắn", "c")]
        loose = self.store.lexical_scores("gan", docs)
        self.assertEqual([s > 0 for s in loose], [True, True, True])
        strict = self.store.lexical_scores("gần", docs)
        self.assertEqual([s > 0 for s in strict], [True, False, False])
        liver = self.store.lexical_scores("gản", docs)
        self.assertEqual(liver.tolist(), [0.0, 0.0, 0.0])

    def test_tone_placement_variants_match(self):
        docs = [window("hoà bình", "a")]
        self.assertGreater(self.store.lexical_scores("hòa", docs)[0], 0)

    def test_bigram_phrase_outranks_scattered_terms(self):
        docs = [
            window("ung thư gan", "a"),
            window("ung bướu và thư giãn", "b"),
        ]
        scores = self.store.lexical_scores("ung thư", docs)
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], 0)

    def test_keyword_and_with_accents(self):
        docs = [
            window("gan nhiễm mỡ", "a"),
            window("gan nhiễm", "b"),
            window("gần nhiễm mỡ", "c"),
        ]
        scores = self.store.lexical_scores("gan nhiễm mỡ", docs, keyword_query=True)
        self.assertEqual([s > 0 for s in scores], [True, False, False])

    def test_old_tables_are_left_intact(self):
        with contextlib.closing(EmbeddingStore(":memory:")) as store:
            store.db.execute("CREATE VIRTUAL TABLE lexical_windows USING fts5(text)")
            store.db.execute("INSERT INTO lexical_windows(rowid,text) VALUES(1,'cu')")
            store.db.execute("CREATE TABLE lexical_rows(id INTEGER, key TEXT)")
            store.db.execute("INSERT INTO lexical_rows VALUES(1,'k')")
            store.db.commit()
            store.lexical_scores("gần", [window("gần nhà", "a")])
            self.assertEqual(
                store.db.execute("SELECT count(*) FROM lexical_windows").fetchone()[0],
                1,
            )
            self.assertEqual(
                store.db.execute("SELECT count(*) FROM lexical_rows").fetchone()[0], 1
            )


if __name__ == "__main__":
    unittest.main()
