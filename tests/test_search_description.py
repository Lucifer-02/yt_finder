"""Regression tests for video-level description handling and window geometry checks."""

import math
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from tests.fakes import fake_model
from tests.test_search import window
from video_search.cache import EmbeddingStore, tokenize_window
from video_search.config import SearchConfig
from video_search.documents import (
    TranscriptSegment,
    VideoTranscript,
    windows_for_video,
)
from video_search.search import (
    SearchEngine,
    _moment_query,
    _refine_moment_start,
    description_prior,
)


def video(segments, description=""):
    return VideoTranscript(
        video_id="vid",
        channel_id="c",
        channel_title="channel",
        title="title",
        description=description,
        transcript_source="youtube",
        source_mode="manual",
        language="vi",
        transcript_config="",
        segments=tuple(segments),
    )


class DescriptionLexicalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = EmbeddingStore(str(Path(self.tmp.name) / "search.sqlite3"))
        self.addCleanup(self.cache.close)

    def test_description_is_not_indexed_in_window_columns(self):
        columns = tokenize_window(
            window("nội dung", "v", title="Tiêu đề", description="chỉ trong mô tả")
        )
        self.assertEqual(len(columns), 4)
        self.assertNotIn("mô", " ".join(columns))

    def test_description_only_term_matches_no_window_in_either_lexical_mode(self):
        description = "Chuyên đề sirtuin độc quyền"
        docs = [
            window(
                f"đoạn số {i} nói chuyện khác",
                "long",
                start=30 * i,
                description=description,
            )
            for i in range(6)
        ]
        docs.append(window("sirtuin trong lời nói", "short", description=""))
        for keyword in (False, True):
            scores = self.cache.lexical_scores(
                "sirtuin", docs, keyword_query=keyword
            ).tolist()
            self.assertEqual(scores[:6], [0.0] * 6, keyword)
            self.assertGreater(scores[6], 0.0, keyword)

    def test_description_does_not_change_transcript_bm25_scores(self):
        base = [window("kháng insulin", "a"), window("nấu ăn", "b")]
        described = [
            {**base[0], "description": "kháng insulin kháng insulin"},
            {**base[1], "description": "kháng insulin"},
        ]
        plain = self.cache.lexical_scores("kháng insulin", base).tolist()
        with_description = self.cache.lexical_scores(
            "kháng insulin", described
        ).tolist()
        self.assertEqual(plain, with_description)

    def test_previous_description_index_tables_and_state_are_left_untouched(self):
        # Table layout left behind by the previous release; this build never creates it.
        self.cache.db.execute(
            "CREATE TABLE lexical_rows_v3 (id INTEGER PRIMARY KEY, "
            "key TEXT NOT NULL UNIQUE, position INTEGER NOT NULL)"
        )
        self.cache.db.execute(
            "INSERT INTO lexical_rows_v3(key,position) VALUES('old',0)"
        )
        self.cache.db.execute(
            "INSERT OR REPLACE INTO search_state VALUES('lexical-v4','old-fingerprint')"
        )
        self.cache.db.commit()
        self.cache.lexical_scores("insulin", [window("insulin", "a")])
        self.assertEqual(
            self.cache.db.execute("SELECT key FROM lexical_rows_v3").fetchall(),
            [("old",)],
        )
        self.assertEqual(
            self.cache.db.execute(
                "SELECT value FROM search_state WHERE name='lexical-v4'"
            ).fetchone()[0],
            "old-fingerprint",
        )
        self.assertIsNotNone(
            self.cache.db.execute(
                "SELECT value FROM search_state WHERE name='lexical-v5'"
            ).fetchone()
        )


class DescriptionPriorTests(unittest.TestCase):
    def test_prior_is_rank_based_and_mean_neutral(self):
        reward, neutral = description_prior(np.array([0.2, 0.9, 0.5], dtype=np.float32))
        self.assertGreater(reward[1], reward[2])
        self.assertGreater(reward[2], reward[0])
        self.assertAlmostEqual(neutral, float(reward.mean()))
        self.assertLess(reward[2] - neutral, reward[1] - neutral)

    def test_positive_cosine_alone_gives_no_reward_over_no_description(self):
        # One described video: positive cosine must not beat an undescribed video.
        reward, neutral = description_prior(np.array([0.6], dtype=np.float32))
        self.assertEqual(float(reward[0]), neutral)
        # Negative cosines are ranked the same way (no absolute threshold).
        reward, neutral = description_prior(np.array([-0.4, -0.1], dtype=np.float32))
        self.assertGreater(reward[1], reward[0])

    def test_empty_prior(self):
        reward, neutral = description_prior(np.empty(0, dtype=np.float32))
        self.assertEqual((len(reward), neutral), (0, 0.0))

    def test_hybrid_does_not_prefer_a_described_video_over_an_undescribed_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = EmbeddingStore(str(Path(tmp) / "search.sqlite3"))
            self.addCleanup(cache.close)
            model = fake_model()

            def encode(texts, **kwargs):
                # Query and windows are orthogonal to the description vector direction
                # but every description has a positive cosine with the query.
                return np.array(
                    [[0.6, 0.8] if "mô tả" in t else [1.0, 0.0] for t in texts],
                    dtype=np.float32,
                )

            model.encode.side_effect = encode
            module = types.ModuleType("sentence_transformers")
            setattr(module, "SentenceTransformer", Mock(return_value=model))
            docs = [
                window("giống hệt", "no_desc", title="A"),
                window("giống hệt", "with_desc", title="B", description="mô tả bất kỳ"),
            ]
            with patch.dict("sys.modules", {"sentence_transformers": module}):
                engine = SearchEngine(cache, mode="hybrid", reranker_name=None)
                results = engine.search_windows("truy vấn", docs, top=2)
        self.assertEqual([r["video_id"] for r in results], ["no_desc", "with_desc"])


class WindowValidationTests(unittest.TestCase):
    def test_non_finite_window_and_stride_are_rejected_everywhere(self):
        cache = EmbeddingStore(":memory:")
        self.addCleanup(cache.close)
        for window_seconds, stride_seconds in (
            (math.nan, 30.0),
            (60.0, math.nan),
            (math.inf, 30.0),
            (math.inf, math.inf),
        ):
            with self.subTest(window=window_seconds, stride=stride_seconds):
                with self.assertRaisesRegex(ValueError, "stride"):
                    SearchEngine(
                        cache,
                        mode="keyword",
                        window_seconds=window_seconds,
                        stride_seconds=stride_seconds,
                    )
                with self.assertRaisesRegex(ValueError, "stride"):
                    SearchConfig(
                        window_seconds=window_seconds, stride_seconds=stride_seconds
                    ).validate()
                with self.assertRaisesRegex(ValueError, "stride"):
                    windows_for_video(
                        video([TranscriptSegment("x", 0.0, 1.0)]),
                        (TranscriptSegment("x", 0.0, 1.0),),
                        window=window_seconds,
                        stride=stride_seconds,
                    )


class MomentRefinementTests(unittest.TestCase):
    def test_refinement_never_targets_a_segment_outside_the_window_group(self):
        segments = (
            TranscriptSegment("mở đầu chuyện", 0.0, 100.0),  # stretches displayed end
            TranscriptSegment("thường xuyên", 20.0, 5.0),
            TranscriptSegment("chuyện thường nói rất nhiều", 80.0, 5.0),  # later window
        )
        first = windows_for_video(video(segments), segments, 60, 60)[0]
        self.assertEqual(first["end"], 100.0)  # displayed end exceeds the group bound
        self.assertNotIn("nhiều", first["text"])
        # The segment at 80 is the best textual match overall, but is not in the window.
        self.assertEqual(
            _refine_moment_start(
                _moment_query("chuyện thường"), 0.0, 60.0, segments, mode="keyword"
            ),
            0.0,
        )
        self.assertEqual(
            _refine_moment_start(
                _moment_query("chuyện thường"), 0.0, 60.0, segments, mode="exact"
            ),
            0.0,
        )

    def test_refinement_still_finds_the_best_segment_inside_the_group(self):
        segments = (
            TranscriptSegment("mở đầu", 0.0, 10.0),
            TranscriptSegment("kháng insulin ở đây", 40.0, 5.0),
        )
        self.assertEqual(
            _refine_moment_start(
                _moment_query("kháng insulin"), 0.0, 60.0, segments, mode="keyword"
            ),
            37.0,
        )


if __name__ == "__main__":
    unittest.main()
