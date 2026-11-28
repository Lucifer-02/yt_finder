import unittest

import numpy as np

from video_search.cache import EmbeddingStore
from video_search.documents import TranscriptSegment, VideoTranscript, video_windows
from video_search.search import SearchEngine


class FakeModel:
    name = "fake"
    config = "fake-config"
    split_config = "fake:fake-config"
    limit = 128

    def __init__(self):
        self.calls: list[list[str]] = []

    def split(self, texts):
        return [[t] for t in texts]

    def encode(self, texts, batch_size, *, query=False):
        self.calls.append(list(texts))
        return np.array(
            [[1.0, 0.0] if "docker" in t.casefold() else [0.0, 1.0] for t in texts],
            dtype=np.float32,
        )


def video(video_id="v", lines=None) -> VideoTranscript:
    lines = lines or [
        (0, "mở đầu chương trình"),
        (10, "hôm nay nói về chuyện khác"),
        (25, "gan nhiễm mỡ là bệnh phổ biến"),
        (45, "cách ăn uống"),
        (50, "kết thúc"),
    ]
    return VideoTranscript(
        video_id,
        "c",
        "channel",
        "title",
        "",
        "youtube",
        "manual",
        "vi",
        "",
        tuple(TranscriptSegment(t, float(s), 5.0) for s, t in lines),
    )


class MomentFocusTests(unittest.TestCase):
    def engine(self, mode, model=None):
        cache = EmbeddingStore(":memory:")
        self.addCleanup(cache.close)
        engine = SearchEngine(cache, model_name="fake", mode=mode)
        if model is not None:
            engine.model = model
        return engine

    def test_keyword_focus_handles_accented_and_plain_queries(self):
        for query in ("gan nhiễm mỡ", "gan nhiem mo"):
            with self.subTest(query=query):
                found = self.engine("keyword").search(query, [video()])
                moment = found[0]["moments"][0]
                self.assertEqual((moment["start"], moment["end"]), (0, 55))
                self.assertEqual(moment["focus"], 25)
                self.assertTrue(moment["url"].endswith("&t=25s"))
                self.assertEqual(found[0]["url"], moment["url"])

    def test_accented_query_does_not_match_unaccented_span(self):
        lines = [(0, "mở đầu"), (10, "gan nhiem mo"), (25, "gan nhiễm mỡ")]
        moment = self.engine("keyword").search("nhiễm mỡ", [video(lines=lines)])[0][
            "moments"
        ][0]
        self.assertEqual(moment["focus"], 25)

    def test_exact_focus(self):
        found = self.engine("exact").search("Nhiễm Mỡ là", [video()])
        moment = found[0]["moments"][0]
        self.assertEqual(moment["focus"], 25)
        self.assertEqual(moment["start"], 0)

    def test_semantic_and_hybrid_focus_with_fake_encoder(self):
        lines = [(0, "một"), (10, "hai"), (25, "cách docker build"), (50, "ba")]
        for mode in ("semantic", "hybrid"):
            with self.subTest(mode=mode):
                engine = self.engine(mode, FakeModel())
                moment = engine.search("docker", [video(lines=lines)])[0]["moments"][0]
                self.assertEqual(moment["focus"], 25)
                self.assertEqual((moment["start"], moment["end"]), (0, 55))

    def test_fallback_to_start_when_nothing_matches(self):
        for mode in ("keyword", "exact"):
            with self.subTest(mode=mode):
                # Only the title matches, so no segment can be focused.
                found = self.engine(mode).search("title", [video()])
                moment = found[0]["moments"][0]
                self.assertEqual(moment["focus"], moment["start"])

    def test_search_windows_path_uses_start_and_drops_stale_segments(self):
        engine = self.engine("keyword")
        videos = [video()]
        engine.search("gan nhiễm mỡ", videos)
        windows = video_windows(videos)
        moment = engine.search_windows("gan nhiễm mỡ", windows)[0]["moments"][0]
        self.assertEqual(moment["focus"], moment["start"])
        self.assertTrue(moment["url"].endswith("&t=0s"))
        # A later snapshot search restores segments for the same videos.
        again = engine.search("gan nhiễm mỡ", videos)[0]["moments"][0]
        self.assertEqual(again["focus"], 25)

    def test_url_truncates_fractional_focus(self):
        lines = [(0, "mở đầu"), (10.0, "x"), (25.9, "gan nhiễm mỡ")]
        moment = self.engine("keyword").search("gan nhiễm mỡ", [video(lines=lines)])[
            0
        ]["moments"][0]
        self.assertEqual(moment["focus"], 25.9)
        self.assertTrue(moment["url"].endswith("&t=25s"))

    def test_span_embeddings_are_cached_between_searches(self):
        model = FakeModel()
        engine = self.engine("semantic", model)
        videos = [video()]
        engine.search("docker", videos)
        calls = len(model.calls)
        engine.search("docker", videos)
        # Only the query is encoded the second time.
        self.assertEqual(len(model.calls), calls + 1)
        self.assertEqual(model.calls[-1], ["docker"])


if __name__ == "__main__":
    unittest.main()
