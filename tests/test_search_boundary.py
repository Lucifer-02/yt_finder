"""Search consumes its own input contract and knows nothing about the collector."""

import dataclasses
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from video_filter.contracts import TranscriptMetadata
from video_search.cache import EmbeddingStore
from video_search.documents import TranscriptSegment, VideoTranscript, Window
from video_search.search import SearchEngine

SEARCH = Path(__file__).resolve().parents[1] / "src" / "video_search"


class SearchBoundaryTests(unittest.TestCase):
    def test_search_sources_never_name_collector_fields(self):
        names = set(TranscriptMetadata.__annotations__) - {"language"}
        for path in SEARCH.rglob("*.py"):
            source = path.read_text()
            for name in names:
                self.assertNotIn(name, source, f"{path.name}: {name}")

    def test_search_sources_never_name_the_video_site(self):
        for path in SEARCH.rglob("*.py"):
            self.assertNotIn("youtube", path.read_text().lower(), path.name)

    def test_input_contract_has_no_collector_fields(self):
        self.assertEqual(
            [field.name for field in dataclasses.fields(VideoTranscript)],
            [
                "video_id",
                "title",
                "segments",
                "description",
                "metadata",
                "url_template",
            ],
        )
        self.assertFalse(
            set(TranscriptMetadata.__annotations__) & set(Window.__annotations__)
        )

    def test_metadata_is_optional_and_passed_through_unchanged(self):
        segments = (TranscriptSegment("needle", 0.0, 5.0),)
        cache = EmbeddingStore(":memory:")
        self.addCleanup(cache.close)
        engine = SearchEngine(cache, mode="exact")
        for metadata in ((), (("anything", "from any filter"),)):
            with (
                self.subTest(metadata=metadata),
                patch(
                    "video_search.search.exact_scores",
                    return_value=np.array([1.0]),
                ),
            ):
                video = VideoTranscript("v", "title", segments, metadata=metadata)
                result = engine.search("needle", [video])[0]
                self.assertEqual(result["video_id"], "v")
                for key, value in metadata:
                    self.assertEqual(result.get(key), value)

    def test_links_come_only_from_the_template_given_by_the_caller(self):
        segments = (TranscriptSegment("needle", 12.5, 5.0),)
        cache = EmbeddingStore(":memory:")
        self.addCleanup(cache.close)
        engine = SearchEngine(cache, mode="exact")
        for template, expected in (
            ("", ""),
            ("https://media.test/{x}/v#at={seconds}", "https://media.test/{x}/v#at=12"),
            ("file:///talk.mp4", "file:///talk.mp4"),
        ):
            with (
                self.subTest(template=template),
                patch(
                    "video_search.search.exact_scores",
                    return_value=np.array([1.0]),
                ),
            ):
                video = VideoTranscript("v", "title", segments, url_template=template)
                result = engine.search("needle", [video])[0]
                self.assertEqual(result["url"], expected)
                self.assertEqual(result["moments"][0]["url"], expected)
                self.assertNotIn("url_template", result)


if __name__ == "__main__":
    unittest.main()
