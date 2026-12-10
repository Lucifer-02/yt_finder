"""Regression tests for collector audit fixes (inventory, counters, tracks)."""

import contextlib
import io
import json
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

from transcript_collector.contracts import Channel, Segment, Video
from transcript_collector.engines.whisper import WhisperEngine
from transcript_collector.errors import SourceError
from transcript_collector.pipeline import index_channel, index_playlist, index_video
from transcript_collector.store import TranscriptStore
from transcript_collector.youtube import YouTube

CHANNEL = Channel("UCtest", "Channel", "https://www.youtube.com/channel/UCtest")


class AuditTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = TranscriptStore(str(Path(tmp.name) / "t.sqlite3"))
        self.addCleanup(self.store.close)
        self.store.save_channel(CHANNEL)
        stderr = contextlib.redirect_stderr(io.StringIO())
        stderr.__enter__()
        self.addCleanup(stderr.__exit__, None, None, None)

    def row(self, video_id):
        return tuple(
            self.store.db.execute(
                "SELECT title,description FROM videos WHERE id=?", (video_id,)
            ).fetchone()
        )

    def source(self, **attrs):
        return Mock(transcript_mode="manual", transcript_language="vi", **attrs)


class InventoryMetadataTests(AuditTestCase):
    def test_flat_listing_does_not_overwrite_full_metadata(self):
        self.store.save_inventory([Video("v", "UCtest", "Full title", "Full text")])
        self.store.save_inventory(
            [Video("v", "UCtest", "Listing title", "Full te", complete=False)]
        )
        self.assertEqual(self.row("v"), ("Full title", "Full text"))

    def test_complete_metadata_updates_but_fallback_title_does_not_replace(self):
        self.store.save_inventory([Video("v", "UCtest", "Old", "Old text")])
        self.store.save_inventory([Video("v", "UCtest", "New", "New text")])
        self.assertEqual(self.row("v"), ("New", "New text"))
        self.store.save_inventory([Video("v", "UCtest", "v", "")])
        self.assertEqual(self.row("v"), ("New", "New text"))

    def test_flat_listing_fills_missing_fields_and_new_rows(self):
        self.store.save_inventory([Video("n", "UCtest", "Snippet", "Short", False)])
        self.assertEqual(self.row("n"), ("Snippet", "Short"))
        self.store.save_inventory([Video("f", "UCtest", "f", "", complete=True)])
        self.store.save_inventory([Video("f", "UCtest", "Real", "Snip", False)])
        self.assertEqual(self.row("f"), ("Real", "Snip"))

    def test_complete_flag_does_not_affect_equality(self):
        self.assertEqual(Video("v", "c", "t"), Video("v", "c", "t", complete=False))

    def test_youtube_listing_marks_videos_incomplete(self):
        entries = [{"id": "a", "title": "T", "description": "snip"}, {"id": "b"}]
        with patch.object(YouTube, "_entries", return_value=entries):
            videos = YouTube().videos(CHANNEL)
        self.assertEqual([v.complete for v in videos], [False, False])
        self.assertEqual(videos[1].title, "b")

    def test_channel_collection_keeps_full_description_and_title(self):
        self.store.save_inventory([Video("v", "UCtest", "Full title", "Full text")])
        source = self.source()
        source.videos.return_value = [Video("v", "UCtest", "v", "Full", complete=False)]
        source.transcript.return_value = [Segment("caption", 0, 1)]
        result = index_channel(source, self.store, CHANNEL, "vi", mode="direct")
        self.assertEqual(result["indexed"], 1)
        self.assertEqual(self.row("v"), ("Full title", "Full text"))


class FailureHandlerTests(AuditTestCase):
    def test_has_transcript_database_error_does_not_stop_channel(self):
        source = self.source()
        source.videos.return_value = [Video(v, "UCtest", v) for v in ("a", "b", "c")]
        source.transcript.side_effect = [
            SourceError("boom"),
            [Segment("ok", 0, 1)],
            SourceError("boom"),
        ]
        with patch.object(
            self.store, "has_transcript", side_effect=sqlite3.OperationalError("locked")
        ):
            result = index_channel(source, self.store, CHANNEL, "vi", mode="direct")
        self.assertEqual(result["errors"], 2)
        self.assertEqual(result["indexed"], 1)
        self.assertEqual(result["retained"], 0)
        self.assertEqual(result["deferred"], 0)

    def test_has_transcript_database_error_in_playlist_handler(self):
        source = self.source()
        source.playlist_videos.return_value = ["a", "b"]
        source.resolve_video.side_effect = [
            SourceError("gone"),
            (CHANNEL, Video("b", "UCtest", "b")),
        ]
        source.transcript.return_value = [Segment("ok", 0, 1)]
        with patch.object(
            self.store, "has_transcript", side_effect=sqlite3.OperationalError("locked")
        ):
            result = index_playlist(
                source,
                self.store,
                "https://youtube.com/playlist?list=x",
                "vi",
                mode="direct",
            )
        self.assertEqual((result["errors"], result["indexed"]), (1, 1))

    def test_engine_without_language_fails_the_video_in_a_controlled_way(self):
        engine = Mock(config="m", transcript_language=None)
        engine.name = "whisper"
        engine.transcript.return_value = [Segment("text", 0, 1)]
        source = self.source()
        source.download_audio.side_effect = lambda vid, directory: Path(directory) / "a"
        result = index_video(
            source,
            self.store,
            Video("v", "UCtest", "v"),
            None,
            transcriber=engine,
            mode="generate",
        )
        self.assertEqual((result["errors"], result["indexed"]), (1, 0))
        self.assertFalse(self.store.has_transcript("v"))


class RetainedCounterTests(AuditTestCase):
    def put(self, video_id, language, source, mode):
        self.store.save_video(
            Video(video_id, "UCtest", video_id),
            source,
            "",
            [Segment("old", 0, 1)],
            language=language,
            source_mode=mode,
        )

    def fail_direct(self, language="vi"):
        source = self.source()
        source.transcript.side_effect = SourceError("boom")
        return index_video(
            source,
            self.store,
            Video("v", "UCtest", "v"),
            language,
            True,
            mode="direct",
        )

    def fail_generate(self):
        engine = Mock(config="m", transcript_language="vi")
        engine.name = "whisper"
        engine.transcript.side_effect = SourceError("boom")
        source = self.source()
        source.download_audio.side_effect = lambda vid, directory: Path(directory) / "a"
        return index_video(
            source,
            self.store,
            Video("v", "UCtest", "v"),
            None,
            True,
            transcriber=engine,
            mode="generate",
        )

    def test_direct_retains_only_requested_language_family_from_youtube(self):
        self.put("v", "en", "youtube", "manual")
        self.put("v", "vi", "generate", "whisper")
        self.assertEqual(self.fail_direct("vi")["retained"], 0)
        self.put("v", "vi", "youtube", "manual")
        self.assertEqual(self.fail_direct("vi")["retained"], 1)

    def test_direct_regional_rule_is_kept_for_retained(self):
        self.put("v", "en", "youtube", "manual")
        self.assertEqual(self.fail_direct("en-US")["retained"], 0)
        self.assertEqual(self.fail_direct("en")["retained"], 1)

    def test_generate_retains_only_same_engine_generate_transcript(self):
        self.put("v", "vi", "youtube", "manual")
        self.put("v", "vi", "generate", "other")
        self.assertEqual(self.fail_generate()["retained"], 0)
        self.put("v", "vi", "generate", "whisper")
        self.assertEqual(self.fail_generate()["retained"], 1)

    def test_temporary_directory_error_is_counted_as_audio_error(self):
        engine = Mock(config="m", transcript_language="vi")
        engine.name = "whisper"
        with patch(
            "transcript_collector.pipeline.tempfile.TemporaryDirectory",
            side_effect=OSError("no space"),
        ):
            result = index_video(
                self.source(),
                self.store,
                Video("v", "UCtest", "v"),
                None,
                transcriber=engine,
                mode="generate",
            )
        self.assertEqual((result["errors"], result["audio_errors"]), (1, 1))
        self.assertEqual(result["audio_downloaded"], 0)

    def test_engine_os_error_is_not_an_audio_error(self):
        engine = Mock(config="m", transcript_language="vi")
        engine.name = "whisper"
        engine.transcript.side_effect = OSError("model file")
        source = self.source()
        source.download_audio.side_effect = lambda vid, directory: Path(directory) / "a"
        result = index_video(
            source,
            self.store,
            Video("v", "UCtest", "v"),
            None,
            transcriber=engine,
            mode="generate",
        )
        self.assertEqual((result["errors"], result["audio_errors"]), (1, 0))


class TrackLanguageTests(unittest.TestCase):
    def transcript(self, language, subtitles=None, automatic=None):
        def track(name):
            return [{"ext": "json3", "url": f"https://example.org/{name}"}]

        info = {
            "id": "vid",
            "subtitles": {k: track(k) for k in subtitles or []},
            "automatic_captions": {k: track(k) for k in automatic or []},
        }
        ydl = MagicMock()
        ydl.__enter__.return_value = ydl
        ydl.urlopen.side_effect = lambda url: io.BytesIO(
            json.dumps(
                {
                    "events": [
                        {"tStartMs": 0, "dDurationMs": 1000, "segs": [{"utf8": url}]}
                    ]
                }
            ).encode()
        )
        youtube = YouTube(language)
        youtube._video_info = ("vid", info)
        with patch.object(YouTube, "_downloader", return_value=ydl):
            segments = youtube.transcript("vid")
        return youtube, segments

    def test_dotted_manual_track_beats_auto_and_stores_canonical_language(self):
        youtube, segments = self.transcript(
            "en", subtitles=["en.abc123"], automatic=["en"]
        )
        self.assertEqual(youtube.transcript_mode, "manual")
        self.assertEqual(youtube.transcript_language, "en")
        self.assertTrue(segments[0].text.endswith("/en.abc123"))

    def test_dotted_orig_and_regional_tracks_follow_family_rule(self):
        youtube, _ = self.transcript("en", subtitles=["en-US.x1"])
        self.assertEqual(youtube.transcript_language, "en-US")
        with self.assertRaises(SourceError):
            self.transcript("en-US", subtitles=["en.x1", "en-GB.x2"])
        youtube, _ = self.transcript("en-US", subtitles=["en.x1", "en-US.x2"])
        self.assertEqual(youtube.transcript_language, "en-US")


class WhisperDurationTests(unittest.TestCase):
    def test_negative_segment_duration_is_clamped(self):
        part = lambda text, start, end: types.SimpleNamespace(  # noqa: E731
            text=text, start=start, end=end
        )
        model = Mock()
        model.transcribe.return_value = (
            [part("a", 5.0, 4.0), part("b", 6.0, 7.5)],
            types.SimpleNamespace(language="en", duration_after_vad=2.0),
        )
        engine = WhisperEngine("tiny", "cpu")
        engine.model = model
        fake_module = types.SimpleNamespace(
            WhisperModel=Mock(), decode_audio=lambda path, **kwargs: path
        )
        with (
            patch.dict(sys.modules, {"faster_whisper": fake_module}),
            patch(
                "transcript_collector.engines.whisper.split_audio",
                lambda audio: [(0.0, audio)],
            ),
        ):
            segments = engine.transcript("audio.wav")
        self.assertEqual([s.duration for s in segments], [0.0, 1.5])
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.closing(TranscriptStore(str(Path(tmp) / "t.sqlite3"))) as store,
        ):
            store.save_channel(CHANNEL)
            store.save_video(
                Video("v", "UCtest", "v"),
                "generate",
                "tiny",
                segments,
                language="en",
                source_mode="whisper",
            )
            self.assertTrue(store.has_transcript("v", source="generate"))


if __name__ == "__main__":
    unittest.main()
