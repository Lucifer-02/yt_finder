import sys
import types
import unittest
from unittest.mock import patch

from transcript_collector.contracts import Segment
from transcript_collector.engines import whisper
from transcript_collector.engines.whisper import WhisperEngine, filter_hallucinations
from transcript_collector.errors import TranscriptionError


def segs(*texts):
    return [Segment(t, float(i), 1.0) for i, t in enumerate(texts)]


class FilterTests(unittest.TestCase):
    def test_markers_dropped_with_normalization(self):
        out, dropped, collapsed = filter_hallucinations(
            segs(
                "Xin chào",
                "Hãy subscribe cho kênh Ghiền Mì Gõ! Để không bỏ lỡ",
                "La La School",
                "Subtitles by the Amara.org community",
                "Tạm biệt",
            )
        )
        self.assertEqual([s.text for s in out], ["Xin chào", "Tạm biệt"])
        self.assertEqual((dropped, collapsed), (3, 0))

    def test_run_of_two_kept(self):
        out, _, collapsed = filter_hallucinations(segs("Vâng.", "vâng", "Khác"))
        self.assertEqual(len(out), 3)
        self.assertEqual(collapsed, 0)

    def test_run_of_three_or_more_collapsed_to_first(self):
        out, _, collapsed = filter_hallucinations(
            segs("a", "Vâng.", "vâng", "VÂNG!", "b", "tốt là", "tốt là", "c")
        )
        self.assertEqual(
            [s.text for s in out], ["a", "Vâng.", "b", "tốt là", "tốt là", "c"]
        )
        self.assertEqual(out[1].start, 1.0)
        self.assertEqual(collapsed, 2)

    def test_marker_between_repeats_does_not_leave_a_long_run(self):
        out, dropped, collapsed = filter_hallucinations(
            segs("Cảm ơn", "cảm ơn", "Ghiền Mì Gõ", "Cảm ơn!", "cảm ơn")
        )
        self.assertEqual([s.text for s in out], ["Cảm ơn"])
        self.assertEqual((dropped, collapsed), (1, 3))
        self.assertEqual(filter_hallucinations(out), (out, 0, 0))

    def test_non_consecutive_repeats_untouched(self):
        out, _, _ = filter_hallucinations(segs("a", "b", "a", "b", "a"))
        self.assertEqual(len(out), 5)


class FakeModel:
    def __init__(self, parts, name, **kwargs):
        self.parts, self.name, self.init_kwargs, self.calls = parts, name, kwargs, []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        info = types.SimpleNamespace(language="vi", duration_after_vad=1.0)
        return iter(self.parts), info


class EngineTests(unittest.TestCase):
    def run_engine(self, texts):
        parts = [
            types.SimpleNamespace(text=t, start=float(i), end=i + 1.0)
            for i, t in enumerate(texts)
        ]
        module = types.SimpleNamespace(
            WhisperModel=lambda name, **kwargs: FakeModel(parts, name, **kwargs),
            decode_audio=lambda path, **kwargs: path,
        )
        engine = WhisperEngine(device="cpu")
        with (
            patch.dict(sys.modules, {"faster_whisper": module}),
            patch.object(whisper, "split_audio", lambda audio: [(0.0, audio)]),
        ):
            result = engine.transcript("a.wav")
        return engine, result

    def test_defaults_and_config(self):
        engine = WhisperEngine()
        self.assertEqual(engine.model_name, "large-v3-turbo")
        self.assertEqual(engine.config, "large-v3-turbo;decode=3")
        self.assertEqual(WhisperEngine("small").config, "small;decode=3")

    def test_transcribe_kwargs_and_filtering(self):
        engine, result = self.run_engine(["Xin chào", "x", "x", "x", "ghiền mì gõ"])
        model = engine.model
        assert isinstance(model, FakeModel)
        self.assertEqual(model.name, "large-v3-turbo")
        self.assertEqual(model.init_kwargs["compute_type"], "int8")
        kwargs = model.calls[0][1]
        self.assertEqual(
            kwargs,
            {
                "language": None,
                "vad_filter": True,
                "condition_on_previous_text": False,
                "word_timestamps": True,
                "hallucination_silence_threshold": 2.0,
                "language_detection_segments": 4,
            },
        )
        self.assertEqual([s.text for s in result], ["Xin chào", "x"])
        self.assertEqual(engine.transcript_language, "vi")

    def test_everything_filtered_raises(self):
        with self.assertRaisesRegex(TranscriptionError, "No speech detected"):
            self.run_engine(["Ghiền Mì Gõ", "amara org"])

    def test_pieces_are_offset_and_share_the_first_spoken_language(self):
        calls = []
        # The first piece is silent, so its detected language must not stick.
        replies = [("en", 0.0, []), ("vi", 5.0, ["một"]), ("fr", 5.0, ["hai"])]

        def transcribe(audio, **kwargs):
            language, speech, texts = replies[len(calls)]
            calls.append((audio, kwargs.get("language")))
            parts = [types.SimpleNamespace(text=t, start=1.0, end=2.0) for t in texts]
            info = types.SimpleNamespace(language=language, duration_after_vad=speech)
            return iter(parts), info

        model = types.SimpleNamespace(transcribe=transcribe)
        module = types.SimpleNamespace(
            WhisperModel=lambda name, **kwargs: model,
            decode_audio=lambda path, **kwargs: path,
        )
        engine = WhisperEngine(device="cpu")
        pieces = [(0.0, "p0"), (100.0, "p1"), (200.0, "p2")]
        with (
            patch.dict(sys.modules, {"faster_whisper": module}),
            patch.object(whisper, "split_audio", lambda audio: pieces),
        ):
            result = engine.transcript("a.wav")
        self.assertEqual(calls, [("p0", None), ("p1", None), ("p2", "vi")])
        self.assertEqual(
            result, [Segment("một", 101.0, 1.0), Segment("hai", 201.0, 1.0)]
        )
        self.assertEqual(engine.transcript_language, "vi")


class SplitAudioTests(unittest.TestCase):
    def split(self, length, speech):
        """Run with 1 sample per second: 100s pieces, cuts searched in the last 20s."""
        with (
            patch.multiple(
                whisper, SAMPLE_RATE=1, CHUNK_SECONDS=100, CUT_SEARCH_SECONDS=20
            ),
            patch("faster_whisper.vad.get_speech_timestamps", return_value=speech),
        ):
            return [
                (offset, list(piece))
                for offset, piece in whisper.split_audio(range(length))
            ]

    def assert_covers(self, pieces, offsets, length):
        self.assertEqual([offset for offset, _ in pieces], offsets)
        self.assertEqual([x for _, p in pieces for x in p], list(range(length)))

    def test_short_audio_is_one_piece(self):
        self.assert_covers(self.split(100, []), [0], 100)

    def test_cuts_in_the_middle_of_the_longest_pause(self):
        speech = [{"start": 0, "end": 4}, {"start": 6, "end": 8}]
        speech.append({"start": 16, "end": 20})
        # Window starts at 80 then 92 + 80; the longest pause is 8..16 inside it.
        self.assert_covers(self.split(200, speech), [0, 92, 184], 200)

    def test_continuous_speech_cuts_at_the_limit(self):
        speech = [{"start": 0, "end": 20}]
        self.assert_covers(self.split(250, speech), [0, 100, 200], 250)


if __name__ == "__main__":
    unittest.main()
