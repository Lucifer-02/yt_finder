import sys
import types
import unittest
from unittest.mock import patch

from transcript_collector.contracts import Segment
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

    def test_non_consecutive_repeats_untouched(self):
        out, _, _ = filter_hallucinations(segs("a", "b", "a", "b", "a"))
        self.assertEqual(len(out), 5)


class FakeModel:
    instances = []
    parts: list = []

    def __init__(self, name, **kwargs):
        self.name, self.init_kwargs, self.calls = name, kwargs, []
        self.parts = list(FakeModel.parts)
        FakeModel.instances.append(self)

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))
        info = types.SimpleNamespace(language="vi")
        return iter(self.parts), info


class EngineTests(unittest.TestCase):
    def run_engine(self, texts):
        FakeModel.instances.clear()
        FakeModel.parts = [
            types.SimpleNamespace(text=t, start=float(i), end=i + 1.0)
            for i, t in enumerate(texts)
        ]
        module = types.SimpleNamespace(WhisperModel=FakeModel)
        engine = WhisperEngine(device="cpu")
        with patch.dict(sys.modules, {"faster_whisper": module}):
            result = engine.transcript("a.wav")
        return engine, result

    def test_defaults_and_config(self):
        engine = WhisperEngine()
        self.assertEqual(engine.model_name, "large-v3-turbo")
        self.assertEqual(engine.config, "large-v3-turbo;decode=2")
        self.assertEqual(WhisperEngine("small").config, "small;decode=2")

    def test_transcribe_kwargs_and_filtering(self):
        engine, result = self.run_engine(["Xin chào", "x", "x", "x", "ghiền mì gõ"])
        model = FakeModel.instances[0]
        self.assertEqual(model.name, "large-v3-turbo")
        self.assertEqual(model.init_kwargs["compute_type"], "int8")
        kwargs = model.calls[0][1]
        self.assertEqual(
            kwargs,
            {
                "vad_filter": True,
                "condition_on_previous_text": False,
                "word_timestamps": True,
                "hallucination_silence_threshold": 2.0,
                "language_detection_segments": 4,
            },
        )
        self.assertNotIn("language", kwargs)
        self.assertEqual([s.text for s in result], ["Xin chào", "x"])
        self.assertEqual(engine.transcript_language, "vi")

    def test_everything_filtered_raises(self):
        with self.assertRaisesRegex(TranscriptionError, "No speech detected"):
            self.run_engine(["Ghiền Mì Gõ", "amara org"])


if __name__ == "__main__":
    unittest.main()
