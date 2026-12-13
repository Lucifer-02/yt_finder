"""Transcribe locally stored audio into timestamped transcript segments."""

import ctypes
import logging
import re
import site
import unicodedata
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path
from time import perf_counter
from typing import Any

from ..contracts import Segment
from ..errors import TranscriptionError
from . import DEFAULT_WHISPER_MODEL

logger = logging.getLogger(__name__)

DECODE_VERSION = 3
MIN_COLLAPSED_RUN = 3
SAMPLE_RATE = 16000
# faster-whisper builds the spectrogram of its whole input at once (~3.3 GB per hour),
# so long audio is fed in pieces cut at a pause near the end of each one.
CHUNK_SECONDS = 30 * 60
CUT_SEARCH_SECONDS = 60


def _normalize(text: str) -> str:
    folded = unicodedata.normalize("NFC", text).casefold()
    return " ".join(re.sub(r"[\W_]+", " ", folded).split())


HALLUCINATION_MARKERS = tuple(
    _normalize(marker) for marker in ("ghiền mì gõ", "la la school", "amara org")
)


def filter_hallucinations(segments: list[Segment]) -> tuple[list[Segment], int, int]:
    """Drop known Whisper hallucinations, then collapse runs of 3+ identical segments.

    Markers go first, so repeats separated only by a marker are collapsed as one run.
    """
    spoken = [
        segment
        for segment in segments
        if not any(
            marker in _normalize(segment.text) for marker in HALLUCINATION_MARKERS
        )
    ]
    kept: list[Segment] = []
    collapsed = 0
    for _, group in groupby(spoken, key=lambda segment: _normalize(segment.text)):
        run = list(group)
        if len(run) >= MIN_COLLAPSED_RUN:
            kept.append(run[0])
            collapsed += len(run) - 1
        else:
            kept.extend(run)
    return kept, len(segments) - len(spoken), collapsed


def split_audio(audio: Any) -> Iterator[tuple[float, Any]]:
    """Yield (offset seconds, samples) views covering decoded audio without overlap."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    limit = CHUNK_SECONDS * SAMPLE_RATE
    search = CUT_SEARCH_SECONDS * SAMPLE_RATE
    # Unpadded speech bounds, so short pauses stay visible.
    options = VadOptions(min_silence_duration_ms=160, speech_pad_ms=0)
    start = 0
    while len(audio) - start > limit:
        end = start + limit
        low = end - search
        speech = get_speech_timestamps(audio[low:end], options)
        edges = [0, *(s[key] for s in speech for key in ("start", "end")), search]
        left, right = max(zip(edges[::2], edges[1::2]), key=lambda g: g[1] - g[0])
        # Continuous speech leaves no pause: cut at the limit.
        cut = low + (left + right) // 2 if right > left else end
        yield start / SAMPLE_RATE, audio[start:cut]
        start = cut
    yield start / SAMPLE_RATE, audio[start:]


class WhisperEngine:
    name = "whisper"

    @property
    def config(self) -> str:
        return f"{self.model_name};decode={DECODE_VERSION}"

    def __init__(self, model_name=DEFAULT_WHISPER_MODEL, device="auto"):
        self.transcript_language = "und"
        self.model_name = model_name
        self.device = device
        self.model = None

    def _device(self):
        if self.device == "cpu":
            return "cpu"
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() == 0:
                raise RuntimeError("No CUDA device detected")
            libraries = (
                "cublas/lib/libcublasLt.so.12",
                "cublas/lib/libcublas.so.12",
                "cudnn/lib/libcudnn.so.9",
            )
            for lib in libraries:
                path = next(
                    Path(root) / "nvidia" / lib
                    for root in site.getsitepackages()
                    if (Path(root) / "nvidia" / lib).exists()
                )
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            return "cuda"
        except (OSError, ImportError, StopIteration, RuntimeError) as exc:
            if self.device == "cuda":
                raise TranscriptionError(
                    f"CUDA unavailable: {exc}. Install the gpu extra or choose --device cpu."
                ) from exc
            logger.info(
                "CUDA unavailable; selecting CPU", extra={"phase": "device_select"}
            )
            return "cpu"

    def transcript(self, audio: str | Path) -> list[Segment]:
        started = perf_counter()
        logger.info(
            "Whisper inference started; model=%s requested_device=%s",
            self.model_name,
            self.device,
            extra={"phase": "transcribe", "model": self.model_name},
        )
        try:
            from faster_whisper import WhisperModel, decode_audio

            if self.model is None:
                device = self._device()
                logger.info(
                    "Transcription device: %s; model: %s",
                    device,
                    self.model_name,
                    extra={"phase": "device_select", "model": self.model_name},
                )
                load_started = perf_counter()
                self.model = WhisperModel(
                    self.model_name,
                    device=device,
                    # fp16 is the bottleneck on GTX 16xx: int8_float32 ran 1.6x faster.
                    compute_type="int8_float32" if device == "cuda" else "int8",
                )
                logger.info(
                    "Whisper model loaded; model=%s device=%s elapsed=%.3fs",
                    self.model_name,
                    device,
                    perf_counter() - load_started,
                    extra={
                        "phase": "model_load",
                        "model": self.model_name,
                        "elapsed_seconds": perf_counter() - load_started,
                    },
                )
            else:
                logger.debug(
                    "Whisper model reused; model=%s",
                    self.model_name,
                    extra={"phase": "model_load", "model": self.model_name},
                )
            segments = []
            language = None
            detected = "und"
            last_progress = perf_counter()
            for offset, samples in split_audio(
                decode_audio(str(audio), sampling_rate=SAMPLE_RATE)
            ):
                parts, info = self.model.transcribe(
                    samples,
                    language=language,
                    vad_filter=True,
                    condition_on_previous_text=False,
                    word_timestamps=True,
                    hallucination_silence_threshold=2.0,
                    language_detection_segments=4,
                )
                if language is None:
                    detected = info.language
                    # A piece without speech detects noise: let the next one decide.
                    if info.duration_after_vad:
                        language = detected
                        logger.info(
                            "Whisper language detected; language=%s",
                            language,
                            extra={"phase": "language_detect"},
                        )
                for part in parts:
                    if part.text.strip():
                        segments.append(
                            Segment(
                                part.text.strip(),
                                offset + part.start,
                                max(0.0, part.end - part.start),
                            )
                        )
                    now = perf_counter()
                    if now - last_progress >= 5:
                        logger.info(
                            "Whisper inference progress; model=%s segments=%d audio_seconds=%.1f elapsed=%.3fs",
                            self.model_name,
                            len(segments),
                            offset + part.end,
                            now - started,
                            extra={
                                "phase": "transcribe",
                                "model": self.model_name,
                                "segments": len(segments),
                                "elapsed_seconds": now - started,
                            },
                        )
                        last_progress = now
            segments, dropped_markers, collapsed_repeats = filter_hallucinations(
                segments
            )
            logger.info(
                "Whisper post-filter; dropped_markers=%d collapsed_repeats=%d",
                dropped_markers,
                collapsed_repeats,
                extra={
                    "phase": "transcribe",
                    "dropped_markers": dropped_markers,
                    "collapsed_repeats": collapsed_repeats,
                },
            )
            if not segments:
                raise TranscriptionError("No speech detected in audio.")
            self.transcript_language = language or detected
            logger.info(
                "Whisper inference finished; model=%s language=%s segments=%d elapsed=%.3fs",
                self.model_name,
                self.transcript_language,
                len(segments),
                perf_counter() - started,
                extra={
                    "phase": "transcribe",
                    "model": self.model_name,
                    "language": self.transcript_language,
                    "segments": len(segments),
                    "elapsed_seconds": perf_counter() - started,
                },
            )
            return segments
        except TranscriptionError:
            raise
        except Exception as exc:
            logger.error(
                "Whisper inference failed; model=%s reason=%s elapsed=%.3fs",
                self.model_name,
                type(exc).__name__,
                perf_counter() - started,
                extra={
                    "phase": "transcribe",
                    "model": self.model_name,
                    "elapsed_seconds": perf_counter() - started,
                },
            )
            raise TranscriptionError(f"Audio transcription failed: {exc}") from exc
