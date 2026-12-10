"""Immutable selected videos and pure transcript windowing, with no database access."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    text: str
    start: float
    duration: float


@dataclass(frozen=True, slots=True)
class VideoTranscript:
    video_id: str
    channel_id: str
    channel_title: str
    title: str
    description: str
    transcript_source: str
    source_mode: str
    language: str
    transcript_config: str
    segments: tuple[TranscriptSegment, ...]


class Window(TypedDict):
    video_id: str
    channel_id: str
    channel_title: str
    title: str
    description: NotRequired[str]
    transcript_source: str
    source_mode: str
    language: str
    transcript_config: str
    start: float
    end: float
    text: str


def validate_windowing(window: float, stride: float) -> None:
    """Require finite positive seconds with stride <= window."""
    if (
        not math.isfinite(window)
        or not math.isfinite(stride)
        or window <= 0
        or stride <= 0
        or stride > window
    ):
        raise ValueError(
            "Window and stride seconds must be positive, with stride <= window."
        )


def windows_for_video(
    video: VideoTranscript,
    segments: tuple[TranscriptSegment, ...],
    window: float = 60,
    stride: float = 30,
) -> list[Window]:
    validate_windowing(window, stride)
    result: list[Window] = []
    anchor = -stride
    for i, segment in enumerate(segments):
        if segment.start < anchor + stride:
            continue
        anchor = segment.start
        group = []
        for j in range(i, len(segments)):
            following = segments[j]
            if following.start >= anchor + window:
                break
            group.append(following)
        result.append(
            {
                "video_id": video.video_id,
                "channel_id": video.channel_id,
                "channel_title": video.channel_title,
                "title": video.title,
                "description": video.description,
                "transcript_source": video.transcript_source,
                "source_mode": video.source_mode,
                "language": video.language,
                "transcript_config": video.transcript_config,
                "start": anchor,
                "end": max(s.start + s.duration for s in group),
                "text": " ".join(s.text.strip() for s in group),
            }
        )
    return result


def video_windows(
    videos: Sequence[VideoTranscript], *, window: float = 60, stride: float = 30
) -> list[Window]:
    return [
        item
        for video in videos
        for item in windows_for_video(
            video, video.segments, window=window, stride=stride
        )
    ]
