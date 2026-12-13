"""The input contract of search, and pure transcript windowing.

Search knows nothing about where videos come from: whoever selects them builds these
objects. Anything else it wants shown with a result goes into ``metadata``, which is
copied to every window and result but never interpreted.

:func:`validate_videos` rejects input that search would silently get wrong:

- one ``video_id`` means one record (exact repeats are allowed), otherwise
  moments are mixed between videos;
- segments must be ordered by ``start`` (result focus uses binary search);
- every ``start`` must be finite and non-negative, otherwise the segment is lost.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict, cast


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    text: str
    start: float
    duration: float


@dataclass(frozen=True, slots=True)
class VideoTranscript:
    video_id: str
    title: str
    segments: tuple[TranscriptSegment, ...]
    description: str = ""
    # Opaque (name, value) pairs passed through to windows and results.
    metadata: tuple[tuple[str, str], ...] = ()
    # Link to the video; search replaces "{seconds}" with the moment to open.
    url_template: str = ""


class Window(TypedDict):
    """One searchable span. Metadata names are also present as extra keys."""

    video_id: str
    title: str
    description: NotRequired[str]
    url_template: NotRequired[str]
    start: float
    end: float
    text: str


def validate_videos(videos: Sequence[VideoTranscript]) -> None:
    """Raise ValueError unless the videos satisfy the input contract above."""
    seen: dict[str, VideoTranscript] = {}
    for video in videos:
        first = seen.setdefault(video.video_id, video)
        if first is not video:
            if first != video:
                raise ValueError(
                    f"Conflicting records for video ID in search input: {video.video_id}"
                )
            continue
        previous = 0.0
        for segment in video.segments:
            if not math.isfinite(segment.start) or segment.start < 0:
                raise ValueError(
                    f"Video {video.video_id}: segment start must be finite and "
                    "non-negative."
                )
            if segment.start < previous:
                raise ValueError(
                    f"Video {video.video_id}: segments must be ordered by start."
                )
            previous = segment.start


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
    shared = {
        **dict(video.metadata),
        "video_id": video.video_id,
        "title": video.title,
        "description": video.description,
        "url_template": video.url_template,
    }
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
        item = {
            **shared,
            "start": anchor,
            "end": max(s.start + s.duration for s in group),
            "text": " ".join(s.text.strip() for s in group),
        }
        result.append(cast(Window, item))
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
