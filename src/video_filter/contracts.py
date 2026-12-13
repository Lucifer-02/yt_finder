"""Collector fields carried through search untouched as ``VideoTranscript.metadata``."""

from typing import TypedDict

from video_search.documents import Window


class TranscriptMetadata(TypedDict):
    channel_id: str
    channel_title: str
    transcript_source: str
    source_mode: str
    language: str
    transcript_config: str


class FilteredWindow(Window, TranscriptMetadata):
    """A window or search result built from videos selected by this package."""
