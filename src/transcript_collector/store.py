"""SQLite results, keyed by video, actual language and transcript source."""

import logging
import math
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

from .contracts import Channel, Segment, Video

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 2
COLUMNS = {
    "channels": {"id", "title", "url"},
    "videos": {"id", "channel_id", "title", "description"},
    "transcripts": {
        "video_id",
        "language",
        "source",
        "source_mode",
        "config",
        "updated_at",
    },
    "transcript_parts": {
        "video_id",
        "language",
        "source",
        "source_mode",
        "position",
        "start",
        "duration",
        "text",
    },
}


# Requested `en` matches `en` and `en-*`; requested `en-US` matches only `en-US`
# (and `en-US-*`). Shared by the cache lookup and refresh replacement.
LANGUAGE_FAMILY_SQL = (
    "(lower(language)=? OR substr(lower(language),1,length(?)+1)=?||'-')"
)


def language_in_family(language: str, requested: str) -> bool:
    language, requested = language.casefold(), requested.casefold()
    return language == requested or language.startswith(requested + "-")


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError(f"Invalid identifier: {value!r}")
    return value


class TranscriptStore:
    def __init__(self, path: str):
        db_path = Path(path).expanduser().resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(db_path), timeout=20)
        self.db.row_factory = sqlite3.Row
        try:
            tables = {
                r[0]
                for r in self.db.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                )
            }
            version = self.db.execute("PRAGMA user_version").fetchone()[0]
            if tables or version:
                if (
                    tables != set(COLUMNS.keys())
                    or version != SCHEMA_VERSION
                    or any(
                        {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
                        != columns
                        for table, columns in COLUMNS.items()
                    )
                ):
                    raise ValueError(
                        "Incompatible collector database; choose a new --db path. Existing data was not migrated or deleted."
                    )
            else:
                self.db.executescript("""
                    BEGIN;
                    CREATE TABLE channels(id TEXT PRIMARY KEY, title TEXT NOT NULL, url TEXT NOT NULL);
                    CREATE TABLE videos(id TEXT PRIMARY KEY, channel_id TEXT NOT NULL REFERENCES channels(id),
                        title TEXT NOT NULL, description TEXT NOT NULL);
                    CREATE INDEX videos_channel ON videos(channel_id);
                    CREATE TABLE transcripts(video_id TEXT NOT NULL REFERENCES videos(id),
                        language TEXT NOT NULL, source TEXT NOT NULL CHECK(source IN ('youtube','generate')),
                        source_mode TEXT NOT NULL, config TEXT NOT NULL, updated_at TEXT NOT NULL,
                        PRIMARY KEY(video_id,language,source,source_mode),
                        CHECK(source <> 'youtube' OR source_mode IN ('manual','auto_generated','translated','unknown')));
                    CREATE INDEX transcripts_source ON transcripts(source,language,video_id);
                    CREATE TABLE transcript_parts(video_id TEXT NOT NULL, language TEXT NOT NULL,
                        source TEXT NOT NULL, source_mode TEXT NOT NULL,
                        position INTEGER NOT NULL CHECK(position>=0),
                        start REAL NOT NULL CHECK(start>=0), duration REAL NOT NULL CHECK(duration>=0),
                        text TEXT NOT NULL, PRIMARY KEY(video_id,language,source,source_mode,position),
                        FOREIGN KEY(video_id,language,source,source_mode) REFERENCES transcripts(video_id,language,source,source_mode));
                    PRAGMA user_version=2;
                    COMMIT;
                """)
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA journal_mode=WAL")
            logger.info(
                "Collector database ready; schema=%d WAL enabled",
                SCHEMA_VERSION,
                extra={"phase": "database_open"},
            )
        except (ValueError, sqlite3.Error):
            self.db.close()
            raise

    def save_channel(self, channel: Channel) -> None:
        identifier(channel.id)
        with self.db:
            self.db.execute(
                """INSERT INTO channels VALUES(?,?,?) ON CONFLICT(id)
                DO UPDATE SET title=excluded.title,url=excluded.url""",
                (channel.id, channel.title, channel.url),
            )

    def _save_inventory(self, videos: list[Video]) -> None:
        for video in videos:
            identifier(video.id)
            identifier(video.channel_id)
        # Complete metadata updates the row, except that an empty description or a
        # fallback title (the video ID) never replaces stored text. Flat-listing
        # metadata (complete=False) only fills a missing description or fallback
        # title, so a truncated snippet cannot overwrite full metadata.
        rows = [(v.id, v.channel_id, v.title, v.description) for v in videos]
        self.db.executemany(
            """INSERT INTO videos VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET
            channel_id=excluded.channel_id,
            title=CASE WHEN excluded.title=excluded.id THEN videos.title ELSE excluded.title END,
            description=CASE WHEN excluded.description='' THEN videos.description ELSE excluded.description END""",
            [row for v, row in zip(videos, rows, strict=True) if v.complete],
        )
        self.db.executemany(
            """INSERT INTO videos VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET
            channel_id=excluded.channel_id,
            title=CASE WHEN videos.title=videos.id THEN excluded.title ELSE videos.title END,
            description=CASE WHEN videos.description='' THEN excluded.description ELSE videos.description END""",
            [row for v, row in zip(videos, rows, strict=True) if not v.complete],
        )

    def save_inventory(self, videos: list[Video]) -> None:
        with self.db:
            self._save_inventory(videos)
        logger.debug(
            "Inventory committed; videos=%d",
            len(videos),
            extra={"phase": "inventory_commit"},
        )

    def cached(
        self,
        video_id: str,
        source: str,
        config: str,
        *,
        language: str | None = None,
        source_mode: str | None = None,
    ) -> bool:
        if source == "youtube":
            if not language:
                raise ValueError("YouTube cache lookup requires a language.")
            language = language.casefold()
            condition = LANGUAGE_FAMILY_SQL
            params = (video_id, source, language, language, language)
        else:
            condition = "config=? AND source_mode=?"
            params = (video_id, source, config, source_mode)
        return (
            self.db.execute(
                "SELECT 1 FROM transcripts t WHERE video_id=? AND source=? AND "
                + condition
                + " AND EXISTS(SELECT 1 FROM transcript_parts p WHERE p.video_id=t.video_id "
                "AND p.language=t.language AND p.source=t.source AND p.source_mode=t.source_mode) LIMIT 1",
                params,
            ).fetchone()
            is not None
        )

    def has_transcript(
        self,
        video_id: str,
        *,
        source: str | None = None,
        language: str | None = None,
        source_mode: str | None = None,
    ) -> bool:
        """Tell whether a transcript exists; optional filters narrow the key.

        ``language`` is a requested language and matches its family (same rule
        as the cache lookup); ``source`` and ``source_mode`` match exactly.
        """
        where, params = ["video_id=?"], [video_id]
        if source is not None:
            where.append("source=?")
            params.append(source)
        if source_mode is not None:
            where.append("source_mode=?")
            params.append(source_mode)
        if language:
            language = language.casefold()
            where.append(LANGUAGE_FAMILY_SQL)
            params += [language, language, language]
        return (
            self.db.execute(
                "SELECT 1 FROM transcripts WHERE " + " AND ".join(where) + " LIMIT 1",
                params,
            ).fetchone()
            is not None
        )

    def _drop_replaced_tracks(
        self, video_id: str, requested: str, language: str, source_mode: str
    ) -> None:
        """Delete other direct rows of the requested family; caller owns the transaction."""
        where = (
            "video_id=? AND source='youtube' AND "
            + LANGUAGE_FAMILY_SQL
            + " AND NOT (language=? AND source_mode=?)"
        )
        params = (video_id, requested, requested, requested, language, source_mode)
        self.db.execute("DELETE FROM transcript_parts WHERE " + where, params)
        self.db.execute("DELETE FROM transcripts WHERE " + where, params)

    def save_video(
        self,
        video: Video,
        source: str,
        config: str,
        segments: list[Segment],
        *,
        language: str,
        source_mode: str,
        requested_language: str | None = None,
    ) -> None:
        """Save one transcript atomically.

        For a direct (youtube) save with ``requested_language``, other youtube
        rows of the same video in the requested-language family but with a
        different (language, source_mode) are replaced in the same transaction,
        so a refresh that picks another track does not leave stale text behind.
        """
        identifier(source_mode)
        identifier(language)
        if requested_language is not None:
            identifier(requested_language)
        if (
            source not in {"youtube", "generate"}
            or (
                source == "youtube"
                and source_mode
                not in {"manual", "auto_generated", "translated", "unknown"}
            )
            or not any(s.text.strip() for s in segments)
        ):
            raise ValueError("A valid source and non-empty transcript are required.")
        for segment in segments:
            if (
                not math.isfinite(segment.start)
                or not math.isfinite(segment.duration)
                or segment.start < 0
                or segment.duration < 0
            ):
                raise ValueError("Transcript timing must be finite and nonnegative.")
        started = perf_counter()
        logger.debug(
            "Video %s transcript transaction started; segments=%d",
            video.id,
            len(segments),
            extra={
                "phase": "transcript_transaction",
                "video_id": video.id,
                "segments": len(segments),
            },
        )
        try:
            with self.db:
                self._save_inventory([video])
                key = (video.id, language, source, source_mode)
                if (
                    source == "youtube"
                    and requested_language
                    and language_in_family(language, requested_language)
                ):
                    self._drop_replaced_tracks(
                        video.id, requested_language.casefold(), language, source_mode
                    )
                self.db.execute(
                    "DELETE FROM transcript_parts WHERE video_id=? AND language=? AND source=? AND source_mode=?",
                    key,
                )
                self.db.execute(
                    """INSERT INTO transcripts VALUES(?,?,?,?,?,?) ON CONFLICT(video_id,language,source,source_mode)
                    DO UPDATE SET config=excluded.config,updated_at=excluded.updated_at""",
                    (*key, config, datetime.now(UTC).isoformat()),
                )
                self.db.executemany(
                    "INSERT INTO transcript_parts VALUES(?,?,?,?,?,?,?,?)",
                    [
                        (*key, i, s.start, s.duration, s.text)
                        for i, s in enumerate(segments)
                    ],
                )
        except BaseException:
            logger.warning(
                "Video %s transcript transaction rolled back; previous transcript retained",
                video.id,
                extra={"phase": "transcript_rollback", "video_id": video.id},
            )
            raise
        logger.info(
            "Video %s transcript committed; language=%s source=%s source_mode=%s segments=%d elapsed=%.3fs",
            video.id,
            language,
            source,
            source_mode,
            len(segments),
            perf_counter() - started,
            extra={
                "phase": "transcript_commit",
                "video_id": video.id,
                "language": language,
                "source_mode": source_mode,
                "segments": len(segments),
                "elapsed_seconds": perf_counter() - started,
            },
        )

    def close(self) -> None:
        self.db.close()
