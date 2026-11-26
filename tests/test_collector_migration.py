"""Collector opens only schema v2; older or unknown schemas are rejected untouched."""

import contextlib
import sqlite3
import tempfile
import unittest
from pathlib import Path

from transcript_collector.contracts import Channel, Segment, Video
from transcript_collector.store import TranscriptStore


class MigrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "results.sqlite3"

    def v1(self):
        with contextlib.closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE channels(id TEXT PRIMARY KEY,title TEXT,url TEXT);
                CREATE TABLE videos(id TEXT PRIMARY KEY,channel_id TEXT,title TEXT,description TEXT);
                CREATE TABLE transcripts(video_id TEXT,language TEXT,source TEXT,config TEXT,updated_at TEXT,
                    PRIMARY KEY(video_id,language,source));
                CREATE TABLE transcript_parts(video_id TEXT,language TEXT,source TEXT,position INTEGER,start REAL,duration REAL,text TEXT,
                    PRIMARY KEY(video_id,language,source,position));
                INSERT INTO channels VALUES('c','channel','url');
                INSERT INTO videos VALUES('v','c','title','description');
                INSERT INTO transcripts VALUES('v','vi','youtube','vi,en','timestamp');
                INSERT INTO transcripts VALUES('v','vi','whisper','medium','timestamp');
                INSERT INTO transcript_parts VALUES('v','vi','youtube',0,1.5,2.5,'caption');
                INSERT INTO transcript_parts VALUES('v','vi','whisper',0,2,3,'speech');
                PRAGMA user_version=1;
            """)

    def test_v1_rejected_without_migration_or_deletion(self):
        self.v1()
        before = self.path.read_bytes()
        with self.assertRaises(ValueError) as ctx:
            TranscriptStore(str(self.path))
        self.assertIn("Incompatible collector database", str(ctx.exception))
        self.assertEqual(before, self.path.read_bytes())
        with contextlib.closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertEqual(
                sorted(
                    r[0] for r in db.execute("SELECT DISTINCT source FROM transcripts")
                ),
                ["whisper", "youtube"],
            )

    def test_unknown_tables_rejected_without_migration(self):
        self.v1()
        with contextlib.closing(sqlite3.connect(self.path)) as db:
            db.execute("CREATE TABLE untouched(note TEXT)")
            db.execute("INSERT INTO untouched VALUES('keep')")
            db.commit()
        before = self.path.read_bytes()
        with self.assertRaises(ValueError) as ctx:
            TranscriptStore(str(self.path))
        self.assertIn("Incompatible collector database", str(ctx.exception))
        with contextlib.closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("PRAGMA user_version").fetchone()[0], 1)
            self.assertEqual(
                db.execute("SELECT note FROM untouched").fetchone()[0], "keep"
            )
        self.assertEqual(before, self.path.read_bytes())

    def test_engine_modes_and_subtitle_modes_have_independent_segments(self):
        with contextlib.closing(TranscriptStore(str(self.path))) as store:
            store.save_channel(Channel("c", "channel", "url"))
            for source, mode in [
                ("youtube", "manual"),
                ("youtube", "translated"),
                ("generate", "whisper"),
                ("generate", "other-engine"),
            ]:
                store.save_video(
                    Video("v", "c", "title"),
                    source,
                    "model",
                    [Segment(mode, 0, 1)],
                    language="vi",
                    source_mode=mode,
                )
            rows = [
                tuple(r)
                for r in store.db.execute(
                    "SELECT source,source_mode,text FROM transcript_parts ORDER BY source,source_mode"
                )
            ]
            self.assertEqual(
                rows,
                [
                    ("generate", "other-engine", "other-engine"),
                    ("generate", "whisper", "whisper"),
                    ("youtube", "manual", "manual"),
                    ("youtube", "translated", "translated"),
                ],
            )
            self.assertEqual(
                store.db.execute("PRAGMA foreign_key_check").fetchall(), []
            )
