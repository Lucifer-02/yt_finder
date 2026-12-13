"""Run the real Python functions and the proven Lean models on the same inputs.

Usage (from the repository root):
    cd verification/lean && lake build && cd ../..
    uv run --locked python verification/differential.py [cases] [seed]
"""

import bisect
import contextlib
import logging
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

from transcript_collector import pipeline
from transcript_collector.contracts import Channel, Segment, Video
from transcript_collector.engines import whisper
from transcript_collector.errors import (
    CaptionsUnavailable,
    SourceBlocked,
    SourceError,
    TranscriptionError,
    VideoNotReady,
)
from transcript_collector.store import TranscriptStore
from video_filter.corpus import Corpus
from video_filter.filtering import VideoFilter, VideoFilters
from video_search.cache import EmbeddingStore
from video_search.documents import (
    TranscriptSegment,
    VideoTranscript,
    validate_videos,
    windows_for_video,
)
from video_search.search import SearchEngine

ORACLE = Path(__file__).parent / "lean" / ".lake" / "build" / "bin" / "oracle"


def ints(*values) -> str:
    return " ".join(str(int(v)) for v in values)


def split_case(rng):
    limit = rng.randint(4, 40)
    search = rng.randint(1, limit - 1)
    size = rng.randint(1, limit * 6)
    table = {}

    def speech(window, _options):
        # Sorted, non-overlapping speech spans inside the search window.
        points = sorted(
            rng.sample(range(search + 1), 2 * rng.randint(0, (search + 1) // 2))
        )
        spans = [{"start": a, "end": b} for a, b in zip(points[::2], points[1::2])]
        table[window[0]] = spans
        return spans

    with (
        patch.object(whisper, "SAMPLE_RATE", 1),
        patch.object(whisper, "CHUNK_SECONDS", limit),
        patch.object(whisper, "CUT_SEARCH_SECONDS", search),
        patch("faster_whisper.vad.get_speech_timestamps", speech),
    ):
        chunks = list(whisper.split_audio(list(range(size))))
    assert [x for _, c in chunks for x in c] == list(range(size))
    assert [o for o, _ in chunks] == [c[0] for _, c in chunks]
    request = [size, limit, search, len(table)]
    for low, spans in table.items():
        request += [low, len(spans)] + [v for s in spans for v in s.values()]
    return "split " + ints(*request), ints(*(len(c) for _, c in chunks))


def windows_case(rng):
    window = rng.randint(1, 60)
    stride = rng.randint(1, window)
    count = rng.randint(0, 25)
    starts = [rng.randint(0, 200) for _ in range(count)]
    if rng.random() < 0.7:
        starts.sort()
    # The duration doubles as a unique id so groups can be compared exactly.
    segments = [(a, rng.randint(0, 20) * 100 + i) for i, a in enumerate(starts)]
    video = VideoTranscript("v", "t", ())
    windows = windows_for_video(
        video,
        tuple(TranscriptSegment(f"s{d % 100}", a, d) for a, d in segments),
        window=window,
        stride=stride,
    )
    request = [window, stride, count] + [v for s in segments for v in s]
    # The oracle returns whole groups; derive Python's (start, end, text) from them.
    return "windows " + ints(*request), [
        (w["start"], w["end"], w["text"]) for w in windows
    ]


def decode_windows(reply):
    values, result, i = list(map(int, reply.split())), [], 0
    while i < len(values):
        anchor, size = values[i], values[i + 1]
        group = [(values[i + 2 + 2 * k], values[i + 3 + 2 * k]) for k in range(size)]
        end = max(a + d for a, d in group)
        result.append((anchor, end, " ".join(f"s{d % 100}" for _, d in group)))
        i += 2 + 2 * size
    return result


TEXTS = [
    "xin chào",
    "Xin chào!",
    "cảm ơn",
    "...",
    "♪",
    "amara.org",
    "Hãy subscribe Ghiền Mì Gõ",
]


def filter_case(rng):
    texts = [
        rng.choice(TEXTS[: rng.randint(1, len(TEXTS))])
        for _ in range(rng.randint(0, 20))
    ]
    segments = [Segment(t, i, 1) for i, t in enumerate(texts)]
    kept, dropped, collapsed = whisper.filter_hallucinations(segments)
    keys = [whisper._normalize(t) for t in texts]
    ids = {k: n for n, k in enumerate(dict.fromkeys(keys))}
    request = [len(texts)]
    for i, key in enumerate(keys):
        request += [ids[key], i, any(m in key for m in whisper.HALLUCINATION_MARKERS)]
    return "filter " + ints(*request), ints(
        dropped, collapsed, *(s.start for s in kept)
    )


def moments_case(rng, engine):
    top, per = rng.randint(1, 5), rng.randint(1, 4)
    passages, scores = [], []
    # The engine drops identical records before scoring, so generate distinct ones.
    spans = {
        (rng.randint(0, 6), start, start + rng.randint(0, 60))
        for start in (rng.randint(0, 120) for _ in range(rng.randint(1, 30)))
    }
    for video, start, end in sorted(spans, key=lambda _: rng.random()):
        passages.append(
            {
                "video_id": str(video),
                "channel_id": "c",
                "channel_title": "c",
                "title": "t",
                "transcript_source": "youtube",
                "source_mode": "manual",
                "language": "vi",
                "transcript_config": "",
                "start": start,
                "end": end,
                "text": "x",
            }
        )
        scores.append(rng.randint(0, 5))  # many ties; 0 means "no match"
    with patch(
        "video_search.search.exact_scores",
        return_value=np.array(scores, dtype=np.float64),
    ):
        results = engine.search_windows("q", passages, top=top, moments_per_video=per)
    ranked = sorted(
        (i for i, s in enumerate(scores) if s > 0), key=lambda i: -scores[i]
    )
    request = [top, per, len(ranked)]
    for i in ranked:
        request += [passages[i][k] for k in ("video_id", "start", "end")]
    expected = []
    for r in results:
        expected += [r["video_id"], len(r["moments"])]
        expected += [v for m in r["moments"] for v in (m["start"], m["end"])]
    return "moments " + ints(*request), ints(*expected)


class Source:
    """Fake source whose behaviour per video is chosen by the test."""

    transcript_mode = "manual"
    transcript_language = "vi"

    def __init__(self, plan):
        self.plan = plan

    def playlist_videos(self, _url):
        return list(self.plan)

    def videos(self, channel):
        return [Video(v, channel.id, v) for v in self.plan]

    def transcript(self, video_id):
        failure = {
            "no_captions": CaptionsUnavailable,
            "not_ready": VideoNotReady,
            "source_error": SourceError,
            "os_error": OSError,
            "value_error": ValueError,
            "transcription_error": TranscriptionError,
            "blocked": SourceBlocked,
        }.get(self.plan[video_id])
        if failure:
            raise failure("fake")
        return [Segment(" " if self.plan[video_id] == "empty" else "ok", 0, 1)]


OUTCOMES = {  # plan -> Lean outcome
    "cached": 0,
    "ok": 1,
    "no_captions": 2,
    "not_ready": 2,
    "empty": 2,
    "resolve_not_ready": 2,
    "source_error": 3,
    "os_error": 3,
    "value_error": 3,
    "transcription_error": 3,
    "resolve_error": 3,
    "blocked": 4,
    "resolve_blocked": 4,
}


def counts_case(rng):
    by_playlist = rng.random() < 0.6
    names = [n for n in OUTCOMES if by_playlist or not n.startswith("resolve")]
    if rng.random() < 0.5:  # exercise long runs without an early stop too
        names = [n for n in names if not n.endswith("blocked")]
    plan = {f"video_{i:05d}": rng.choice(names) for i in range(rng.randint(0, 10))}
    channel = Channel("c", "c", "https://example.test/c")
    source = Source(plan)

    def resolve(url):
        video_id = url.rsplit("=", 1)[1]
        failure = {
            "resolve_not_ready": VideoNotReady,
            "resolve_error": SourceError,
            "resolve_blocked": SourceBlocked,
        }.get(plan[video_id])
        if failure:
            raise failure("fake")
        return channel, Video(video_id, channel.id, video_id)

    with (
        tempfile.TemporaryDirectory() as directory,
        contextlib.closing(
            TranscriptStore(str(Path(directory) / "db.sqlite3"))
        ) as store,
    ):
        store.save_channel(channel)
        for video_id, name in plan.items():
            if name == "cached":
                store.save_video(
                    Video(video_id, "c", video_id),
                    "youtube",
                    "",
                    [Segment("old", 0, 1)],
                    language="vi",
                    source_mode="manual",
                    requested_language="vi",
                )
        if by_playlist:
            source.resolve_video = resolve
            counts = pipeline.index_playlist(source, store, "url", "vi", mode="direct")
        else:
            counts = pipeline.index_channel(source, store, channel, "vi", mode="direct")
    assert counts["listed"] == len(plan)
    request = [len(plan)] + [OUTCOMES[n] for n in plan.values()]
    keys = ("cached", "indexed", "unavailable", "errors", "blocked", "deferred")
    return "counts " + ints(*request), ints(*(counts[k] for k in keys))


# Priority documented in ARCHITECTURE.md: YouTube modes first, then generated.
VERSIONS = [
    ("youtube", "manual"),
    ("youtube", "auto_generated"),
    ("youtube", "translated"),
    ("youtube", "unknown"),
    ("generate", "other"),
    ("generate", "whisper"),
]


def select_case(rng):
    """The real SQL filter against the model of its selection loop."""
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "db.sqlite3")
        with contextlib.closing(TranscriptStore(path)) as store:
            store.save_channel(Channel("c", "c", "https://example.test/c"))
            db = store.db
            versions = []
            with db:
                for video in range(rng.randint(1, 5)):
                    db.execute(
                        "INSERT INTO videos VALUES(?,?,?,?)", (str(video), "c", "t", "")
                    )
                    for rank in rng.sample(range(6), rng.randint(0, 4)):
                        source, mode = VERSIONS[rank]
                        key = (str(video), "vi", source, mode)
                        db.execute(
                            "INSERT INTO transcripts VALUES(?,?,?,?,?,?)",
                            (*key, "", "2026-01-01"),
                        )
                        # Stored order is shuffled; blank text makes a part unusable.
                        parts = [
                            (rng.randint(0, 50), rng.choice(["x", "x", "  "]))
                            for _ in range(rng.randint(0, 4))
                        ]
                        for position, (start, text) in enumerate(parts):
                            db.execute(
                                "INSERT INTO transcript_parts VALUES(?,?,?,?,?,?,?,?)",
                                (*key, position, start, 1, text),
                            )
                        starts = sorted(a for a, text in parts if text.strip())
                        versions.append((video, rank, starts))
        by_where = rng.random() < 0.5
        if not by_where:  # the default vi/auto policy never falls back to "other"
            versions = [v for v in versions if VERSIONS[v[1]][1] != "other"]
        with contextlib.closing(Corpus(path)) as corpus:
            selector = VideoFilter(corpus)
            videos = (
                selector.select_where("language = 'vi'")
                if by_where
                else selector.select(VideoFilters())
            )
    versions.sort(key=lambda v: (v[0], v[1]))
    request = [len(versions)]
    for video, rank, starts in versions:
        request += [video, rank, len(starts)] + [x for a in starts for x in (a, 1)]
    expected = []
    for v in videos:
        meta = dict(v.metadata)
        rank = VERSIONS.index((meta["transcript_source"], meta["source_mode"]))
        expected += [v.video_id, rank, len(v.segments)]
        expected += [int(s.start) for s in v.segments]
    return "select " + ints(*request), ints(*expected)


def bisect_case(rng):
    values = [rng.randint(0, 20) for _ in range(rng.randint(0, 15))]
    if rng.random() < 0.6:
        values.sort()
    x = rng.randint(-2, 22)
    return "bisect " + ints(x, len(values), *values), ints(
        bisect.bisect_left(values, x)
    )


def search_case(rng, engine):
    """Whole path: videos -> windows -> ranking -> moments -> attributed results."""
    top, per = rng.randint(1, 5), rng.randint(1, 4)
    videos, table, request_videos = [], {}, []
    for video in range(rng.randint(1, 5)):
        starts = sorted(rng.randint(0, 200) for _ in range(rng.randint(1, 8)))
        segments = tuple(
            TranscriptSegment(f"w{video}-{i}", a, rng.randint(0, 40))
            for i, a in enumerate(starts)
        )
        tag = rng.randint(0, 99)  # arbitrary metadata must come back untouched
        videos.append(
            VideoTranscript(str(video), "t", segments, metadata=(("tag", str(tag)),))
        )
        request_videos += [video, tag, len(segments)]
        request_videos += [v for s in segments for v in (s.start, s.duration)]
    engine.prepare(videos)
    for p in engine.passages:
        table[p["video_id"], p["start"]] = rng.randint(0, 5)
    with patch(
        "video_search.search.exact_scores",
        lambda _query, passages: np.array(
            [table[p["video_id"], p["start"]] for p in passages], dtype=np.float64
        ),
    ):
        results = engine.search("q", videos, top=top, moments_per_video=per)
    request = [engine.window_seconds, engine.stride_seconds, top, per, len(videos)]
    request += request_videos + [len(table)]
    for (video, start), score in table.items():
        request += [video, start, score]
    expected = []
    for r in results:
        expected += [r["video_id"], r["tag"], len(r["moments"])]
        expected += [v for m in r["moments"] for v in (m["start"], m["end"])]
    return "search " + ints(*request), ints(*expected)


def accepts_case(rng):
    """The runtime input check against the proven decision procedure."""
    videos, request = [], [0]
    for _ in range(rng.randint(0, 4)):
        video, tag = rng.randint(0, 3), rng.randint(0, 1)
        starts = [rng.randint(-1, 4) for _ in range(rng.randint(0, 3))]
        if rng.random() < 0.7:
            starts.sort()
        copies = 2 if rng.random() < 0.2 else 1  # exact repeats must be accepted
        for _ in range(copies):
            segments = tuple(TranscriptSegment("x", a, 1) for a in starts)
            videos.append(
                VideoTranscript(
                    str(video), "t", segments, metadata=(("tag", str(tag)),)
                )
            )
            request += [video, tag, len(starts)] + [v for a in starts for v in (a, 1)]
    request[0] = len(videos)
    try:
        validate_videos(videos)
        accepted = 1
    except ValueError:
        accepted = 0
    return "accepts " + ints(*request), ints(accepted)


def main() -> int:
    logging.disable(logging.CRITICAL)
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    failed = 0
    with (
        tempfile.TemporaryDirectory() as directory,
        contextlib.closing(EmbeddingStore(str(Path(directory) / "s.sqlite3"))) as cache,
    ):
        engine = SearchEngine(cache, mode="exact")
        makers = {
            "split": split_case,
            "windows": windows_case,
            "filter": filter_case,
            "moments": lambda rng: moments_case(rng, engine),
            "counts": counts_case,
            "select": select_case,
            "bisect": bisect_case,
            "accepts": accepts_case,
            "search": lambda rng: search_case(rng, engine),
        }
        for name, make in makers.items():
            rng = random.Random(f"{seed}:{name}")
            cases = [make(rng) for _ in range(total)]
            replies = subprocess.run(
                [str(ORACLE)],
                input="".join(request + "\n" for request, _ in cases),
                capture_output=True,
                text=True,
                check=True,
            ).stdout.split("\n")
            bad = [
                (request, expected, reply)
                for (request, expected), reply in zip(cases, replies)
                if (decode_windows(reply) if name == "windows" else reply) != expected
            ]
            print(f"{name}: {len(cases) - len(bad)}/{len(cases)} agree")
            if bad:
                failed += 1
                print("  first mismatch:", min(bad, key=lambda b: len(b[0])))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
