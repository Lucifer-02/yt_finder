"""Search-owned binary vectors, token splits and full-text index."""

import contextlib
import hashlib
import json
import logging
import re
import sqlite3
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HASHTAG_LINE_RE = re.compile(r"^(?:#\S+\s*)+$")
_DECORATION_LINE_RE = re.compile(r"^[\W_]+$")
# v5: per-window index no longer holds the video-level description (own tables _v4);
# lexical-v4 fingerprints built on lexical_rows_v3 with description columns are stale.
_LEXICAL_STATE_KEY = "lexical-v5"
# BM25 weights: title_exact, title_folded, text_exact, text_folded.
_BM25_WEIGHTS = "3.5, 2.0, 2.0, 1.0"
_MAX_HYBRID_BIGRAMS = 16
# Tables owned by a transcript database; a vector cache must never share a file with them.
TRANSCRIPT_TABLES = frozenset({"channels", "videos", "transcripts", "transcript_parts"})


def fold_text(text: str) -> str:
    """Casefold and strip diacritics (including Vietnamese đ) for accent-blind matching."""
    normalized = unicodedata.normalize("NFKD", text.casefold()).replace("đ", "d")
    return "".join(c for c in normalized if not unicodedata.combining(c))


def diacritic_tokens(text: str) -> list[str]:
    """Tokenize while preserving Vietnamese diacritics in NFC lowercase form."""
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", fold_text(text))


def bigrams(sequence: Sequence[str]) -> list[tuple[str, str]]:
    """Adjacent token pairs, in order and with repeats."""
    return list(zip(sequence, sequence[1:]))


def clean_description(text: str, max_chars: int = 240) -> str:
    """Extract a concise, link-free snippet from a video description."""
    if not text or not text.strip():
        return ""
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = _URL_RE.sub("", raw_line).strip()
        if (
            not line
            or _HASHTAG_LINE_RE.fullmatch(line)
            or _DECORATION_LINE_RE.fullmatch(line)
        ):
            continue
        lines.append(line)
    compact = " ".join(" ".join(lines).split())
    if len(compact) <= max_chars:
        return compact
    trimmed = compact[:max_chars].rsplit(" ", 1)[0].strip()
    return trimmed or compact[:max_chars]


def _tokenize_field(text: str) -> tuple[str, str]:
    exact = diacritic_tokens(text)
    if not exact:
        return "", ""
    folded = [fold_text(term) for term in exact]
    return " ".join(exact), " ".join(term for term in folded if term)


def tokenize_window(passage: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """Return exact and folded FTS5 column strings for title and transcript text.

    The video-level description is deliberately absent: indexing it on every window
    would make a description-only term match all windows of a video and skew IDF.
    """
    title_exact, title_folded = _tokenize_field(str(passage.get("title") or ""))
    text_exact, text_folded = _tokenize_field(str(passage.get("text") or ""))
    return title_exact, title_folded, text_exact, text_folded


def lexical_signature(passages) -> str:
    signature = hashlib.sha256()
    for p in passages:
        signature.update(json.dumps(p, ensure_ascii=False, sort_keys=True).encode())
    return signature.hexdigest()


def _reject_transcript_database(db_path: Path) -> None:
    """Refuse a transcript database before any read-write open can touch it."""
    try:
        with contextlib.closing(
            sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True, timeout=60)
        ) as probe:
            names = {
                row[0]
                for row in probe.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
    except sqlite3.Error:
        return  # Not readable as SQLite; the read-write open reports the real error.
    if names & TRANSCRIPT_TABLES:
        raise ValueError(
            "The vector cache points at a transcript database; "
            "choose a separate cache file."
        )


class EmbeddingStore:
    def __init__(self, path: str):
        db_path = Path(path).expanduser().resolve()
        if path != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        if path != ":memory:" and db_path.exists():
            _reject_transcript_database(db_path)
        self.db = sqlite3.connect(
            ":memory:" if path == ":memory:" else str(db_path), timeout=60
        )
        try:
            self._create_tables()
        except BaseException:
            self.db.close()
            raise
        self._position_cache: tuple[str, int, dict[str, list[int]]] | None = None

    def _create_tables(self) -> None:
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS embedding_vectors (
                model TEXT NOT NULL, config TEXT NOT NULL, text_hash TEXT NOT NULL,
                dimension INTEGER NOT NULL, vector BLOB NOT NULL,
                PRIMARY KEY (model, config, text_hash));
            CREATE TABLE IF NOT EXISTS token_splits (
                config TEXT NOT NULL, text_hash TEXT NOT NULL, chunks TEXT NOT NULL,
                PRIMARY KEY (config, text_hash));
            CREATE TABLE IF NOT EXISTS search_state (name TEXT PRIMARY KEY, value TEXT);
            CREATE VIRTUAL TABLE IF NOT EXISTS lexical_windows_v4 USING fts5(
                title_exact, title_folded, text_exact, text_folded,
                tokenize='unicode61 remove_diacritics 0'
            );
            CREATE TABLE IF NOT EXISTS lexical_rows_v4 (
                id INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE,
                position INTEGER NOT NULL);
            """
        )

    def vectors(self, keys: list[str], model: str, config: str):
        result = {}
        unique = list(dict.fromkeys(keys))
        for offset in range(0, len(unique), 500):
            batch = unique[offset : offset + 500]
            marks = ",".join("?" for _ in batch)
            for key, dimension, blob in self.db.execute(
                "SELECT text_hash,dimension,vector FROM embedding_vectors "
                f"WHERE model=? AND config=? AND text_hash IN ({marks})",
                [model, config, *batch],
            ):
                vector = np.frombuffer(blob, dtype="<f4")
                if len(vector) != dimension or not np.isfinite(vector).all():
                    raise ValueError(
                        "Invalid cached embedding; use a separate search cache."
                    )
                result[key] = vector
        logger.debug(
            "Vector cache lookup: model=%s requested=%d hits=%d misses=%d",
            model,
            len(unique),
            len(result),
            len(unique) - len(result),
            extra={"phase": "vector_cache_lookup"},
        )
        return result

    def save_vectors(self, rows, model: str, config: str) -> None:
        values = []
        for text_hash, vector in rows:
            array = np.asarray(vector, dtype="<f4")
            if array.ndim != 1 or not array.size or not np.isfinite(array).all():
                raise ValueError("Embedding must be a finite nonempty vector.")
            values.append((model, config, text_hash, array.size, array.tobytes()))
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO embedding_vectors VALUES(?,?,?,?,?)", values
            )

        logger.debug(
            "Vector cache saved: model=%s vectors=%d",
            model,
            len(values),
            extra={"phase": "vector_cache_save"},
        )

    def splits(self, keys: list[str], config: str) -> dict[str, list[str]]:
        result = {}
        for offset in range(0, len(keys), 500):
            batch = keys[offset : offset + 500]
            marks = ",".join("?" for _ in batch)
            for key, chunks in self.db.execute(
                "SELECT text_hash,chunks FROM token_splits "
                f"WHERE config=? AND text_hash IN ({marks})",
                [config, *batch],
            ):
                result[key] = json.loads(chunks)
        return result

    def save_splits(self, rows: list[tuple[str, list[str]]], config: str) -> None:
        with self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO token_splits VALUES(?,?,?)",
                [
                    (config, key, json.dumps(chunks, ensure_ascii=False))
                    for key, chunks in rows
                ],
            )

    def _query_bm25(self, expression: str) -> list[tuple[str, float]]:
        return [
            (key, max(0.0, -float(score)))
            for key, score in self.db.execute(
                f"SELECT r.key, bm25(lexical_windows_v4, {_BM25_WEIGHTS}) "
                "FROM lexical_windows_v4 "
                "JOIN lexical_rows_v4 r ON r.id=lexical_windows_v4.rowid "
                "WHERE lexical_windows_v4 MATCH ?",
                (expression,),
            )
        ]

    def _index_passages(
        self, fingerprint: str, passages
    ) -> tuple[dict[str, list[int]], list[tuple[str, dict]]]:
        """Group identical passages by content key and remember the mapping."""
        key_to_positions: dict[str, list[int]] = {}
        unique_passages: list[tuple[str, dict]] = []
        for pos, passage in enumerate(passages):
            key = hashlib.sha256(
                json.dumps(passage, ensure_ascii=False, sort_keys=True).encode()
            ).hexdigest()
            if key not in key_to_positions:
                key_to_positions[key] = [pos]
                unique_passages.append((key, passage))
            else:
                key_to_positions[key].append(pos)
        self._position_cache = (fingerprint, len(passages), key_to_positions)
        return key_to_positions, unique_passages

    def lexical_scores(
        self,
        query: str,
        passages,
        fingerprint: str | None = None,
        *,
        keyword_query: bool = False,
    ) -> np.ndarray:
        """Synchronize and query FTS5 atomically across search processes."""
        started = perf_counter()
        scores = np.zeros(len(passages), dtype=np.float32)
        exact_seq = diacritic_tokens(query)
        folded_seq = [folded for term in exact_seq if (folded := fold_text(term))]
        terms = list(dict.fromkeys(folded_seq))
        if not terms or not passages:
            return scores

        exact_expression: str | None = None
        bigram_expression: str | None = None
        if keyword_query:
            if query.count('"') % 2:
                raise ValueError("Close the double quote around the search phrase.")
            folded_clauses: list[str] = []
            exact_clauses: list[str] = []
            for phrase, word in re.findall(r'"([^"]*)"|([^\s"]+)', query):
                part = phrase or word
                exact_parts = diacritic_tokens(part)
                folded_parts = [
                    folded for term in exact_parts if (folded := fold_text(term))
                ]
                if folded_parts:
                    if phrase:
                        folded_clauses.append('"' + " ".join(folded_parts) + '"')
                    else:
                        folded_clauses.extend('"' + term + '"' for term in folded_parts)
                if exact_parts:
                    if phrase:
                        exact_clauses.append('"' + " ".join(exact_parts) + '"')
                    else:
                        exact_clauses.extend('"' + term + '"' for term in exact_parts)
            unique_folded = list(dict.fromkeys(folded_clauses))
            expression = " AND ".join(
                f"{{title_folded text_folded}}: {clause}" for clause in unique_folded
            )
            unique_exact = list(dict.fromkeys(exact_clauses))
            if unique_exact and unique_exact != unique_folded:
                exact_expression = " AND ".join(
                    f"{{title_exact text_exact}}: {clause}" for clause in unique_exact
                )
        else:
            folded_or = " OR ".join('"' + t + '"' for t in terms)
            exact_terms = list(dict.fromkeys(exact_seq))
            exact_or = " OR ".join('"' + t + '"' for t in exact_terms)
            expression = (
                f"{{title_folded text_folded}}: ({folded_or}) "
                f"OR {{title_exact text_exact}}: ({exact_or})"
            )
            if len(exact_seq) >= 2:
                exact_bigrams = list(
                    dict.fromkeys(f'"{a} {b}"' for a, b in bigrams(exact_seq))
                )[:_MAX_HYBRID_BIGRAMS]
                folded_bigrams = list(
                    dict.fromkeys(f'"{a} {b}"' for a, b in bigrams(folded_seq))
                )[:_MAX_HYBRID_BIGRAMS]
                parts: list[str] = []
                if exact_bigrams:
                    parts.append(
                        "{title_exact text_exact}: ("
                        + " OR ".join(exact_bigrams)
                        + ")"
                    )
                if folded_bigrams:
                    parts.append(
                        "{title_folded text_folded}: ("
                        + " OR ".join(folded_bigrams)
                        + ")"
                    )
                if parts:
                    bigram_expression = " OR ".join(parts)

        if not expression:
            return scores

        provided_fingerprint = fingerprint is not None
        fingerprint = fingerprint or lexical_signature(passages)
        cached = self._position_cache
        key_to_positions: dict[str, list[int]]
        unique_passages: list[tuple[str, dict]] | None = None
        if (
            provided_fingerprint
            and cached is not None
            and cached[0] == fingerprint
            and cached[1] == len(passages)
        ):
            key_to_positions = cached[2]
        else:
            key_to_positions, unique_passages = self._index_passages(
                fingerprint, passages
            )

        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT value FROM search_state WHERE name=?", (_LEXICAL_STATE_KEY,)
            ).fetchone()
            if row is None or row[0] != fingerprint:
                if unique_passages is None:
                    key_to_positions, unique_passages = self._index_passages(
                        fingerprint, passages
                    )
                added = 0
                if row is None:
                    # Rebuild the v4 FTS index on its own row map; older tables stay untouched.
                    self.db.execute("DELETE FROM lexical_windows_v4")
                    self.db.execute("DELETE FROM lexical_rows_v4")
                current = {
                    key: (rowid, position)
                    for key, rowid, position in self.db.execute(
                        "SELECT key,id,position FROM lexical_rows_v4"
                    )
                }
                positions = []
                for unique_pos, (key, passage) in enumerate(unique_passages):
                    existing = current.pop(key, None)
                    if existing is not None:
                        if existing[1] != unique_pos:
                            positions.append((unique_pos, existing[0]))
                        continue
                    added += 1
                    cursor = self.db.execute(
                        "INSERT INTO lexical_rows_v4(key,position) VALUES(?,?)",
                        (key, unique_pos),
                    )
                    columns = tokenize_window(passage)
                    self.db.execute(
                        "INSERT INTO lexical_windows_v4("
                        "rowid,title_exact,title_folded,text_exact,text_folded"
                        ") VALUES(?,?,?,?,?)",
                        (cursor.lastrowid, *columns),
                    )
                self.db.executemany(
                    "UPDATE lexical_rows_v4 SET position=? WHERE id=?", positions
                )
                removed = [(value[0],) for value in current.values()]
                self.db.executemany(
                    "DELETE FROM lexical_windows_v4 WHERE rowid=?", removed
                )
                self.db.executemany("DELETE FROM lexical_rows_v4 WHERE id=?", removed)
                self.db.execute(
                    "INSERT OR REPLACE INTO search_state VALUES(?,?)",
                    (_LEXICAL_STATE_KEY, fingerprint),
                )
                logger.info(
                    "BM25 index updated: windows=%d added=%d removed=%d repositioned=%d",
                    len(passages),
                    added,
                    len(removed),
                    len(positions),
                    extra={"phase": "lexical_index_update"},
                )
            else:
                logger.info(
                    "BM25 index reused: windows=%d",
                    len(passages),
                    extra={"phase": "lexical_index_reuse"},
                )

            for key, bm in self._query_bm25(expression):
                for pos in key_to_positions.get(key, ()):
                    scores[pos] = bm
            if exact_expression is not None:
                for key, bm in self._query_bm25(exact_expression):
                    for pos in key_to_positions.get(key, ()):
                        if scores[pos] > 0:
                            scores[pos] += bm
            if bigram_expression is not None:
                for key, bm in self._query_bm25(bigram_expression):
                    for pos in key_to_positions.get(key, ()):
                        scores[pos] += 0.5 * bm

        logger.info(
            "BM25 retrieval complete: terms=%d matches=%d elapsed_seconds=%.3f",
            len(terms),
            np.count_nonzero(scores),
            perf_counter() - started,
            extra={"phase": "lexical_ready"},
        )
        return scores

    def close(self) -> None:
        self.db.close()
