"""Search-owned binary vectors, token splits and full-text index."""

import contextlib
import hashlib
import json
import logging
import re
import sqlite3
from pathlib import Path
from time import perf_counter

import numpy as np

from .lexical import LEXICAL_VERSION, accented_tokens, folded_tokens, fts_expression

logger = logging.getLogger(__name__)

LEXICAL_WINDOWS = f"lexical_windows_v{LEXICAL_VERSION}"
LEXICAL_ROWS = f"lexical_rows_v{LEXICAL_VERSION}"
LEXICAL_STATE = f"lexical-v{LEXICAL_VERSION}"
# Present in every search cache; any other non-empty database is someone else's file.
CACHE_MARKER_TABLE = "embedding_vectors"
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HASHTAG_LINE_RE = re.compile(r"^(?:#\S+\s*)+$")
_DECORATION_LINE_RE = re.compile(r"^[\W_]+$")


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


def lexical_signature(passages) -> str:
    signature = hashlib.sha256()
    for p in passages:
        signature.update(json.dumps(p, ensure_ascii=False, sort_keys=True).encode())
    return signature.hexdigest()


def _reject_foreign_database(db_path: Path) -> None:
    """Refuse another application's database before a read-write open touches it."""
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
    if names and CACHE_MARKER_TABLE not in names:
        raise ValueError(
            "The vector cache points at an existing database that is not a search "
            "cache (for example a transcript database); choose a separate cache file."
        )


class EmbeddingStore:
    def __init__(self, path: str):
        db_path = Path(path).expanduser().resolve()
        if path != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
            if db_path.exists():
                _reject_foreign_database(db_path)
        self.db = sqlite3.connect(
            ":memory:" if path == ":memory:" else str(db_path), timeout=60
        )
        # Content-key positions of the last indexed passage list, by fingerprint.
        self._position_cache: tuple[str, int, dict[str, list[int]]] | None = None
        try:
            self._create_tables()
        except BaseException:
            self.db.close()
            raise

    def _create_tables(self) -> None:
        self.db.executescript(
            f"""
            CREATE TABLE IF NOT EXISTS embedding_vectors (
                model TEXT NOT NULL, config TEXT NOT NULL, text_hash TEXT NOT NULL,
                dimension INTEGER NOT NULL, vector BLOB NOT NULL,
                PRIMARY KEY (model, config, text_hash));
            CREATE TABLE IF NOT EXISTS token_splits (
                config TEXT NOT NULL, text_hash TEXT NOT NULL, chunks TEXT NOT NULL,
                PRIMARY KEY (config, text_hash));
            CREATE TABLE IF NOT EXISTS search_state (name TEXT PRIMARY KEY, value TEXT);
            CREATE VIRTUAL TABLE IF NOT EXISTS {LEXICAL_WINDOWS} USING fts5(
                accented, folded, tokenize="unicode61 remove_diacritics 0");
            CREATE TABLE IF NOT EXISTS {LEXICAL_ROWS} (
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
        expression = fts_expression(query, keyword_query)
        if not expression or not passages:
            return scores
        cached = self._position_cache
        unique_passages = None
        if (
            fingerprint is not None
            and cached is not None
            and cached[:2] == (fingerprint, len(passages))
        ):
            key_to_positions = cached[2]
        else:
            fingerprint = fingerprint or lexical_signature(passages)
            key_to_positions, unique_passages = self._index_passages(
                fingerprint, passages
            )
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT value FROM search_state WHERE name=?", (LEXICAL_STATE,)
            ).fetchone()
            if row is None or row[0] != fingerprint:
                if unique_passages is None:
                    key_to_positions, unique_passages = self._index_passages(
                        fingerprint, passages
                    )
                added = 0
                current = {
                    key: (rowid, position)
                    for key, rowid, position in self.db.execute(
                        f"SELECT key,id,position FROM {LEXICAL_ROWS}"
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
                    indexed = passage["text"] + " " + passage["title"]
                    cursor = self.db.execute(
                        f"INSERT INTO {LEXICAL_ROWS}(key,position) VALUES(?,?)",
                        (key, unique_pos),
                    )
                    self.db.execute(
                        f"INSERT INTO {LEXICAL_WINDOWS}(rowid,accented,folded) "
                        "VALUES(?,?,?)",
                        (
                            cursor.lastrowid,
                            " ".join(accented_tokens(indexed)),
                            " ".join(folded_tokens(indexed)),
                        ),
                    )
                self.db.executemany(
                    f"UPDATE {LEXICAL_ROWS} SET position=? WHERE id=?", positions
                )
                removed = [(value[0],) for value in current.values()]
                self.db.executemany(
                    f"DELETE FROM {LEXICAL_WINDOWS} WHERE rowid=?", removed
                )
                self.db.executemany(f"DELETE FROM {LEXICAL_ROWS} WHERE id=?", removed)
                self.db.execute(
                    "INSERT OR REPLACE INTO search_state VALUES(?,?)",
                    (LEXICAL_STATE, fingerprint),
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
            for key, score in self.db.execute(
                f"SELECT r.key,bm25({LEXICAL_WINDOWS}) FROM {LEXICAL_WINDOWS} "
                f"JOIN {LEXICAL_ROWS} r ON r.id={LEXICAL_WINDOWS}.rowid "
                f"WHERE {LEXICAL_WINDOWS} MATCH ?",
                (expression,),
            ):
                bm = -score
                for pos in key_to_positions.get(key, ()):
                    scores[pos] = bm
        logger.info(
            "BM25 retrieval complete: matches=%d elapsed_seconds=%.3f",
            np.count_nonzero(scores),
            perf_counter() - started,
            extra={"phase": "lexical_ready"},
        )
        return scores

    def close(self) -> None:
        self.db.close()
