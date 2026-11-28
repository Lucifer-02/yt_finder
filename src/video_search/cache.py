"""Search-owned binary vectors, token splits and full-text index."""

import hashlib
import json
import logging
import sqlite3
from pathlib import Path
from time import perf_counter

import numpy as np

from .lexical import accented_tokens, folded_tokens, fts_expression

logger = logging.getLogger(__name__)


tokens = folded_tokens


def lexical_signature(passages) -> str:
    signature = hashlib.sha256()
    for p in passages:
        signature.update(json.dumps(p, ensure_ascii=False, sort_keys=True).encode())
    return signature.hexdigest()


class EmbeddingStore:
    def __init__(self, path: str):
        db_path = Path(path).expanduser().resolve()
        if path != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(
            ":memory:" if path == ":memory:" else str(db_path), timeout=60
        )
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
            CREATE VIRTUAL TABLE IF NOT EXISTS lexical_windows_v5 USING fts5(
                accented, folded, tokenize="unicode61 remove_diacritics 0");
            CREATE TABLE IF NOT EXISTS lexical_rows_v5 (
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
        fingerprint = fingerprint or lexical_signature(passages)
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
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute(
                "SELECT value FROM search_state WHERE name='lexical-v5'"
            ).fetchone()
            if row is None or row[0] != fingerprint:
                added = 0
                current = {
                    key: (rowid, position)
                    for key, rowid, position in self.db.execute(
                        "SELECT key,id,position FROM lexical_rows_v5"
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
                        "INSERT INTO lexical_rows_v5(key,position) VALUES(?,?)",
                        (key, unique_pos),
                    )
                    self.db.execute(
                        "INSERT INTO lexical_windows_v5(rowid,accented,folded) "
                        "VALUES(?,?,?)",
                        (
                            cursor.lastrowid,
                            " ".join(accented_tokens(indexed)),
                            " ".join(folded_tokens(indexed)),
                        ),
                    )
                self.db.executemany(
                    "UPDATE lexical_rows_v5 SET position=? WHERE id=?", positions
                )
                removed = [(value[0],) for value in current.values()]
                self.db.executemany(
                    "DELETE FROM lexical_windows_v5 WHERE rowid=?", removed
                )
                self.db.executemany("DELETE FROM lexical_rows_v5 WHERE id=?", removed)
                self.db.execute(
                    "INSERT OR REPLACE INTO search_state VALUES('lexical-v5',?)",
                    (fingerprint,),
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
                "SELECT r.key,bm25(lexical_windows_v5) FROM lexical_windows_v5 "
                "JOIN lexical_rows_v5 r ON r.id=lexical_windows_v5.rowid "
                "WHERE lexical_windows_v5 MATCH ?",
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
