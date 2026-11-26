"""Hybrid (RRF + Cross-Encoder), vector/semantic, keyword (BM25), and exact retrieval."""

import logging
import math
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from time import perf_counter
from typing import TYPE_CHECKING, Any, NamedTuple, NotRequired, TypedDict

import numpy as np

from .cache import (
    EmbeddingStore,
    bigrams,
    clean_description,
    diacritic_tokens,
    lexical_signature,
    tokens,
)
from .config import SearchConfig
from .documents import (
    TranscriptSegment,
    VideoTranscript,
    Window,
    validate_windowing,
    video_windows,
)
from .events import EmbeddingProgress, ProgressHandler
from .models import (
    DEFAULT_MODEL,
    DEFAULT_RERANKER,
    RetrievalModel,
    resolve_reranker,
    split_texts,
    text_hash,
)

logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from sentence_transformers.base.modality_types import PairInput


class SearchMoment(TypedDict):
    start: float
    end: float
    match_start: NotRequired[float]
    text: str
    score: float
    similarity: float | None
    url: str
    rerank_score: NotRequired[float]


class SearchResult(Window):
    # Keep the best moment's fields for existing consumers and evaluation metrics.
    match_start: NotRequired[float]
    score: float
    similarity: float | None
    url: str
    rerank_score: NotRequired[float]
    moments: NotRequired[list[SearchMoment]]


def result_moments(result: SearchResult) -> list[SearchMoment]:
    """Read grouped results, including older single-moment adapters."""
    return result.get("moments", [result])


def embedding_text(passage: Mapping[str, Any]) -> str:
    """Include video title context alongside transcript text without mutating stored text."""
    title = str(passage.get("title") or "").strip()
    text = passage["text"]
    if not title:
        return text
    return f"{title}\n{text}" if text else title


def description_embedding_text(title: str, description: str) -> str:
    """Build concise video-level context text for semantic description priors."""
    snippet = clean_description(description)
    if not snippet:
        return ""
    cleaned_title = title.strip()
    return f"{cleaned_title}\n{snippet}" if cleaned_title else snippet


DESCRIPTION_PRIOR_WEIGHT = 0.25
# Reciprocal Rank Fusion constant: a rank-r hit contributes 1 / (RRF_K + r), r from 1.
RRF_K = 60


def description_prior(desc_scores: np.ndarray) -> tuple[np.ndarray, float]:
    """Relative per-video RRF reward from description similarity, plus a neutral value.

    Rewards depend only on rank among described videos (never on cosine > 0, which
    nearly every normalized vector satisfies). Videos without a description get the
    mean reward, so having no description is neither a bonus nor a penalty.
    """
    count = len(desc_scores)
    reward = np.zeros(count, dtype=np.float64)
    if not count:
        return reward, 0.0
    order = np.argsort(-desc_scores, kind="stable")
    reward[order] = DESCRIPTION_PRIOR_WEIGHT / (RRF_K + 1 + np.arange(count))
    return reward, float(reward.mean())


DENSE_MODES = frozenset({"hybrid", "semantic"})
LEXICAL_MODES = frozenset({"keyword", "exact"})
ALL_MODES = DENSE_MODES | LEXICAL_MODES


def _normalize_exact(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def exact_scores(query: str, passages: Sequence[Window]) -> np.ndarray:
    """Case-insensitive verbatim substring score preserving diacritics and punctuation."""
    needle = _normalize_exact(query.strip())
    scores = np.zeros(len(passages), dtype=np.float32)
    if not needle or not passages:
        return scores
    for index, passage in enumerate(passages):
        text_hits = _normalize_exact(passage["text"]).count(needle)
        title_hit = 1 if needle in _normalize_exact(passage.get("title", "")) else 0
        if text_hits or title_hit:
            scores[index] = float(text_hits) + (0.5 if title_hit else 0.0)
    return scores


def lexical_scores(query: str, passages: list[Window]) -> list[float]:
    cache = EmbeddingStore(":memory:")
    try:
        return cache.lexical_scores(query, passages).tolist()
    finally:
        cache.close()


class _MomentQuery(NamedTuple):
    """Query features used to locate the best segment inside each displayed window."""

    needle: str
    exact_terms: frozenset[str]
    folded_terms: frozenset[str]
    exact_bigrams: frozenset[tuple[str, str]]
    folded_bigrams: frozenset[tuple[str, str]]


def _moment_query(query: str) -> _MomentQuery:
    exact_seq = diacritic_tokens(query)
    folded_seq = tokens(query)
    return _MomentQuery(
        _normalize_exact(query.strip()),
        frozenset(exact_seq),
        frozenset(folded_seq),
        frozenset(bigrams(exact_seq)),
        frozenset(bigrams(folded_seq)),
    )


def _refine_moment_start(
    query: _MomentQuery,
    window_start: float,
    window_seconds: float,
    segments: Sequence[TranscriptSegment],
    *,
    mode: str,
    preroll: float = 3.0,
) -> float:
    """Locate the best-matching segment inside a window and apply a short preroll.

    The candidate set is exactly the segment group that built the displayed window
    (``window_start <= start < window_start + window_seconds``). The displayed ``end``
    may stretch past that bound because of a long final segment, so it must not be
    used to admit segments that belong only to later windows.
    """
    window_limit = window_start + window_seconds
    in_window = [
        seg for seg in segments if window_start <= seg.start < window_limit
    ]
    if len(in_window) <= 1:
        return window_start

    # Tokenize each segment once; a span reuses its segment and the next one.
    lexical = mode != "exact"
    seg_exact = [diacritic_tokens(seg.text) for seg in in_window] if lexical else []
    seg_folded = [tokens(seg.text) for seg in in_window] if lexical else []

    best_score = 0.0
    best_start = window_start
    for idx, seg in enumerate(in_window):
        score = 0.0
        if mode == "exact":
            needle = query.needle
            if needle:
                # Include the immediate next segment to catch phrases split across captions.
                span_text = seg.text
                if idx + 1 < len(in_window):
                    span_text = f"{seg.text} {in_window[idx + 1].text}"
                if needle in _normalize_exact(seg.text):
                    score = 2.0
                elif needle in _normalize_exact(span_text):
                    score = 1.0
        else:
            span_exact = seg_exact[idx]
            span_folded = seg_folded[idx]
            if idx + 1 < len(in_window):
                span_exact = span_exact + seg_exact[idx + 1]
                span_folded = span_folded + seg_folded[idx + 1]
            score += 2.0 * len(query.exact_terms & set(seg_exact[idx]))
            score += 1.0 * len(query.folded_terms & set(seg_folded[idx]))
            if query.exact_bigrams:
                score += 3.0 * len(query.exact_bigrams & set(bigrams(span_exact)))
            if query.folded_bigrams:
                score += 1.5 * len(query.folded_bigrams & set(bigrams(span_folded)))
        if score > best_score:
            best_score = score
            best_start = seg.start

    if best_score <= 0.0 or best_start <= window_start:
        return window_start
    return max(window_start, best_start - preroll)


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


def _video_rank_score(item: SearchResult) -> float:
    """Combine the best moment with mild corroboration from extra non-overlapping moments."""
    moments = result_moments(item)
    best = moments[0]
    if "rerank_score" in best:
        total = float(best["rerank_score"])
        for rank, extra in enumerate(moments[1:], start=1):
            extra_rerank = extra.get("rerank_score")
            if extra_rerank is not None and extra_rerank > 0:
                total += (0.08 / rank) * _sigmoid(float(extra_rerank))
        return total
    total = float(best["score"])
    for rank, extra in enumerate(moments[1:], start=1):
        extra_score = float(extra["score"])
        if extra_score > 0:
            total += (0.15 / rank) * extra_score
    return total


class SearchEngine:
    """Keep the model and matrix alive across interactive/evaluation queries."""

    def __init__(
        self,
        cache: EmbeddingStore,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 16,
        device: str | None = None,
        reranker_name: str | None = None,
        *,
        mode: str = "hybrid",
        window_seconds: float = 60.0,
        stride_seconds: float = 30.0,
        on_progress: ProgressHandler | None = None,
    ):
        if batch_size < 1:
            raise ValueError("Batch size must be greater than zero.")
        if mode not in ALL_MODES:
            raise ValueError("Unknown search mode.")
        validate_windowing(window_seconds, stride_seconds)
        resolved_reranker = resolve_reranker(reranker_name)
        if mode != "hybrid" and resolved_reranker:
            raise ValueError("Reranking is only available for hybrid search.")
        self.mode = mode
        self.cache = cache
        self.batch_size = batch_size
        self.device = device
        self.reranker_name = resolved_reranker
        self.model_name = model_name
        self.window_seconds = float(window_seconds)
        self.stride_seconds = float(stride_seconds)
        self.on_progress = on_progress
        self.model = None
        self.reranker = None
        self._signature: tuple[str, bool, str | None] | None = None
        self._videos: tuple[VideoTranscript, ...] | None = None
        self._video_segments: dict[str, tuple[TranscriptSegment, ...]] = {}
        self._lexical_signature = None
        self.passages: list[Window] = []
        self.matrix = np.empty((0, 0), dtype=np.float32)
        self.owners = np.empty(0, dtype=np.intp)
        self._clear_description_index()

    def _clear_description_index(self) -> None:
        self._video_desc_matrix = np.empty((0, 0), dtype=np.float32)
        self._video_desc_owners = np.empty(0, dtype=np.intp)
        self._video_desc_index: dict[str, int] = {}
        # Per passage: row into the per-video description scores, or -1 when undescribed.
        self._passage_desc_index = np.empty(0, dtype=np.intp)

    def prepare(self, videos: Sequence[VideoTranscript]) -> None:
        """Build windows only from the supplied immutable video records."""
        snapshot = tuple(videos)
        if snapshot != self._videos:
            self._videos = snapshot
            self._video_segments = {
                video.video_id: video.segments for video in snapshot
            }
            self._prepare_windows(
                video_windows(
                    snapshot,
                    window=self.window_seconds,
                    stride=self.stride_seconds,
                ),
                from_videos=True,
            )
        else:
            self._prepare_windows(self.passages, from_videos=True)

    def prepare_windows(self, passages: Sequence[Window]) -> None:
        """Use already frozen windows for evaluation without rebuilding their boundaries."""
        self._prepare_windows(passages, from_videos=False)

    def _prepare_windows(
        self, passages: Sequence[Window], *, from_videos: bool
    ) -> None:
        started = perf_counter()
        # Repeated input records must not duplicate FTS rows or affect ranking scores.
        passages = list({lexical_signature((p,)): p for p in passages}.values())
        version = lexical_signature(passages)
        is_dense = self.mode in DENSE_MODES
        signature = (version, is_dense, self.model_name if is_dense else None)
        if not from_videos:
            self._videos = None
            self._video_segments = {}
        if signature == self._signature:
            logger.debug(
                "Prepared windows reused: windows=%d",
                len(self.passages),
                extra={"phase": "prepare_reuse"},
            )
            return
        if not passages:
            logger.info(
                "Corpus has no matching windows", extra={"phase": "prepare_empty"}
            )
            self.passages = []
            self.matrix = np.empty((0, 0), dtype=np.float32)
            self.owners = np.empty(0, dtype=np.intp)
            self._clear_description_index()
            self._signature = signature
            return
        if self.mode in LEXICAL_MODES:
            self.passages = passages
            self._lexical_signature = version if self.mode == "keyword" else None
            self._clear_description_index()
            self._signature = signature
            return
        if self.model is None or getattr(self.model, "name", None) != self.model_name:
            self.model = RetrievalModel(self.model_name, self.device)
        model = self.model
        embed_inputs = [embedding_text(p) for p in passages]
        desc_video_ids: list[str] = []
        desc_inputs: list[str] = []
        seen_desc_videos: set[str] = set()
        for p in passages:
            video_id = p["video_id"]
            if video_id in seen_desc_videos:
                continue
            seen_desc_videos.add(video_id)
            desc_text = description_embedding_text(
                str(p.get("title") or ""), str(p.get("description") or "")
            )
            if desc_text:
                desc_video_ids.append(video_id)
                desc_inputs.append(desc_text)

        all_inputs = embed_inputs + desc_inputs
        all_keys = [text_hash(text) for text in all_inputs]
        keys = all_keys[: len(embed_inputs)]
        desc_keys = all_keys[len(embed_inputs) :]

        splits = self.cache.splits(list(dict.fromkeys(all_keys)), model.split_config)
        missing = {
            key: text for key, text in zip(all_keys, all_inputs) if key not in splits
        }
        logger.info(
            "Token split cache: hits=%d misses=%d",
            len(splits),
            len(missing),
            extra={"phase": "split_cache"},
        )
        pending = list(missing)
        for offset in range(0, len(pending), 256):
            batch = pending[offset : offset + 256]
            chunks = model.split([missing[key] for key in batch])
            self.cache.save_splits(list(zip(batch, chunks)), model.split_config)
            splits.update(zip(batch, chunks))
            logger.debug(
                "Token split batch saved: completed=%d total=%d chunks=%d",
                offset + len(batch),
                len(pending),
                sum(map(len, chunks)),
                extra={"phase": "split_batch"},
            )
        chunk_texts: dict[str, str] = {}
        chunk_keys: list[str] = []
        owners: list[int] = []
        for i, key in enumerate(keys):
            for text in splits[key]:
                chunk_key = text_hash(text)
                chunk_texts[chunk_key] = text
                chunk_keys.append(chunk_key)
                owners.append(i)
        desc_chunk_keys: list[str] = []
        desc_owners: list[int] = []
        for i, key in enumerate(desc_keys):
            for text in splits[key]:
                chunk_key = text_hash(text)
                chunk_texts[chunk_key] = text
                desc_chunk_keys.append(chunk_key)
                desc_owners.append(i)

        vectors = self.cache.vectors(list(chunk_texts), model.name, model.config)
        absent = [key for key in chunk_texts if key not in vectors]
        logger.info(
            "Embedding cache: hits=%d misses=%d chunks=%d windows=%d",
            len(vectors),
            len(absent),
            len(chunk_keys),
            len(passages),
            extra={"phase": "embedding_cache"},
        )
        embedding_started = perf_counter()
        for offset in range(0, len(absent), 256):
            batch = absent[offset : offset + 256]
            encoded = model.encode([chunk_texts[key] for key in batch], self.batch_size)
            self.cache.save_vectors(zip(batch, encoded), model.name, model.config)
            vectors.update(zip(batch, encoded))
            logger.info(
                "Embedding progress: completed=%d total=%d elapsed_seconds=%.3f",
                offset + len(batch),
                len(absent),
                perf_counter() - embedding_started,
                extra={
                    "phase": "embedding_progress",
                    "completed": offset + len(batch),
                    "total": len(absent),
                },
            )
            if self.on_progress is not None:
                self.on_progress(EmbeddingProgress(offset + len(batch), len(absent)))
        self.matrix = np.stack([vectors[key] for key in chunk_keys])
        self.owners = np.asarray(owners, dtype=np.intp)
        if desc_chunk_keys:
            self._video_desc_matrix = np.stack(
                [vectors[key] for key in desc_chunk_keys]
            )
            self._video_desc_owners = np.asarray(desc_owners, dtype=np.intp)
            self._video_desc_index = {
                video_id: i for i, video_id in enumerate(desc_video_ids)
            }
            self._passage_desc_index = np.fromiter(
                (self._video_desc_index.get(p["video_id"], -1) for p in passages),
                dtype=np.intp,
                count=len(passages),
            )
        else:
            self._clear_description_index()
        self.passages = passages
        self._lexical_signature = version
        self._signature = signature
        logger.info(
            "Corpus prepared: windows=%d chunks=%d new_embeddings=%d elapsed_seconds=%.3f",
            len(passages),
            len(chunk_keys),
            len(absent),
            perf_counter() - started,
            extra={"phase": "prepare_ready"},
        )

    def search(
        self,
        query: str,
        videos: Sequence[VideoTranscript],
        top: int = 5,
        rerank_top: int = 40,
        min_similarity: float | None = None,
        *,
        moments_per_video: int = 3,
        min_rerank_score: float | None = None,
    ) -> list[SearchResult]:
        return self._run_query(
            query,
            top,
            rerank_top,
            min_similarity,
            min_rerank_score,
            lambda: self.prepare(videos),
            moments_per_video,
        )

    def search_windows(
        self,
        query: str,
        passages: Sequence[Window],
        top: int = 5,
        rerank_top: int = 40,
        min_similarity: float | None = None,
        *,
        moments_per_video: int = 1,
        min_rerank_score: float | None = None,
    ) -> list[SearchResult]:
        """Evaluate the supplied snapshot; default metrics still use one moment/video."""
        return self._run_query(
            query,
            top,
            rerank_top,
            min_similarity,
            min_rerank_score,
            lambda: self.prepare_windows(passages),
            moments_per_video,
        )

    def _run_query(
        self,
        query: str,
        top: int,
        rerank_top: int,
        min_similarity: float | None,
        min_rerank_score: float | None,
        prepare: Callable[[], None],
        moments_per_video: int,
    ) -> list[SearchResult]:
        started = perf_counter()
        logger.info(
            "Search started: query_length=%d top=%d moments_per_video=%d rerank=%s model=%s",
            len(query),
            top,
            moments_per_video,
            bool(self.reranker_name),
            self.model_name,
            extra={"phase": "query_start"},
        )
        try:
            results = self._search(
                query,
                top,
                rerank_top,
                min_similarity,
                min_rerank_score,
                prepare,
                moments_per_video,
            )
        except BaseException as error:
            # Exception messages from model providers can include user text.
            logger.error(
                "Search failed: error_type=%s elapsed_seconds=%.3f",
                type(error).__name__,
                perf_counter() - started,
                extra={"phase": "query_failed"},
            )
            raise
        logger.info(
            "Search complete: results=%d elapsed_seconds=%.3f",
            len(results),
            perf_counter() - started,
            extra={"phase": "query_ready", "total": len(results)},
        )
        return results

    def _search(
        self,
        query: str,
        top: int,
        rerank_top: int,
        min_similarity: float | None,
        min_rerank_score: float | None,
        prepare: Callable[[], None],
        moments_per_video: int,
    ) -> list[SearchResult]:
        if not query.strip() or top < 1 or rerank_top < 1 or moments_per_video < 1:
            raise ValueError(
                "Query must be nonempty and result limits must be positive."
            )
        if min_similarity is not None and not -1 <= min_similarity <= 1:
            raise ValueError("Minimum similarity must be between -1 and 1.")
        if self.mode in LEXICAL_MODES and min_similarity is not None:
            raise ValueError(
                "Minimum similarity only applies to hybrid and vector/semantic search."
            )
        if min_rerank_score is not None:
            if not math.isfinite(min_rerank_score):
                raise ValueError("Minimum rerank score must be a finite number.")
            if self.mode != "hybrid" or not self.reranker_name:
                raise ValueError(
                    "Minimum rerank score requires hybrid mode with reranking enabled."
                )
        prepare()
        if not self.passages:
            return []
        similarity = np.full(len(self.passages), np.nan, dtype=np.float32)
        query_vector = None
        if self.mode in DENSE_MODES:
            if self.model is None:
                raise RuntimeError("Embedding model was not initialized.")
            semantic_started = perf_counter()
            query_vector = self.model.encode([query], self.batch_size, query=True)[0]
            if self.matrix.shape[1] != len(query_vector):
                raise ValueError(
                    "Cached vector dimensions differ from the current model."
                )
            similarity = np.full(len(self.passages), -np.inf, dtype=np.float32)
            np.maximum.at(similarity, self.owners, self.matrix @ query_vector)
            logger.info(
                "Semantic retrieval complete: windows=%d elapsed_seconds=%.3f",
                len(similarity),
                perf_counter() - semantic_started,
                extra={"phase": "semantic_ready"},
            )
        if self.mode == "semantic":
            scores = similarity
            order = [
                int(i)
                for i in np.argsort(-scores, kind="stable")
                if min_similarity is None or similarity[i] >= min_similarity
            ]
        elif self.mode == "exact":
            match_started = perf_counter()
            scores = exact_scores(query, self.passages)
            order = [
                int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0
            ]
            logger.info(
                "Exact retrieval complete: matches=%d elapsed_seconds=%.3f",
                len(order),
                perf_counter() - match_started,
                extra={"phase": "exact_ready"},
            )
        else:
            lexical = self.cache.lexical_scores(
                query,
                self.passages,
                self._lexical_signature,
                keyword_query=self.mode == "keyword",
            )
            if self.mode == "keyword":
                scores = lexical
                order = [
                    int(i) for i in np.argsort(-scores, kind="stable") if scores[i] > 0
                ]
            else:
                scores = np.zeros(len(similarity), dtype=np.float64)
                dense_order = np.argsort(-similarity, kind="stable")
                scores[dense_order] += 1 / (RRF_K + 1 + np.arange(len(dense_order)))
                lexical_order = np.argsort(-lexical, kind="stable")
                lexical_order = lexical_order[lexical[lexical_order] > 0]
                scores[lexical_order] += 1 / (RRF_K + 1 + np.arange(len(lexical_order)))
                if (
                    query_vector is not None
                    and self._video_desc_matrix.size > 0
                    and self._video_desc_index
                ):
                    desc_scores = np.full(
                        len(self._video_desc_index), -np.inf, dtype=np.float32
                    )
                    np.maximum.at(
                        desc_scores,
                        self._video_desc_owners,
                        self._video_desc_matrix @ query_vector,
                    )
                    desc_rrf, neutral = description_prior(desc_scores)
                    desc_idx = self._passage_desc_index
                    scores += np.where(
                        desc_idx >= 0, desc_rrf[np.maximum(desc_idx, 0)], neutral
                    )
                order = [
                    int(i)
                    for i in np.argsort(-scores, kind="stable")
                    if min_similarity is None or similarity[i] >= min_similarity
                ]
                logger.info(
                    "RRF complete: candidates=%d",
                    len(order),
                    extra={"phase": "rrf_ready"},
                )
        order, rerank_scores = self._rerank(
            query, order, scores, top, rerank_top, moments_per_video
        )
        if min_rerank_score is not None:
            order = [
                i
                for i in order
                if i in rerank_scores and rerank_scores[i] >= min_rerank_score
            ]

        # In hybrid multi-moment mode, gather extra video candidates for video-level corroboration.
        corroborate_videos = self.mode == "hybrid" and moments_per_video > 1
        video_limit = max(top * 3, 15) if corroborate_videos else top

        moment_query = _moment_query(query)
        # Visit all ranked candidates: --top limits videos, not the total number of moments.
        grouped: dict[str, SearchResult] = {}
        for i in order:
            p = self.passages[i]
            video_id = p["video_id"]
            existing = grouped.get(video_id)
            if existing is None and len(grouped) >= video_limit:
                continue
            selected = result_moments(existing) if existing is not None else []
            if len(selected) >= moments_per_video:
                continue
            # Greedy suppression keeps the highest-ranked window in each overlapping region.
            # Windows that only touch at an endpoint represent separate moments.
            if any(
                max(p["start"], moment["start"]) < min(p["end"], moment["end"])
                for moment in selected
            ):
                continue
            segments = self._video_segments.get(video_id)
            jump_start = (
                _refine_moment_start(
                    moment_query,
                    p["start"],
                    self.window_seconds,
                    segments,
                    mode=self.mode,
                )
                if segments
                else p["start"]
            )
            moment: SearchMoment = {
                "start": p["start"],
                "end": p["end"],
                "text": p["text"],
                "score": round(float(scores[i]), 6),
                "similarity": None
                if self.mode in LEXICAL_MODES
                else round(float(similarity[i]), 4),
                "url": f"https://www.youtube.com/watch?v={video_id}&t={int(jump_start)}s",
            }
            if int(jump_start) != int(p["start"]):
                moment["match_start"] = round(jump_start, 2)
            if i in rerank_scores:
                moment["rerank_score"] = round(rerank_scores[i], 6)
            if existing is None:
                item: SearchResult = {
                    **p,
                    "score": moment["score"],
                    "similarity": moment["similarity"],
                    "url": moment["url"],
                    "moments": [moment],
                }
                if "match_start" in moment:
                    item["match_start"] = moment["match_start"]
                if "rerank_score" in moment:
                    item["rerank_score"] = moment["rerank_score"]
                grouped[video_id] = item
            else:
                existing["moments"].append(moment)
            if len(grouped) == video_limit and all(
                len(video["moments"]) >= moments_per_video for video in grouped.values()
            ):
                break
        results = list(grouped.values())
        if corroborate_videos and len(results) > 1:
            results = [
                item
                for _, item in sorted(
                    enumerate(results),
                    key=lambda pair: (
                        # Rerank logits and RRF scores are on different scales:
                        # reranked videos always precede non-reranked ones.
                        "rerank_score" not in result_moments(pair[1])[0],
                        -_video_rank_score(pair[1]),
                        pair[0],
                    ),
                )
            ][:top]
        return results

    def _rerank(
        self,
        query: str,
        order: list[int],
        scores: np.ndarray,
        top: int,
        rerank_top: int,
        moments_per_video: int,
    ) -> tuple[list[int], dict[int, float]]:
        """Rerank diverse video candidates, pooling scores over token-sized chunks."""
        if not self.reranker_name or not order:
            return order, {}
        rerank_started = perf_counter()
        if self.reranker is None:
            from sentence_transformers import CrossEncoder

            logger.info(
                "Loading reranker: model=%s device=%s",
                self.reranker_name,
                self.device or "auto",
                extra={"phase": "reranker_load"},
            )
            self.reranker = CrossEncoder(
                self.reranker_name, device=self.device, max_length=512
            )
        candidates = []
        counts: dict[str, int] = {}
        candidate_windows: dict[str, list[Window]] = {}
        for i in order:
            p = self.passages[i]
            video = p["video_id"]
            if video not in counts:
                candidates.append(i)
                counts[video] = 1
                candidate_windows[video] = [p]
            if len(candidates) >= top:
                break
        for i in order:
            if len(candidates) >= max(top, rerank_top):
                break
            p = self.passages[i]
            video = p["video_id"]
            if (
                counts.get(video, 0) < max(3, moments_per_video)
                and i not in candidates
                and not any(
                    max(p["start"], prev["start"]) < min(p["end"], prev["end"])
                    for prev in candidate_windows.get(video, [])
                )
            ):
                candidates.append(i)
                counts[video] = counts.get(video, 0) + 1
                candidate_windows.setdefault(video, []).append(p)
        tokenizer = self.reranker.tokenizer
        reserved = len(tokenizer.encode(query, add_special_tokens=False))
        reserved += tokenizer.num_special_tokens_to_add(
            pair=True
        ) - tokenizer.num_special_tokens_to_add(pair=False)
        chunks = split_texts(
            tokenizer,
            [embedding_text(self.passages[i]) for i in candidates],
            512,
            reserved_tokens=reserved,
        )
        pairs: list[PairInput] = [[query, text] for group in chunks for text in group]
        owners = np.repeat(np.arange(len(chunks)), [len(group) for group in chunks])
        predicted = np.asarray(
            self.reranker.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        ).reshape(-1)
        if len(predicted) != len(pairs) or not np.isfinite(predicted).all():
            raise RuntimeError("Reranker did not return all requested finite scores.")
        pooled = np.full(len(candidates), -np.inf)
        np.maximum.at(pooled, owners, predicted)
        rerank_scores = dict(zip(candidates, pooled.tolist()))
        cand_set = set(candidates)
        order = sorted(
            candidates, key=lambda i: (-rerank_scores[i], -scores[i], i)
        ) + [i for i in order if i not in cand_set]
        logger.info(
            "Reranking complete: candidates=%d pairs=%d elapsed_seconds=%.3f",
            len(candidates),
            len(pairs),
            perf_counter() - rerank_started,
            extra={"phase": "rerank_ready"},
        )
        return order, rerank_scores


def search(
    videos: Sequence[VideoTranscript],
    cache: EmbeddingStore,
    query: str,
    top: int = 5,
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 16,
    *,
    device: str | None = None,
    mode: str = "hybrid",
    rerank: bool | None = None,
    reranker_name: str | None = None,
    rerank_top: int = 40,
    min_similarity: float | None = None,
    min_rerank_score: float | None = None,
    moments_per_video: int = 3,
    window_seconds: float = 60.0,
    stride_seconds: float = 30.0,
) -> list[SearchResult]:
    """One-shot ranking of selected videos; no transcript database is accessed."""
    config = SearchConfig(
        mode=mode, rerank=rerank, reranker=reranker_name or DEFAULT_RERANKER
    )
    config.validate_reranking()
    engine = SearchEngine(
        cache,
        model_name=model_name,
        batch_size=batch_size,
        device=device,
        reranker_name=config.resolved_reranker,
        mode=mode,
        window_seconds=window_seconds,
        stride_seconds=stride_seconds,
    )
    return engine.search(
        query,
        videos,
        top=top,
        rerank_top=rerank_top,
        min_similarity=min_similarity,
        min_rerank_score=min_rerank_score,
        moments_per_video=moments_per_video,
    )
