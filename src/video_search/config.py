"""Ranking option rules shared by the search engine and application settings."""

from .models import DEFAULT_RERANKER, resolve_reranker


def use_rerank(mode: str, rerank: bool | None) -> bool:
    """Resolve Cross-Encoder reranking default: enabled only for hybrid mode."""
    return mode == "hybrid" if rerank is None else rerank


def selected_reranker(mode: str, rerank: bool | None, reranker: str) -> str | None:
    """Full name of the Cross-Encoder to load, or None when reranking is off."""
    return resolve_reranker(reranker) if use_rerank(mode, rerank) else None


def validate_reranking(mode: str, rerank: bool | None, reranker: str) -> None:
    """Reject reranker options that the selected mode or rerank switch would ignore."""
    # Compare normalized models so aliases and full names behave identically; the
    # default model is indistinguishable from "unspecified" and stays accepted.
    custom_reranker = resolve_reranker(reranker) != DEFAULT_RERANKER
    if mode != "hybrid" and (rerank is True or custom_reranker):
        raise ValueError("Reranking is only available for hybrid search.")
    if custom_reranker and rerank is False:
        raise ValueError("A reranker model requires reranking to be enabled.")
