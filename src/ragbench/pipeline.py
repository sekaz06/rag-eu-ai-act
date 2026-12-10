"""Assemble retrievers by name and run the full RAG pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from .chunking import Chunk, load_chunks
from .config import Settings, get_settings
from .generate import Answer, generate_answer
from .retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankedRetriever,
    Retriever,
    load_cross_encoder,
)

CONFIGS = ("bm25", "dense", "hybrid", "hybrid_rerank", "dense_rerank")


def build_retriever(name: str, chunks: Sequence[Chunk], s: Settings, cache: dict | None = None) -> Retriever:
    """Build a retrieval configuration by name.

    ``cache`` lets several configurations share the expensive components (BM25 index, embedding
    model, cross-encoder) instead of loading them once per configuration.
    """
    cache = {} if cache is None else cache

    def shared(key: tuple, factory):
        if key not in cache:
            cache[key] = factory()
        return cache[key]

    def bm25() -> Retriever:
        return shared(("bm25", id(chunks), s.language), lambda: BM25Retriever(chunks, s.language))

    def dense() -> Retriever:
        key = ("dense", id(chunks), s.embedding_model)
        return shared(key, lambda: DenseRetriever(chunks, s.embedding_model, s.cache_dir))

    if name == "bm25":
        return bm25()
    if name == "dense":
        return dense()
    if name == "hybrid":
        return HybridRetriever(
            [bm25(), dense()],
            n_candidates=s.n_candidates,
            rrf_k=s.rrf_k,
            weights=[1.0 - s.dense_weight, s.dense_weight],
        )
    if name in ("hybrid_rerank", "dense_rerank"):
        # The cross-encoder reorders the top n_candidates of a first-stage retriever:
        # the hybrid fusion, or the dense retriever alone.
        first_stage = build_retriever(name.removesuffix("_rerank"), chunks, s, cache)
        model = shared(("cross_encoder", s.reranker_model), lambda: load_cross_encoder(s.reranker_model))
        return RerankedRetriever(first_stage, chunks, model, n_candidates=s.n_candidates)
    raise ValueError(f"Unknown config {name!r}, expected one of {CONFIGS}")


class RAGPipeline:
    def __init__(self, config: str = "hybrid_rerank", settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.chunks = load_chunks(self.settings.chunks_path)
        self.retriever = build_retriever(config, self.chunks, self.settings)

    def retrieve(self, question: str, k: int = 5) -> list[Chunk]:
        return [self.chunks[i] for i, _ in self.retriever.search(question, k)]

    def ask(self, question: str, k: int = 5) -> Answer:
        return generate_answer(question, self.retrieve(question, k), self.settings)


@lru_cache(maxsize=4)
def get_pipeline(config: str) -> RAGPipeline:
    return RAGPipeline(config)
