"""Local embedding generation using Sentence Transformers."""

from __future__ import annotations

import logging
from typing import Sequence

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, SentenceTransformer] = {}


def get_embedding_model(model_name: str) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model lazily per process."""
    if model_name not in _MODEL_CACHE:
        logger.info("Loading embedding model: %s", model_name)
        _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
    return _MODEL_CACHE[model_name]


def embed_texts(texts: Sequence[str], model_name: str) -> list[list[float]]:
    """Generate L2-normalized dense embeddings for a batch of document texts."""
    if not texts:
        return []
    model = get_embedding_model(model_name)
    vectors = model.encode(
        list(texts),
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vectors.tolist()


def embed_query(query: str, model_name: str) -> list[float]:
    """Generate an L2-normalized embedding vector for a single search query."""
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Cannot embed an empty query.")
    return embed_texts([cleaned], model_name=model_name)[0]
