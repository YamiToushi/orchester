"""
TurboQuantEmbeddingFunction — ChromaDB EmbeddingFunction backed by TurboQuant compression.

Drop-in replacement for DefaultEmbeddingFunction:
  · Generates 384D embeddings via all-MiniLM-L6-v2 (ONNX, no extra model download)
  · Compresses to 128D using TurboQuant (PolarQuant + QJL)
  · Returns unit-normalised float32 vectors compatible with ChromaDB cosine collections

Memory layout comparison (per 1 000 stored facts)
  DefaultEmbeddingFunction : 384D × 4 bytes × 1 000 = ~1.5 MB
  TurboQuantEmbeddingFunction: 128D × 4 bytes × 1 000 = ~0.5 MB  (3× reduction)

HNSW search speedup: ~3× (fewer dimensions to compare per candidate)

⚠  Changing output_dim or the TurboQuant seed invalidates existing collections.
   Delete ./data/chroma and let the system repopulate from MySQL on next run.
"""
from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)

# Lazy imports — keep startup fast and avoid hard failures if chromadb/onnx not yet installed
_base_ef = None
_compressor = None


def _get_base_ef():
    global _base_ef
    if _base_ef is None:
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        _base_ef = DefaultEmbeddingFunction()
    return _base_ef


def _get_compressor():
    global _compressor
    if _compressor is None:
        from infrastructure.turbo_quant import TurboQuant
        _compressor = TurboQuant(input_dim=384, output_dim=128, n_bits=8)
    return _compressor


class TurboQuantEmbeddingFunction:
    """
    ChromaDB-compatible EmbeddingFunction that applies TurboQuant compression.

    ChromaDB calls __call__(documents) → list[list[float]].
    Both store (upsert) and query paths go through this function,
    so compression is symmetric and similarity search is correct.

    `name` is required by ChromaDB for collection metadata validation.
    """

    name = "turbo_quant_v1"

    def __call__(self, input: List[str]) -> List[List[float]]:
        try:
            # Step 1: generate full-quality 384D embeddings
            raw: List[List[float]] = _get_base_ef()(input)

            # Step 2: TurboQuant compress 384D → 128D
            raw_np = np.array(raw, dtype=np.float32)
            compressed_np = _get_compressor().compress(raw_np)

            return compressed_np.tolist()

        except Exception as e:
            logger.warning(
                "TurboQuantEmbeddingFunction fell back to DefaultEmbeddingFunction: %s", e
            )
            # Graceful fallback — return full embeddings uncompressed
            return _get_base_ef()(input)
