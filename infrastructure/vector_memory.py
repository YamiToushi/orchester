"""
ChromaDB-based vector memory for semantic retrieval of agent knowledge.

Replaces keyword/SQL matching in build_memory_context() with embedding similarity search.
Collections:
  - "orchester_knowledge"  — per-agent and global technical facts + project lessons
  - "ceo_profile"          — personal facts about the CEO (communication, preferences, patterns)

Embeddings are compressed from 384D → 128D using TurboQuant (PolarQuant + QJL).
Set TURBO_QUANT=0 to disable compression and use DefaultEmbeddingFunction directly.

On first use ChromaDB downloads a small ONNX embedding model (~23 MB, all-MiniLM-L6-v2).
The persistent store lives at CHROMA_PATH (default: ./data/chroma).
"""
from __future__ import annotations

import logging
import os
import uuid

logger = logging.getLogger(__name__)

CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma")
TURBO_QUANT_ENABLED = os.getenv("TURBO_QUANT", "1") != "0"

# Collection names include a version suffix so that changing the compression
# scheme doesn't silently mix old 384D vectors with new 128D vectors.
_KNOWLEDGE_COLLECTION = "orchester_knowledge_tq" if TURBO_QUANT_ENABLED else "orchester_knowledge"
_PROFILE_COLLECTION = "ceo_profile_tq" if TURBO_QUANT_ENABLED else "ceo_profile"

# Module-level singletons — created once, reused across calls
_client = None
_collections: dict = {}
_embedding_fn = None


def _get_client():
    global _client
    if _client is None:
        import chromadb
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def _get_embedding_fn():
    """
    Return the embedding callable (TurboQuant or Default).
    Singleton — initialised once per process.
    """
    global _embedding_fn
    if _embedding_fn is None:
        if TURBO_QUANT_ENABLED:
            from infrastructure.turbo_embedding_function import TurboQuantEmbeddingFunction
            _embedding_fn = TurboQuantEmbeddingFunction()
        else:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
            _embedding_fn = DefaultEmbeddingFunction()
    return _embedding_fn


def _embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts, returning a list of float vectors."""
    return _get_embedding_fn()(texts)


def _get_collection(name: str):
    """
    Get or create a ChromaDB collection WITHOUT passing an embedding_function.
    We always pass pre-computed embeddings directly to avoid ChromaDB's broken
    deserialization of custom embedding functions from persistent storage.
    """
    if name not in _collections:
        _collections[name] = _get_client().get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
    return _collections[name]


# ── Write ─────────────────────────────────────────────────────────────────────

def store_knowledge(
    fact: str,
    topic: str,
    category: str,
    agent: str | None = None,
    confidence: float = 0.8,
    source_project_id: str | None = None,
) -> None:
    """
    Upsert a knowledge fact into the vector store.
    The document ID is deterministic on (agent, topic) so updates replace instead of duplicate.
    """
    try:
        col = _get_collection(_KNOWLEDGE_COLLECTION)
        doc_id = f"{agent or 'global'}::{topic}"
        metadata = {
            "topic": topic,
            "category": category,
            "agent": agent or "",
            "confidence": confidence,
            "source_project_id": source_project_id or "",
        }
        embedding = _embed([fact])[0]
        col.upsert(ids=[doc_id], documents=[fact], embeddings=[embedding], metadatas=[metadata])
    except Exception as e:
        logger.warning("vector_memory.store_knowledge failed: %s", e)


def store_profile(key: str, value: str) -> None:
    """Upsert a CEO profile fact. Document ID is deterministic on key."""
    try:
        col = _get_collection(_PROFILE_COLLECTION)
        text = f"{key}: {value}"
        embedding = _embed([text])[0]
        col.upsert(
            ids=[f"profile::{key}"],
            documents=[text],
            embeddings=[embedding],
            metadatas=[{"key": key, "value": value}],
        )
    except Exception as e:
        logger.warning("vector_memory.store_profile failed: %s", e)


# ── Read ──────────────────────────────────────────────────────────────────────

def query_knowledge(
    query: str,
    agent: str | None = None,
    n_results: int = 20,
) -> list[dict]:
    """
    Return the most semantically relevant knowledge facts for a given query.
    If agent is specified, results are filtered to that agent OR global (agent="").
    Returns list of {"fact", "topic", "category", "agent", "confidence"}.
    """
    try:
        col = _get_collection(_KNOWLEDGE_COLLECTION)
        count = col.count()
        if count == 0:
            return []

        n = min(n_results, count)
        query_embedding = _embed([query])[0]
        kwargs: dict = {"query_embeddings": [query_embedding], "n_results": n}

        # Filter by agent: include agent-specific AND global facts
        if agent:
            kwargs["where"] = {"$or": [{"agent": agent}, {"agent": ""}]}

        results = col.query(**kwargs)
        facts = []
        for i, doc in enumerate(results["documents"][0]):
            meta = results["metadatas"][0][i]
            facts.append({
                "fact": doc,
                "topic": meta.get("topic", ""),
                "category": meta.get("category", ""),
                "agent": meta.get("agent", ""),
                "confidence": float(meta.get("confidence", 0.8)),
            })
        return facts
    except Exception as e:
        logger.warning("vector_memory.query_knowledge failed: %s", e)
        return []


def query_profile(query: str, n_results: int = 15) -> list[dict]:
    """
    Return the most semantically relevant CEO profile facts for a given query.
    Returns list of {"key", "value"}.
    """
    try:
        col = _get_collection(_PROFILE_COLLECTION)
        count = col.count()
        if count == 0:
            return []

        n = min(n_results, count)
        query_embedding = _embed([query])[0]
        results = col.query(query_embeddings=[query_embedding], n_results=n)
        profile = []
        for meta in results["metadatas"][0]:
            profile.append({"key": meta.get("key", ""), "value": meta.get("value", "")})
        return profile
    except Exception as e:
        logger.warning("vector_memory.query_profile failed: %s", e)
        return []
