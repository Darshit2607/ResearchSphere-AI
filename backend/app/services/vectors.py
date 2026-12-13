from functools import lru_cache
from threading import RLock

import numpy as np

from app.core.config import settings
from app.core.errors import Problem
from app.rag.ingestion import Chunk

_model_lock = RLock()


@lru_cache
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings().embedding_model, device="cpu")


def embed(texts: list[str]):
    # Use exactly the same model and normalization for documents and questions.
    with _model_lock:
        return (
            _model()
            .encode(texts, normalize_embeddings=True, show_progress_bar=False)
            .tolist()
        )


@lru_cache
def collection():
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    client = chromadb.PersistentClient(
        path=str(settings().chroma_db_path),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    store = client.get_or_create_collection(
        "research_chunks",
        embedding_function=None,
        metadata={"embedding_model": settings().embedding_model},
        configuration={"hnsw": {"space": "cosine"}},
    )
    if store.metadata.get("embedding_model") != settings().embedding_model:
        raise ValueError("The existing index uses a different embedding model.")
    return store


def upsert(chunks: list[Chunk]):
    for start in range(0, len(chunks), 64):
        batch = chunks[start : start + 64]
        texts = [c.text for c in batch]
        collection().upsert(
            ids=[c.id for c in batch],
            documents=texts,
            metadatas=[c.metadata for c in batch],
            embeddings=embed(texts),
        )


def remove(document_id: str):
    collection().delete(where={"document_id": document_id})


def retrieve(query: str, document_ids: list[str], *, prior_ids: frozenset[str] = frozenset()) -> list[Chunk]:
    if not document_ids:
        return []
    config = settings()
    diversify = config.retrieval_mmr_lambda < 1
    try:
        store = collection()
        if store.configuration_json["hnsw"]["space"] != "cosine":
            raise Problem(
                503,
                "Retrieval requires the workspace cosine index. Check CHROMA_DB_PATH.",
            )
        fields = ["documents", "metadatas", "distances"]
        if diversify:
            fields.append("embeddings")
        hits = store.query(
            query_embeddings=embed([query]),
            n_results=config.retrieval_top_k * 4,
            where={"document_id": {"$in": document_ids}},
            include=fields,
        )
    except Problem:
        raise
    except Exception:
        raise Problem(
            503,
            "Could not search the vector index. Check local storage and the embedding model.",
        ) from None

    distances = hits["distances"][0]
    texts = hits["documents"][0]
    metadata = hits["metadatas"][0]
    remaining = []
    seen = set()
    for index, distance in enumerate(distances):
        key = " ".join(texts[index].casefold().split())
        if distance <= config.retrieval_max_distance and key and key not in seen:
            seen.add(key)
            remaining.append(index)

    # Similar passages in separate studies may report different facts.
    chosen_by_document: dict[str, list[int]] = {}
    if diversify and remaining:
        matrix = np.asarray(hits["embeddings"][0], dtype=float)
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        weight = config.retrieval_mmr_lambda

        def mmr_score(i: int) -> float:
            chosen = chosen_by_document.get(metadata[i]["document_id"])
            redundancy = float(np.max(matrix[chosen] @ matrix[i])) if chosen else 0.0
            # Keep the closest match for each search. For the remaining slots
            # an exact chunk already collected this turn is maximally redundant.
            if hits["ids"][0][i] in prior_ids:
                redundancy = 1.0
            return weight * (1 - distances[i]) - (1 - weight) * redundancy

    chunks = []
    budget = config.retrieval_context_chars
    while remaining and len(chunks) < config.retrieval_top_k and budget:
        index = remaining[0]
        if chosen_by_document:
            index = max(remaining, key=mmr_score)
        remaining.remove(index)
        if diversify:
            chosen_by_document.setdefault(metadata[index]["document_id"], []).append(index)
        excerpt = texts[index][:budget]
        chunks.append(
            Chunk(hits["ids"][0][index], excerpt, metadata[index])
        )
        budget -= len(excerpt)
    return chunks


def read_document(document_id: str, expected_count: int) -> list[Chunk]:
    """Read every original chunk, in page order, independent of chat top-k."""
    try:
        store = collection()
        chunks = []
        for offset in range(0, expected_count, 256):
            rows = store.get(
                where={"document_id": document_id},
                offset=offset,
                limit=256,
                include=["metadatas", "documents"],
            )
            chunks.extend(
                Chunk(i, t, m)
                for i, t, m in zip(rows["ids"], rows["documents"], rows["metadatas"])
            )
        if len({c.id for c in chunks}) != expected_count or not chunks:
            raise ValueError("Incomplete index")
        return sorted(chunks, key=lambda c: c.metadata["chunk_index"])
    except Exception:
        raise Problem(
            503,
            "The complete document index is unavailable. Check document status and local storage.",
        ) from None
