"""Retrieval service — queries ChromaDB for relevant context using local embeddings."""

from app.database.chroma_client import get_requirements_collection, get_brd_collection
from app.services.embedding_service import embed_text
from app.models.schemas import RetrievalChunk, RetrievalResult
from app.config import settings


def retrieve_similar(
    query_text: str,
    top_k: int | None = None,
    search_brds: bool = True,
    search_requirements: bool = True,
) -> RetrievalResult:
    """Retrieve similar chunks from ChromaDB.

    Searches both requirements and BRD collections,
    merges and ranks results by similarity.

    Args:
        query_text: Text to search for.
        top_k: Max results to return.
        search_brds: Whether to search the BRD collection.
        search_requirements: Whether to search the requirements collection.

    Returns:
        RetrievalResult with ranked chunks.
    """
    top_k = top_k or settings.RETRIEVAL_TOP_K
    query_embedding = embed_text(query_text)

    all_chunks: list[RetrievalChunk] = []

    if search_requirements:
        req_collection = get_requirements_collection()
        if req_collection.count() > 0:
            n = min(top_k, req_collection.count())
            results = req_collection.query(
                query_embeddings=[query_embedding],
                n_results=n,
                include=["documents", "metadatas", "distances"],
            )
            all_chunks.extend(_parse_chroma_results(results))

    if search_brds:
        brd_collection = get_brd_collection()
        if brd_collection.count() > 0:
            n = min(top_k, brd_collection.count())
            results = brd_collection.query(
                query_embeddings=[query_embedding],
                n_results=n,
                include=["documents", "metadatas", "distances"],
            )
            all_chunks.extend(_parse_chroma_results(results))

    # Sort by similarity (lower distance = more similar) and take top_k
    all_chunks.sort(key=lambda c: c.similarity_score, reverse=True)
    top_chunks = all_chunks[:top_k]

    return RetrievalResult(
        chunks=top_chunks,
        total_found=len(all_chunks),
        query_used=query_text[:200],  # Truncate for display
    )


def _parse_chroma_results(results: dict) -> list[RetrievalChunk]:
    """Parse ChromaDB query results into RetrievalChunk objects."""
    chunks = []

    if not results or not results.get("documents"):
        return chunks

    documents = results["documents"][0] if results["documents"] else []
    metadatas = results["metadatas"][0] if results.get("metadatas") else []
    distances = results["distances"][0] if results.get("distances") else []
    ids = results["ids"][0] if results.get("ids") else []

    for i, doc in enumerate(documents):
        # ChromaDB returns L2 distance; convert to similarity score (0-1)
        distance = distances[i] if i < len(distances) else 1.0
        similarity = max(0, 1 - (distance / 2))  # Normalize

        metadata = metadatas[i] if i < len(metadatas) else {}
        source_id = ids[i] if i < len(ids) else ""

        chunks.append(
            RetrievalChunk(
                content=doc,
                source_id=source_id,
                similarity_score=round(similarity, 4),
                metadata=metadata,
            )
        )

    return chunks
