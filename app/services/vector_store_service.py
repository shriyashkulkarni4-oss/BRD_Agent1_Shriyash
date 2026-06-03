"""Vector store service — stores and manages chunks in ChromaDB."""

from app.database.chroma_client import get_requirements_collection, get_brd_collection
from app.services.embedding_service import embed_texts


def store_requirement_chunks(
    requirement_id: str,
    chunks: list[dict],
    source_text: str,
) -> int:
    """Store requirement chunks in ChromaDB.

    Args:
        requirement_id: Unique ID for the requirement.
        chunks: List of chunk dicts from chunking_service.
        source_text: Original requirement text.

    Returns:
        Number of chunks stored.
    """
    if not chunks:
        return 0

    collection = get_requirements_collection()
    texts = [c["content"] for c in chunks]
    embeddings = embed_texts(texts)

    ids = [f"{requirement_id}_chunk_{c['index']}" for c in chunks]
    metadatas = [
        {
            "requirement_id": requirement_id,
            "chunk_index": c["index"],
            "char_start": c["char_start"],
            "char_end": c["char_end"],
            "source_type": "requirement",
        }
        for c in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


def store_brd_chunks(
    brd_id: str,
    chunks: list[dict],
) -> int:
    """Store BRD chunks in ChromaDB for future context retrieval.

    Args:
        brd_id: Unique ID for the BRD.
        chunks: List of chunk dicts from chunking_service.

    Returns:
        Number of chunks stored.
    """
    if not chunks:
        return 0

    collection = get_brd_collection()
    texts = [c["content"] for c in chunks]
    embeddings = embed_texts(texts)

    ids = [f"{brd_id}_chunk_{c['index']}" for c in chunks]
    metadatas = [
        {
            "brd_id": brd_id,
            "chunk_index": c["index"],
            "source_type": "brd",
        }
        for c in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


def delete_requirement_chunks(requirement_id: str) -> None:
    """Delete all chunks for a given requirement."""
    collection = get_requirements_collection()
    # Get all IDs that match this requirement
    results = collection.get(
        where={"requirement_id": requirement_id},
    )
    if results and results["ids"]:
        collection.delete(ids=results["ids"])


def delete_brd_chunks(brd_id: str) -> None:
    """Delete all chunks for a given BRD."""
    collection = get_brd_collection()
    results = collection.get(
        where={"brd_id": brd_id},
    )
    if results and results["ids"]:
        collection.delete(ids=results["ids"])
