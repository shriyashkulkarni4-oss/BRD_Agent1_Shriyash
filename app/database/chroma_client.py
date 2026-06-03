"""ChromaDB client — singleton persistent client and collection management."""

import chromadb
from app.config import settings

_client: chromadb.ClientAPI | None = None

REQUIREMENTS_COLLECTION = "requirements"
BRD_COLLECTION = "brds"


def get_chroma_client() -> chromadb.ClientAPI:
    """Get or create the singleton ChromaDB persistent client."""
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
    return _client


def get_requirements_collection() -> chromadb.Collection:
    """Get or create the requirements collection."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=REQUIREMENTS_COLLECTION,
        metadata={"description": "Stored requirement chunks for RAG retrieval"},
    )


def get_brd_collection() -> chromadb.Collection:
    """Get or create the BRD collection."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name=BRD_COLLECTION,
        metadata={"description": "Stored BRD chunks for context retrieval"},
    )


def get_collection_count(collection_name: str) -> int:
    """Get the number of documents in a collection."""
    client = get_chroma_client()
    try:
        collection = client.get_collection(name=collection_name)
        return collection.count()
    except Exception:
        return 0


def get_total_knowledge_entries() -> int:
    """Total entries across all collections."""
    return (
        get_collection_count(REQUIREMENTS_COLLECTION)
        + get_collection_count(BRD_COLLECTION)
    )
