"""Knowledge Retrieval Agent — Local ChromaDB queries (NO Gemini calls).

Queries the vector store for similar past requirements and BRDs
to provide context for the BRD Writer Agent.
"""

from app.services.retrieval_service import retrieve_similar
from app.models.schemas import RetrievalResult


def retrieve_context(
    requirement_text: str,
    project_name: str = "",
    top_k: int = 5,
) -> RetrievalResult:
    """Retrieve relevant context from the knowledge base.

    Queries ChromaDB for similar requirements and historical BRDs.
    Uses local Sentence Transformer embeddings — no API calls.

    Args:
        requirement_text: The requirement text to find context for.
        project_name: Optional project name to include in the query.
        top_k: Max number of results.

    Returns:
        RetrievalResult with ranked similar chunks.
    """
    # Build a richer query combining project name and requirements
    query = requirement_text
    if project_name:
        query = f"{project_name}: {query}"

    # Truncate to reasonable length for embedding
    if len(query) > 1000:
        query = query[:1000]

    result = retrieve_similar(
        query_text=query,
        top_k=top_k,
        search_brds=True,
        search_requirements=True,
    )

    return result
