"""Knowledge Base API routes."""

from fastapi import APIRouter, HTTPException

from app.models.schemas import KnowledgeSearchRequest
from app.services.retrieval_service import retrieve_similar
from app.database.chroma_client import (
    get_requirements_collection,
    get_brd_collection,
    get_total_knowledge_entries,
)

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


@router.get("")
async def list_knowledge():
    """List all knowledge base entries."""
    req_collection = get_requirements_collection()
    brd_collection = get_brd_collection()

    entries = []

    # Get requirement entries
    if req_collection.count() > 0:
        req_results = req_collection.get(include=["documents", "metadatas"])
        for i, doc in enumerate(req_results.get("documents", [])):
            entries.append({
                "id": req_results["ids"][i] if req_results.get("ids") else f"req_{i}",
                "content": doc[:200] + "..." if len(doc) > 200 else doc,
                "full_content": doc,
                "type": "requirement",
                "metadata": req_results["metadatas"][i] if req_results.get("metadatas") else {},
            })

    # Get BRD entries
    if brd_collection.count() > 0:
        brd_results = brd_collection.get(include=["documents", "metadatas"])
        for i, doc in enumerate(brd_results.get("documents", [])):
            entries.append({
                "id": brd_results["ids"][i] if brd_results.get("ids") else f"brd_{i}",
                "content": doc[:200] + "..." if len(doc) > 200 else doc,
                "full_content": doc,
                "type": "brd",
                "metadata": brd_results["metadatas"][i] if brd_results.get("metadatas") else {},
            })

    return {"entries": entries, "total": len(entries)}


@router.post("/search")
async def search_knowledge(req: KnowledgeSearchRequest):
    """Search the knowledge base using semantic similarity."""
    try:
        results = retrieve_similar(req.query, top_k=req.top_k)
        return {
            "results": [chunk.model_dump() for chunk in results.chunks],
            "total_found": results.total_found,
            "query": results.query_used,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@router.get("/stats")
async def knowledge_stats():
    """Get knowledge base statistics."""
    req_collection = get_requirements_collection()
    brd_collection = get_brd_collection()

    return {
        "total_entries": get_total_knowledge_entries(),
        "requirement_chunks": req_collection.count(),
        "brd_chunks": brd_collection.count(),
    }


@router.delete("/{entry_id}")
async def delete_knowledge_entry(entry_id: str):
    """Delete a knowledge base entry."""
    req_collection = get_requirements_collection()
    brd_collection = get_brd_collection()

    try:
        req_collection.delete(ids=[entry_id])
        return {"status": "success", "message": "Entry deleted from requirements collection"}
    except Exception:
        pass

    try:
        brd_collection.delete(ids=[entry_id])
        return {"status": "success", "message": "Entry deleted from BRD collection"}
    except Exception:
        raise HTTPException(status_code=404, detail="Entry not found in any collection")
