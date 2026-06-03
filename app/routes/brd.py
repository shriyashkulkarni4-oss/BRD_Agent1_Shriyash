"""BRD generation API routes."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.models.schemas import BRDGenerateRequest
from app.services.brd_service import (
    generate_brd_full,
    get_all_brds,
    get_brd,
    get_stats,
    export_brd_pdf,
    export_brd_docx,
)

router = APIRouter(prefix="/api", tags=["brd"])


@router.post("/brd/generate")
async def generate_brd(req: BRDGenerateRequest):
    """Generate a complete BRD using the full agent pipeline."""
    try:
        result = generate_brd_full(req.requirement_text, req.project_name or "")
        return result.model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"BRD generation failed: {str(e)}")


@router.get("/brds")
async def list_brds():
    """List all generated BRDs."""
    brds = get_all_brds()
    return {"brds": brds, "total": len(brds)}


@router.get("/brds/{brd_id}")
async def get_brd_by_id(brd_id: str):
    """Get a specific BRD."""
    brd = get_brd(brd_id)
    if not brd:
        raise HTTPException(status_code=404, detail="BRD not found")
    return {"brd": brd}


@router.get("/brds/{brd_id}/export/pdf")
async def export_pdf(brd_id: str):
    """Export a BRD as PDF."""
    brd = get_brd(brd_id)
    if not brd:
        raise HTTPException(status_code=404, detail="BRD not found")

    buffer = export_brd_pdf(brd)
    filename = f"BRD_{brd.get('project_name', 'document').replace(' ', '_')}.pdf"

    return StreamingResponse(
        buffer,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@router.get("/brds/{brd_id}/export/docx")
async def export_docx(brd_id: str):
    """Export a BRD as DOCX."""
    brd = get_brd(brd_id)
    if not brd:
        raise HTTPException(status_code=404, detail="BRD not found")

    buffer = export_brd_docx(brd)
    filename = f"BRD_{brd.get('project_name', 'document').replace(' ', '_')}.docx"

    return StreamingResponse(
        buffer,
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )


@router.get("/stats")
async def dashboard_stats():
    """Get dashboard statistics."""
    stats = get_stats()
    return stats.model_dump()
