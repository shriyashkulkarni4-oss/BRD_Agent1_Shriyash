"""Requirements API routes."""

import uuid
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.models.schemas import RequirementInput
from app.services.brd_service import (
    save_requirement,
    get_all_requirements,
    get_requirement,
    delete_requirement,
    update_requirement_analysis,
)
from app.agents.requirement_agent import analyze_requirement
from app.agents.gap_agent import analyze_gaps

router = APIRouter(prefix="/api/requirements", tags=["requirements"])


@router.post("")
async def create_requirement(req: RequirementInput):
    """Save a new requirement and store in knowledge base."""
    req_id = str(uuid.uuid4())
    record = save_requirement(req_id, req.text, req.project_name or "")
    return {"status": "success", "requirement": record}


@router.get("")
async def list_requirements():
    """List all saved requirements."""
    records = get_all_requirements()
    return {"requirements": records, "total": len(records)}


@router.get("/{req_id}")
async def get_requirement_by_id(req_id: str):
    """Get a specific requirement."""
    record = get_requirement(req_id)
    if not record:
        raise HTTPException(status_code=404, detail="Requirement not found")
    return {"requirement": record}


@router.post("/{req_id}/analyze")
async def analyze_requirement_by_id(req_id: str):
    """Run requirement analysis (Agent 1 + Agent 2) on a saved requirement."""
    record = get_requirement(req_id)
    if not record:
        raise HTTPException(status_code=404, detail="Requirement not found")

    try:
        # Agent 1: Requirement Analysis (Gemini Call #1)
        analysis = analyze_requirement(record["text"], record.get("project_name"))

        # Agent 2: Gap Analysis (Local)
        gaps = analyze_gaps(analysis)

        # Update record
        update_requirement_analysis(req_id, analysis.model_dump())

        return {
            "status": "success",
            "analysis": analysis.model_dump(),
            "gaps": gaps.model_dump(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.post("/analyze")
async def analyze_requirement_direct(req: RequirementInput):
    """Analyze requirement text directly without saving."""
    try:
        analysis = analyze_requirement(req.text, req.project_name)
        gaps = analyze_gaps(analysis)
        return {
            "status": "success",
            "analysis": analysis.model_dump(),
            "gaps": gaps.model_dump(),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@router.delete("/{req_id}")
async def delete_requirement_by_id(req_id: str):
    """Delete a requirement."""
    deleted = delete_requirement(req_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Requirement not found")
    return {"status": "success", "message": "Requirement deleted"}
