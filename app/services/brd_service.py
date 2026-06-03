"""BRD Service — orchestrates BRD generation, persistence, and export."""

import json
import os
from datetime import datetime
from pathlib import Path
from io import BytesIO

from app.config import settings
from app.models.schemas import (
    BRDDocument,
    BRDGenerateResponse,
    RequirementAnalysis,
    GapAnalysisResult,
    RetrievalResult,
    ReviewResult,
    WorkflowStatus,
    AgentStatus,
    AgentStepStatus,
    StatsResponse,
)
from app.agents.orchestrator import run_pipeline
from app.services.chunking_service import chunk_text
from app.services.vector_store_service import store_requirement_chunks, store_brd_chunks
from app.database.chroma_client import get_total_knowledge_entries

# ── Data persistence helpers ─────────────────────────────────────────────

REQUIREMENTS_FILE = os.path.join(settings.DATA_DIR, "requirements.json")
BRDS_FILE = os.path.join(settings.DATA_DIR, "brds.json")


def _load_json(filepath: str) -> list[dict]:
    """Load a JSON array from file."""
    if not os.path.exists(filepath):
        return []
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return []


def _save_json(filepath: str, data: list[dict]) -> None:
    """Save a JSON array to file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# ── Requirement CRUD ─────────────────────────────────────────────────────

def save_requirement(req_id: str, text: str, project_name: str = "") -> dict:
    """Save a requirement and store its chunks in ChromaDB."""
    record = {
        "id": req_id,
        "text": text,
        "project_name": project_name,
        "created_at": datetime.now().isoformat(),
        "analyzed": False,
        "analysis": None,
    }

    # Store in JSON
    records = _load_json(REQUIREMENTS_FILE)
    # Replace if exists
    records = [r for r in records if r["id"] != req_id]
    records.append(record)
    _save_json(REQUIREMENTS_FILE, records)

    # Chunk and store in ChromaDB for RAG
    chunks = chunk_text(text)
    store_requirement_chunks(req_id, chunks, text)

    return record


def get_all_requirements() -> list[dict]:
    """Get all saved requirements."""
    return _load_json(REQUIREMENTS_FILE)


def get_requirement(req_id: str) -> dict | None:
    """Get a specific requirement by ID."""
    records = _load_json(REQUIREMENTS_FILE)
    for r in records:
        if r["id"] == req_id:
            return r
    return None


def update_requirement_analysis(req_id: str, analysis: dict) -> None:
    """Update a requirement with analysis results."""
    records = _load_json(REQUIREMENTS_FILE)
    for r in records:
        if r["id"] == req_id:
            r["analyzed"] = True
            r["analysis"] = analysis
            break
    _save_json(REQUIREMENTS_FILE, records)


def delete_requirement(req_id: str) -> bool:
    """Delete a requirement."""
    records = _load_json(REQUIREMENTS_FILE)
    new_records = [r for r in records if r["id"] != req_id]
    if len(new_records) == len(records):
        return False
    _save_json(REQUIREMENTS_FILE, new_records)
    return True


# ── BRD CRUD ─────────────────────────────────────────────────────────────

def save_brd(brd_dict: dict) -> None:
    """Save a generated BRD."""
    records = _load_json(BRDS_FILE)
    records = [r for r in records if r.get("id") != brd_dict.get("id")]
    records.append(brd_dict)
    _save_json(BRDS_FILE, records)

    # Also store in ChromaDB for future RAG context
    brd_text = _brd_to_text(brd_dict)
    chunks = chunk_text(brd_text)
    store_brd_chunks(brd_dict.get("id", "unknown"), chunks)


def get_all_brds() -> list[dict]:
    """Get all generated BRDs."""
    return _load_json(BRDS_FILE)


def get_brd(brd_id: str) -> dict | None:
    """Get a specific BRD by ID."""
    records = _load_json(BRDS_FILE)
    for r in records:
        if r.get("id") == brd_id:
            return r
    return None


# ── BRD Generation ──────────────────────────────────────────────────────

def generate_brd_full(requirement_text: str, project_name: str = "") -> BRDGenerateResponse:
    """Run the full BRD generation pipeline.

    Executes the LangGraph pipeline and returns all results.
    """
    # Run the LangGraph pipeline
    final_state = run_pipeline(requirement_text, project_name)

    # Parse results
    analysis = RequirementAnalysis(**(final_state.get("analysis") or {})) if final_state.get("analysis") else RequirementAnalysis(
        project_name=project_name or "Unknown",
        project_description="",
        stakeholders=[], functional_requirements=[], non_functional_requirements=[],
        assumptions=[], risks=[], constraints=[], gaps=[],
    )

    gaps = GapAnalysisResult(**(final_state.get("gaps") or {})) if final_state.get("gaps") else GapAnalysisResult()
    retrieval = RetrievalResult(**(final_state.get("retrieval") or {})) if final_state.get("retrieval") else RetrievalResult()
    brd = BRDDocument(**(final_state.get("brd") or {})) if final_state.get("brd") else BRDDocument()
    review = ReviewResult(**(final_state.get("review") or {})) if final_state.get("review") else ReviewResult()

    # Set requirement reference
    brd.requirement_id = ""

    # Build workflow status
    workflow_steps = final_state.get("workflow_steps", [])
    workflow = WorkflowStatus(
        steps=[AgentStepStatus(**s) for s in workflow_steps],
        overall_status=AgentStatus.COMPLETED if not final_state.get("error") else AgentStatus.FAILED,
        started_at=workflow_steps[0].get("started_at") if workflow_steps else None,
        completed_at=workflow_steps[-1].get("completed_at") if workflow_steps else None,
    )

    # Save the BRD
    save_brd(brd.model_dump())

    return BRDGenerateResponse(
        brd=brd,
        workflow=workflow,
        analysis=analysis,
        gaps=gaps,
        retrieval=retrieval,
        review=review,
    )


# ── Export ───────────────────────────────────────────────────────────────

def export_brd_pdf(brd_dict: dict) -> BytesIO:
    """Export a BRD as PDF."""
    from fpdf import FPDF

    def sanitize_text(text: str) -> str:
        if not text: return ""
        return str(text).encode('latin-1', 'replace').decode('latin-1')

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 15, sanitize_text("Business Requirement Document"), ln=True, align="C")
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, sanitize_text(brd_dict.get("project_name", "Untitled Project")), ln=True, align="C")
    pdf.ln(5)

    # Date
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, sanitize_text(f"Generated: {brd_dict.get('created_at', datetime.now().isoformat())}"), ln=True, align="C")
    pdf.ln(10)

    # Sections
    sections = [
        ("Executive Summary", brd_dict.get("executive_summary", "")),
        ("Project Scope", brd_dict.get("project_scope", "")),
        ("Timeline", brd_dict.get("timeline", "")),
        ("Budget Considerations", brd_dict.get("budget_considerations", "")),
    ]

    list_sections = [
        ("Stakeholders", brd_dict.get("stakeholders", [])),
        ("Functional Requirements", brd_dict.get("functional_requirements", [])),
        ("Non-Functional Requirements", brd_dict.get("non_functional_requirements", [])),
        ("Assumptions", brd_dict.get("assumptions", [])),
        ("Risks", brd_dict.get("risks", [])),
        ("Constraints", brd_dict.get("constraints", [])),
        ("Acceptance Criteria", brd_dict.get("acceptance_criteria", [])),
    ]

    for title, content in sections:
        if content:
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 10, sanitize_text(title), ln=True)
            pdf.set_font("Helvetica", "", 11)
            pdf.multi_cell(0, 6, sanitize_text(content))
            pdf.ln(5)

    for title, items in list_sections:
        if items:
            pdf.set_font("Helvetica", "B", 14)
            pdf.cell(0, 10, sanitize_text(title), ln=True)
            pdf.set_font("Helvetica", "", 11)
            for i, item in enumerate(items, 1):
                usable_width = pdf.w - pdf.l_margin - pdf.r_margin

                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(
                    usable_width,
                    6,
                    sanitize_text(f"{i}. {item}")
                )
            pdf.ln(5)

    # Review Score
    score = brd_dict.get("review_score", 0)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, sanitize_text(f"Review Score: {score}%"), ln=True)

    buffer = BytesIO()
    pdf.output(buffer)
    buffer.seek(0)
    return buffer


def export_brd_docx(brd_dict: dict) -> BytesIO:
    """Export a BRD as DOCX."""
    from docx import Document
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    doc = Document()

    # Title
    title = doc.add_heading("Business Requirement Document", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_heading(brd_dict.get("project_name", "Untitled Project"), level=1)
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph(f"Generated: {brd_dict.get('created_at', datetime.now().isoformat())}").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph()

    # Text sections
    sections = [
        ("Executive Summary", brd_dict.get("executive_summary", "")),
        ("Project Scope", brd_dict.get("project_scope", "")),
        ("Timeline", brd_dict.get("timeline", "")),
        ("Budget Considerations", brd_dict.get("budget_considerations", "")),
    ]

    for title, content in sections:
        if content:
            doc.add_heading(title, level=2)
            doc.add_paragraph(content)

    # List sections
    list_sections = [
        ("Stakeholders", brd_dict.get("stakeholders", [])),
        ("Functional Requirements", brd_dict.get("functional_requirements", [])),
        ("Non-Functional Requirements", brd_dict.get("non_functional_requirements", [])),
        ("Assumptions", brd_dict.get("assumptions", [])),
        ("Risks", brd_dict.get("risks", [])),
        ("Constraints", brd_dict.get("constraints", [])),
        ("Acceptance Criteria", brd_dict.get("acceptance_criteria", [])),
    ]

    for title, items in list_sections:
        if items:
            doc.add_heading(title, level=2)
            for item in items:
                doc.add_paragraph(item, style="List Bullet")

    # Review
    doc.add_heading("Review", level=2)
    score = brd_dict.get("review_score", 0)
    doc.add_paragraph(f"Review Score: {score}%")
    issues = brd_dict.get("review_issues", [])
    if issues:
        for issue in issues:
            doc.add_paragraph(issue, style="List Bullet")

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer


# ── Stats ────────────────────────────────────────────────────────────────

def get_stats() -> StatsResponse:
    """Get dashboard statistics."""
    return StatsResponse(
        total_requirements=len(get_all_requirements()),
        total_brds=len(get_all_brds()),
        total_knowledge_entries=get_total_knowledge_entries(),
    )


# ── Helper ───────────────────────────────────────────────────────────────

def _brd_to_text(brd_dict: dict) -> str:
    """Convert a BRD dict to a searchable text string."""
    parts = [
        brd_dict.get("project_name", ""),
        brd_dict.get("executive_summary", ""),
        brd_dict.get("project_scope", ""),
    ]

    for key in ["stakeholders", "functional_requirements", "non_functional_requirements", "assumptions", "risks", "constraints", "acceptance_criteria"]:
        items = brd_dict.get(key, [])
        if items:
            parts.extend(items)

    parts.append(brd_dict.get("timeline", ""))
    parts.append(brd_dict.get("budget_considerations", ""))

    return "\n".join(filter(None, parts))
