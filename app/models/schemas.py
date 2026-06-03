"""Pydantic schemas for the entire BRD generation system."""

from __future__ import annotations

import uuid
from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


# ── Enums ────────────────────────────────────────────────────────────────

class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# ── Requirement Models ───────────────────────────────────────────────────

class RequirementInput(BaseModel):
    """Raw requirement text from the user."""
    text: str = Field(..., min_length=10, description="Raw requirement text")
    project_name: Optional[str] = Field(None, description="Optional project name override")


class RequirementRecord(BaseModel):
    """Stored requirement entry."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    text: str
    project_name: Optional[str] = None
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    analyzed: bool = False
    analysis: Optional[RequirementAnalysis] = None


# ── Agent 1: Requirement Analysis (Gemini Call #1 output) ────────────────

class RequirementAnalysis(BaseModel):
    """Structured output from the Requirement Analyzer Agent.
    This is the schema sent to Gemini for structured JSON generation.
    """
    project_name: str = Field(description="Extracted or inferred project name")
    project_description: str = Field(description="Brief project description")
    stakeholders: list[str] = Field(description="List of identified stakeholders")
    functional_requirements: list[str] = Field(description="Functional requirements extracted")
    non_functional_requirements: list[str] = Field(description="Non-functional requirements extracted")
    assumptions: list[str] = Field(description="Assumptions identified")
    risks: list[str] = Field(description="Risks identified")
    constraints: list[str] = Field(description="Constraints identified")
    gaps: list[str] = Field(description="Missing information or ambiguities detected")


# Allow forward reference
RequirementRecord.model_rebuild()


# ── Agent 2: Gap Analysis ────────────────────────────────────────────────

class GapAnalysisResult(BaseModel):
    """Output from the Gap Analysis Agent (local Python logic)."""
    missing_fields: list[str] = Field(default_factory=list, description="Fields that are empty or missing")
    ambiguities: list[str] = Field(default_factory=list, description="Ambiguous statements detected")
    suggestions: list[str] = Field(default_factory=list, description="Suggestions for improvement")
    completeness_score: float = Field(0.0, ge=0, le=100, description="Completeness percentage 0-100")
    severity: str = Field("medium", description="Overall severity: low, medium, high")


# ── Agent 3: Knowledge Retrieval ─────────────────────────────────────────

class RetrievalChunk(BaseModel):
    """A single retrieved chunk from ChromaDB."""
    content: str
    source_id: str
    similarity_score: float
    metadata: dict = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Output from the Knowledge Retrieval Agent."""
    chunks: list[RetrievalChunk] = Field(default_factory=list)
    total_found: int = 0
    query_used: str = ""


# ── Agent 4: BRD Writer ─────────────────────────────────────────────────

class BRDDocument(BaseModel):
    """Complete Business Requirement Document."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    project_name: str = ""
    executive_summary: str = ""
    project_scope: str = ""
    stakeholders: list[str] = Field(default_factory=list)
    functional_requirements: list[str] = Field(default_factory=list)
    non_functional_requirements: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    acceptance_criteria: list[str] = Field(default_factory=list)
    timeline: str = ""
    budget_considerations: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    requirement_id: str = ""
    review_score: float = 0.0
    review_issues: list[str] = Field(default_factory=list)


# ── Agent 5: Review ─────────────────────────────────────────────────────

class ReviewResult(BaseModel):
    """Output from the Review Agent (local Python validation)."""
    completeness_score: float = Field(0.0, ge=0, le=100)
    sections_present: list[str] = Field(default_factory=list)
    sections_missing: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    passed: bool = False


# ── LangGraph Agent State ───────────────────────────────────────────────

class AgentStepStatus(BaseModel):
    """Status of a single agent step in the pipeline."""
    agent_name: str
    status: AgentStatus = AgentStatus.PENDING
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    duration_ms: Optional[float] = None
    logs: list[str] = Field(default_factory=list)
    error: Optional[str] = None


class WorkflowStatus(BaseModel):
    """Overall pipeline status for frontend display."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    steps: list[AgentStepStatus] = Field(default_factory=list)
    overall_status: AgentStatus = AgentStatus.PENDING
    started_at: Optional[str] = None
    completed_at: Optional[str] = None


# ── API Request/Response ─────────────────────────────────────────────────

class BRDGenerateRequest(BaseModel):
    """Request to generate a BRD."""
    requirement_text: str = Field(..., min_length=10)
    project_name: Optional[str] = None


class BRDGenerateResponse(BaseModel):
    """Response from BRD generation."""
    brd: BRDDocument
    workflow: WorkflowStatus
    analysis: RequirementAnalysis
    gaps: GapAnalysisResult
    retrieval: RetrievalResult
    review: ReviewResult


class StatsResponse(BaseModel):
    """Dashboard statistics."""
    total_requirements: int = 0
    total_brds: int = 0
    total_knowledge_entries: int = 0


class KnowledgeSearchRequest(BaseModel):
    """Knowledge base search request."""
    query: str = Field(..., min_length=1)
    top_k: int = Field(5, ge=1, le=20)
