"""LangGraph Orchestrator — Real LangGraph StateGraph pipeline.

Defines the BRD generation pipeline as a LangGraph StateGraph with 5 nodes:
1. Requirement Analyzer (Gemini Call #1)
2. Gap Analysis (Local Python)
3. Knowledge Retrieval (Local ChromaDB)
4. BRD Writer (Gemini Call #2)
5. Review (Local Python)

Total Gemini API calls: 2 (maximum, with caching can be 0).
"""

import time
from datetime import datetime
from typing import TypedDict, Annotated, Any

from langgraph.graph import StateGraph, START, END

from app.models.schemas import (
    RequirementAnalysis,
    GapAnalysisResult,
    RetrievalResult,
    BRDDocument,
    ReviewResult,
    AgentStepStatus,
    AgentStatus,
    WorkflowStatus,
)
from app.agents.requirement_agent import analyze_requirement
from app.agents.gap_agent import analyze_gaps
from app.agents.retrieval_agent import retrieve_context
from app.agents.brd_writer_agent import generate_brd
from app.agents.review_agent import review_brd


# ── LangGraph State Definition ──────────────────────────────────────────

class BRDAgentState(TypedDict):
    """Shared state passed through the LangGraph pipeline."""
    # Inputs
    requirement_text: str
    project_name: str

    # Agent outputs
    analysis: dict | None
    gaps: dict | None
    retrieval: dict | None
    brd: dict | None
    review: dict | None

    # Workflow tracking
    workflow_steps: list[dict]
    current_step: int
    error: str | None


# ── Node functions ──────────────────────────────────────────────────────

AGENT_NAMES = [
    "Requirement Analyzer",
    "Gap Analysis",
    "Knowledge Retrieval",
    "BRD Writer",
    "Review",
]


def _make_step_status(agent_name: str, status: AgentStatus, **kwargs) -> dict:
    """Create a step status dict."""
    return AgentStepStatus(agent_name=agent_name, status=status, **kwargs).model_dump()


def requirement_analyzer_node(state: BRDAgentState) -> dict:
    """Node 1: Requirement Analyzer — Gemini Call #1."""
    step_idx = 0
    steps = list(state.get("workflow_steps", []))

    # Mark as running
    steps[step_idx] = _make_step_status(
        AGENT_NAMES[step_idx],
        AgentStatus.RUNNING,
        started_at=datetime.now().isoformat(),
        logs=["Starting requirement analysis...", "Calling Gemini API (Call #1)..."],
    )

    start_time = time.time()

    try:
        analysis = analyze_requirement(
            state["requirement_text"],
            state.get("project_name"),
        )

        duration = (time.time() - start_time) * 1000
        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx],
            AgentStatus.COMPLETED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            logs=[
                "Starting requirement analysis...",
                "Calling Gemini API (Call #1)...",
                f"Extracted {len(analysis.functional_requirements)} functional requirements",
                f"Identified {len(analysis.stakeholders)} stakeholders",
                f"Found {len(analysis.risks)} risks",
                f"Detected {len(analysis.gaps)} preliminary gaps",
                f"Completed in {duration:.0f}ms",
            ],
        )

        return {
            "analysis": analysis.model_dump(),
            "workflow_steps": steps,
            "current_step": 1,
        }

    except Exception as e:
        duration = (time.time() - start_time) * 1000
        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx],
            AgentStatus.FAILED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            error=str(e),
            logs=["Starting requirement analysis...", f"FAILED: {str(e)}"],
        )
        return {
            "workflow_steps": steps,
            "error": f"Requirement analysis failed: {str(e)}",
        }


def gap_analysis_node(state: BRDAgentState) -> dict:
    """Node 2: Gap Analysis — Local Python (no Gemini call)."""
    step_idx = 1
    steps = list(state.get("workflow_steps", []))

    # Skip if previous step failed
    if state.get("error"):
        steps[step_idx] = _make_step_status(AGENT_NAMES[step_idx], AgentStatus.FAILED, error="Skipped due to previous error")
        return {"workflow_steps": steps}

    steps[step_idx] = _make_step_status(
        AGENT_NAMES[step_idx],
        AgentStatus.RUNNING,
        started_at=datetime.now().isoformat(),
        logs=["Running local gap analysis...", "No Gemini API call needed"],
    )

    start_time = time.time()

    try:
        analysis = RequirementAnalysis(**state["analysis"])
        gaps = analyze_gaps(analysis)
        duration = (time.time() - start_time) * 1000

        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx],
            AgentStatus.COMPLETED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            logs=[
                "Running local gap analysis...",
                "No Gemini API call needed",
                f"Completeness score: {gaps.completeness_score}%",
                f"Missing fields: {len(gaps.missing_fields)}",
                f"Ambiguities: {len(gaps.ambiguities)}",
                f"Suggestions: {len(gaps.suggestions)}",
                f"Completed in {duration:.0f}ms",
            ],
        )

        return {
            "gaps": gaps.model_dump(),
            "workflow_steps": steps,
            "current_step": 2,
        }

    except Exception as e:
        duration = (time.time() - start_time) * 1000
        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx], AgentStatus.FAILED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            error=str(e),
        )
        return {"workflow_steps": steps, "error": f"Gap analysis failed: {str(e)}"}


def knowledge_retrieval_node(state: BRDAgentState) -> dict:
    """Node 3: Knowledge Retrieval — Local ChromaDB (no Gemini call)."""
    step_idx = 2
    steps = list(state.get("workflow_steps", []))

    if state.get("error"):
        steps[step_idx] = _make_step_status(AGENT_NAMES[step_idx], AgentStatus.FAILED, error="Skipped due to previous error")
        return {"workflow_steps": steps}

    steps[step_idx] = _make_step_status(
        AGENT_NAMES[step_idx],
        AgentStatus.RUNNING,
        started_at=datetime.now().isoformat(),
        logs=["Querying knowledge base...", "Using local Sentence Transformer embeddings", "No Gemini API call needed"],
    )

    start_time = time.time()

    try:
        analysis = RequirementAnalysis(**state["analysis"])
        retrieval = retrieve_context(
            requirement_text=state["requirement_text"],
            project_name=analysis.project_name,
        )
        duration = (time.time() - start_time) * 1000

        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx],
            AgentStatus.COMPLETED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            logs=[
                "Querying knowledge base...",
                "Using local Sentence Transformer embeddings",
                "No Gemini API call needed",
                f"Found {retrieval.total_found} relevant chunks",
                f"Top {len(retrieval.chunks)} chunks selected",
                f"Completed in {duration:.0f}ms",
            ],
        )

        return {
            "retrieval": retrieval.model_dump(),
            "workflow_steps": steps,
            "current_step": 3,
        }

    except Exception as e:
        duration = (time.time() - start_time) * 1000
        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx], AgentStatus.FAILED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            error=str(e),
        )
        # Non-fatal: we can still generate a BRD without retrieval context
        return {
            "retrieval": RetrievalResult().model_dump(),
            "workflow_steps": steps,
            "current_step": 3,
        }


def brd_writer_node(state: BRDAgentState) -> dict:
    """Node 4: BRD Writer — Gemini Call #2."""
    step_idx = 3
    steps = list(state.get("workflow_steps", []))

    if state.get("error"):
        steps[step_idx] = _make_step_status(AGENT_NAMES[step_idx], AgentStatus.FAILED, error="Skipped due to previous error")
        return {"workflow_steps": steps}

    steps[step_idx] = _make_step_status(
        AGENT_NAMES[step_idx],
        AgentStatus.RUNNING,
        started_at=datetime.now().isoformat(),
        logs=["Generating BRD document...", "Calling Gemini API (Call #2)..."],
    )

    start_time = time.time()

    try:
        analysis = RequirementAnalysis(**state["analysis"])
        gaps = GapAnalysisResult(**state["gaps"])
        retrieval = RetrievalResult(**state["retrieval"])

        brd = generate_brd(
            requirement_text=state["requirement_text"],
            analysis=analysis,
            gaps=gaps,
            retrieval=retrieval,
        )
        duration = (time.time() - start_time) * 1000

        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx],
            AgentStatus.COMPLETED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            logs=[
                "Generating BRD document...",
                "Calling Gemini API (Call #2)...",
                f"Generated executive summary ({len(brd.executive_summary)} chars)",
                f"Generated {len(brd.functional_requirements)} functional requirements",
                f"Generated {len(brd.acceptance_criteria)} acceptance criteria",
                f"Completed in {duration:.0f}ms",
            ],
        )

        return {
            "brd": brd.model_dump(),
            "workflow_steps": steps,
            "current_step": 4,
        }

    except Exception as e:
        duration = (time.time() - start_time) * 1000
        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx], AgentStatus.FAILED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            error=str(e),
            logs=["Generating BRD document...", f"FAILED: {str(e)}"],
        )
        return {"workflow_steps": steps, "error": f"BRD generation failed: {str(e)}"}


def review_node(state: BRDAgentState) -> dict:
    """Node 5: Review — Local Python validation (no Gemini call)."""
    step_idx = 4
    steps = list(state.get("workflow_steps", []))

    if state.get("error") or not state.get("brd"):
        steps[step_idx] = _make_step_status(AGENT_NAMES[step_idx], AgentStatus.FAILED, error="Skipped — no BRD to review")
        return {"workflow_steps": steps}

    steps[step_idx] = _make_step_status(
        AGENT_NAMES[step_idx],
        AgentStatus.RUNNING,
        started_at=datetime.now().isoformat(),
        logs=["Reviewing BRD completeness...", "No Gemini API call needed"],
    )

    start_time = time.time()

    try:
        brd = BRDDocument(**state["brd"])
        review = review_brd(brd)
        duration = (time.time() - start_time) * 1000

        # Update BRD with review results
        brd_dict = state["brd"].copy()
        brd_dict["review_score"] = review.completeness_score
        brd_dict["review_issues"] = review.issues

        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx],
            AgentStatus.COMPLETED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            logs=[
                "Reviewing BRD completeness...",
                "No Gemini API call needed",
                f"Review score: {review.completeness_score}%",
                f"Sections present: {len(review.sections_present)}",
                f"Issues found: {len(review.issues)}",
                f"Passed: {'Yes' if review.passed else 'No'}",
                f"Completed in {duration:.0f}ms",
            ],
        )

        return {
            "brd": brd_dict,
            "review": review.model_dump(),
            "workflow_steps": steps,
            "current_step": 5,
        }

    except Exception as e:
        duration = (time.time() - start_time) * 1000
        steps[step_idx] = _make_step_status(
            AGENT_NAMES[step_idx], AgentStatus.FAILED,
            started_at=steps[step_idx]["started_at"],
            completed_at=datetime.now().isoformat(),
            duration_ms=round(duration, 1),
            error=str(e),
        )
        return {"workflow_steps": steps}


# ── Build the LangGraph StateGraph ──────────────────────────────────────

def build_graph() -> StateGraph:
    """Build and compile the BRD generation LangGraph pipeline."""
    graph = StateGraph(BRDAgentState)

    # Add nodes
    graph.add_node("requirement_analyzer", requirement_analyzer_node)
    graph.add_node("gap_analysis", gap_analysis_node)
    graph.add_node("knowledge_retrieval", knowledge_retrieval_node)
    graph.add_node("brd_writer", brd_writer_node)
    graph.add_node("review", review_node)

    # Define edges (linear pipeline)
    graph.add_edge(START, "requirement_analyzer")
    graph.add_edge("requirement_analyzer", "gap_analysis")
    graph.add_edge("gap_analysis", "knowledge_retrieval")
    graph.add_edge("knowledge_retrieval", "brd_writer")
    graph.add_edge("brd_writer", "review")
    graph.add_edge("review", END)

    return graph


# Compile the graph (singleton)
brd_pipeline = build_graph().compile()


def run_pipeline(requirement_text: str, project_name: str = "") -> dict:
    """Execute the full BRD generation pipeline.

    Args:
        requirement_text: Raw requirement text from the user.
        project_name: Optional project name.

    Returns:
        Final state dict containing all agent outputs and workflow status.
    """
    # Initialize state with pending steps for all agents
    initial_state: BRDAgentState = {
        "requirement_text": requirement_text,
        "project_name": project_name or "",
        "analysis": None,
        "gaps": None,
        "retrieval": None,
        "brd": None,
        "review": None,
        "workflow_steps": [
            _make_step_status(name, AgentStatus.PENDING)
            for name in AGENT_NAMES
        ],
        "current_step": 0,
        "error": None,
    }

    # Run the LangGraph pipeline
    final_state = brd_pipeline.invoke(initial_state)

    return final_state
