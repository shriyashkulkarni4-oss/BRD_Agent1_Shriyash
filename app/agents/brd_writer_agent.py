"""BRD Writer Agent — Gemini Call #2.

Generates the complete Business Requirement Document using:
- Structured requirements from Agent 1
- Gap analysis from Agent 2
- Retrieved context from Agent 3
"""

from google import genai
from app.config import settings
from app.models.schemas import (
    RequirementAnalysis,
    GapAnalysisResult,
    RetrievalResult,
    BRDDocument,
)
from app.services.cache_service import get_cached_brd, cache_brd, text_hash

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    """Lazy-init the Gemini client."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


SYSTEM_PROMPT = """You are an expert Technical Writer specializing in Business Requirement Documents (BRDs).

Generate a COMPLETE, PROFESSIONAL Business Requirement Document based on the provided analysis.

Your BRD must include ALL of the following sections:

1. **executive_summary**: A comprehensive executive summary (3-5 paragraphs) covering the project purpose, scope, key objectives, and expected outcomes.

2. **project_scope**: Detailed project scope including in-scope and out-of-scope items.

3. **stakeholders**: Complete list of stakeholders with their roles and responsibilities.

4. **functional_requirements**: Detailed functional requirements, each as a clear, testable statement.

5. **non_functional_requirements**: Comprehensive non-functional requirements covering performance, security, scalability, usability, etc.

6. **assumptions**: All assumptions with context.

7. **risks**: Risks with severity and mitigation strategies.

8. **constraints**: All project constraints.

9. **acceptance_criteria**: Specific, measurable acceptance criteria for each major requirement.

10. **timeline**: Estimated project timeline with key milestones.

11. **budget_considerations**: Budget considerations and cost factors.

Use the gap analysis to address any identified issues by incorporating them naturally into the relevant sections. 
CRITICAL: DO NOT include a "Suggestions", "Recommendations", or "Gap Analysis" header in your generated text. Blend the solutions smoothly into the document so it reads like a finished product.
Use retrieved context from similar projects to enrich the document.
Write in a professional, clear, and detailed manner.
"""


def generate_brd(
    requirement_text: str,
    analysis: RequirementAnalysis,
    gaps: GapAnalysisResult,
    retrieval: RetrievalResult,
) -> BRDDocument:
    """Generate a complete BRD document using Gemini.

    This is Gemini API Call #2 of the pipeline.

    Args:
        requirement_text: Original raw requirement text.
        analysis: Structured analysis from Agent 1.
        gaps: Gap analysis from Agent 2.
        retrieval: Retrieved context from Agent 3.

    Returns:
        Complete BRDDocument.
    """
    # Build context hash for caching
    context_hash = text_hash(
        str(analysis.model_dump()) + str(gaps.model_dump())
    )

    # Check cache
    cached = get_cached_brd(requirement_text, context_hash)
    if cached:
        return BRDDocument(**cached)

    # Build the prompt with all gathered context
    user_prompt = _build_prompt(requirement_text, analysis, gaps, retrieval)

    client = _get_client()

    # Define the response schema for structured output
    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=user_prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": _BRDGenerationSchema,
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.4,
        },
    )

    parsed = response.parsed

    # Build the BRD document
    brd = BRDDocument(
        project_name=analysis.project_name,
        executive_summary=parsed.executive_summary,
        project_scope=parsed.project_scope,
        stakeholders=parsed.stakeholders,
        functional_requirements=parsed.functional_requirements,
        non_functional_requirements=parsed.non_functional_requirements,
        assumptions=parsed.assumptions,
        risks=parsed.risks,
        constraints=parsed.constraints,
        acceptance_criteria=parsed.acceptance_criteria,
        timeline=parsed.timeline,
        budget_considerations=parsed.budget_considerations,
    )

    # Cache the result
    cache_brd(requirement_text, context_hash, brd.model_dump())

    return brd


def _build_prompt(
    requirement_text: str,
    analysis: RequirementAnalysis,
    gaps: GapAnalysisResult,
    retrieval: RetrievalResult,
) -> str:
    """Build the comprehensive prompt for BRD generation."""
    sections = [
        "=== ORIGINAL REQUIREMENT TEXT ===",
        requirement_text,
        "",
        "=== STRUCTURED ANALYSIS ===",
        f"Project Name: {analysis.project_name}",
        f"Description: {analysis.project_description}",
        f"Stakeholders: {', '.join(analysis.stakeholders)}",
        "",
        "Functional Requirements:",
        *[f"  - {r}" for r in analysis.functional_requirements],
        "",
        "Non-Functional Requirements:",
        *[f"  - {r}" for r in analysis.non_functional_requirements],
        "",
        "Assumptions:",
        *[f"  - {a}" for a in analysis.assumptions],
        "",
        "Risks:",
        *[f"  - {r}" for r in analysis.risks],
        "",
        "Constraints:",
        *[f"  - {c}" for c in analysis.constraints],
        "",
        "=== GAP ANALYSIS ===",
        f"Completeness Score: {gaps.completeness_score}%",
        f"Severity: {gaps.severity}",
    ]

    if gaps.missing_fields:
        sections.append(f"Missing Fields: {', '.join(gaps.missing_fields)}")
    if gaps.suggestions:
        sections.append("Suggestions to address:")
        sections.extend([f"  - {s}" for s in gaps.suggestions])
    if gaps.ambiguities:
        sections.append("Ambiguities detected:")
        sections.extend([f"  - {a}" for a in gaps.ambiguities])

    # Add retrieved context if available
    if retrieval.chunks:
        sections.extend([
            "",
            "=== SIMILAR PROJECTS / HISTORICAL CONTEXT ===",
            "Use these as reference to enrich the BRD:",
        ])
        for i, chunk in enumerate(retrieval.chunks[:3]):  # Limit to top 3 to save tokens
            sections.append(f"\n--- Context {i+1} (similarity: {chunk.similarity_score}) ---")
            sections.append(chunk.content[:500])  # Truncate long chunks

    sections.extend([
        "",
        "=== INSTRUCTION ===",
        "Generate a complete, professional BRD addressing all the above information.",
        "Address the gaps and ambiguities identified in the gap analysis.",
        "Use the historical context to enrich the document where applicable.",
    ])

    return "\n".join(sections)


# ── Schema for Gemini structured output ──────────────────────────────────

from pydantic import BaseModel, Field


class _BRDGenerationSchema(BaseModel):
    """Schema for Gemini's structured BRD output."""
    executive_summary: str = Field(description="Comprehensive executive summary")
    project_scope: str = Field(description="Detailed project scope")
    stakeholders: list[str] = Field(description="Stakeholders with roles")
    functional_requirements: list[str] = Field(description="Detailed functional requirements")
    non_functional_requirements: list[str] = Field(description="Non-functional requirements")
    assumptions: list[str] = Field(description="All assumptions")
    risks: list[str] = Field(description="Risks with mitigation strategies")
    constraints: list[str] = Field(description="Project constraints")
    acceptance_criteria: list[str] = Field(description="Measurable acceptance criteria")
    timeline: str = Field(description="Project timeline with milestones")
    budget_considerations: str = Field(description="Budget considerations")
