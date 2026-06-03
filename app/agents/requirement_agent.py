"""Requirement Analyzer Agent — Gemini Call #1.

Extracts structured information from raw requirement text in a single API call:
project name, stakeholders, functional/non-functional requirements,
assumptions, risks, constraints, and preliminary gaps.
"""

from google import genai
from app.config import settings
from app.models.schemas import RequirementAnalysis
from app.services.cache_service import get_cached_analysis, cache_analysis

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    """Lazy-init the Gemini client."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


SYSTEM_PROMPT = """You are an expert Business Analyst specializing in Business Requirement Documents (BRDs).

Analyze the given raw requirement text and extract ALL of the following in a single structured response:

1. **project_name**: Infer or extract the project name. If not explicitly stated, create a concise, descriptive name.
2. **project_description**: Write a brief 2-3 sentence project description.
3. **stakeholders**: Identify all stakeholders (both explicit and implied). Include roles like end users, project sponsors, development team, QA, etc.
4. **functional_requirements**: Extract all functional requirements. Each should be a clear, actionable statement.
5. **non_functional_requirements**: Extract non-functional requirements (performance, security, scalability, usability, reliability, compliance, etc.). If not explicitly stated, infer reasonable ones based on the project context.
6. **assumptions**: Identify assumptions (stated or implied).
7. **risks**: Identify risks (technical, business, operational).
8. **constraints**: Identify constraints (budget, timeline, technology, regulatory).
9. **gaps**: Detect missing information, ambiguities, and incomplete requirements. Be thorough — flag anything that a good BA would ask about.

Be thorough and professional. If information is not explicitly stated, make reasonable inferences based on context and mark them clearly.
"""


def analyze_requirement(requirement_text: str, project_name: str | None = None) -> RequirementAnalysis:
    """Analyze raw requirement text using Gemini (with caching).

    This is Gemini API Call #1 of the pipeline.

    Args:
        requirement_text: Raw requirement text from user.
        project_name: Optional project name override.

    Returns:
        RequirementAnalysis with all extracted fields.
    """
    # Check cache first
    cached = get_cached_analysis(requirement_text)
    if cached:
        analysis = RequirementAnalysis(**cached)
        if project_name:
            analysis.project_name = project_name
        return analysis

    # Build prompt
    user_prompt = f"Analyze the following requirement text:\n\n{requirement_text}"
    if project_name:
        user_prompt += f"\n\nNote: The project name is: {project_name}"

    client = _get_client()

    response = client.models.generate_content(
        model=settings.GEMINI_MODEL,
        contents=user_prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": RequirementAnalysis,
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.3,
        },
    )

    # Parse structured output
    analysis = response.parsed

    # Override project name if provided
    if project_name and analysis:
        analysis.project_name = project_name

    # Cache the result
    if analysis:
        cache_analysis(requirement_text, analysis.model_dump())

    return analysis
