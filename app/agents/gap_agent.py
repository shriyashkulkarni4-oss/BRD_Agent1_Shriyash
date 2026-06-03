"""Gap Analysis Agent — Local Python logic (NO Gemini calls).

Validates the structured output from the Requirement Analyzer Agent,
detects missing information, ambiguities, and calculates a completeness score.
"""

from app.models.schemas import RequirementAnalysis, GapAnalysisResult

# Minimum expectations for a complete requirement set
MIN_STAKEHOLDERS = 2
MIN_FUNCTIONAL_REQS = 2
MIN_NON_FUNCTIONAL_REQS = 2
MIN_ASSUMPTIONS = 1
MIN_RISKS = 1

# Non-functional requirement categories to check for
NFR_CATEGORIES = [
    "performance",
    "security",
    "scalability",
    "usability",
    "reliability",
    "availability",
    "maintainability",
    "compliance",
]


def analyze_gaps(analysis: RequirementAnalysis) -> GapAnalysisResult:
    """Perform gap analysis on the structured requirement analysis.

    Uses rule-based Python logic to validate completeness,
    detect missing fields, and flag ambiguities.

    Args:
        analysis: Structured output from the Requirement Analyzer Agent.

    Returns:
        GapAnalysisResult with missing fields, suggestions, and score.
    """
    missing_fields: list[str] = []
    ambiguities: list[str] = []
    suggestions: list[str] = []

    # Merge gaps already detected by Gemini
    if analysis.gaps:
        ambiguities.extend(analysis.gaps)

    # ── Check stakeholders ───────────────────────────────────────────
    if not analysis.stakeholders:
        missing_fields.append("stakeholders")
        suggestions.append("Identify key stakeholders including project sponsor, end users, and development team.")
    elif len(analysis.stakeholders) < MIN_STAKEHOLDERS:
        suggestions.append(
            f"Only {len(analysis.stakeholders)} stakeholder(s) identified. "
            f"Consider identifying additional stakeholders (e.g., QA team, operations, compliance)."
        )

    # ── Check functional requirements ────────────────────────────────
    if not analysis.functional_requirements:
        missing_fields.append("functional_requirements")
        suggestions.append("No functional requirements extracted. Please provide specific feature descriptions.")
    elif len(analysis.functional_requirements) < MIN_FUNCTIONAL_REQS:
        suggestions.append(
            f"Only {len(analysis.functional_requirements)} functional requirement(s) found. "
            f"Consider elaborating on user stories and features."
        )

    # Check for vague requirements
    vague_keywords = ["etc", "and so on", "maybe", "possibly", "tbd", "to be decided", "somehow"]
    for i, req in enumerate(analysis.functional_requirements):
        req_lower = req.lower()
        for kw in vague_keywords:
            if kw in req_lower:
                ambiguities.append(f"Functional requirement #{i+1} contains vague term '{kw}': '{req[:80]}...'")
                break

    # ── Check non-functional requirements ────────────────────────────
    if not analysis.non_functional_requirements:
        missing_fields.append("non_functional_requirements")
        suggestions.append("No non-functional requirements found. Address performance, security, and scalability.")
    else:
        # Check which NFR categories are covered
        nfr_text = " ".join(analysis.non_functional_requirements).lower()
        missing_categories = []
        for category in NFR_CATEGORIES:
            if category not in nfr_text:
                missing_categories.append(category)
        if missing_categories:
            suggestions.append(
                f"Consider addressing these NFR categories: {', '.join(missing_categories)}"
            )

    # ── Check assumptions ────────────────────────────────────────────
    if not analysis.assumptions:
        missing_fields.append("assumptions")
        suggestions.append("No assumptions documented. State technology, team, and environment assumptions.")
    elif len(analysis.assumptions) < MIN_ASSUMPTIONS:
        suggestions.append("Consider documenting more assumptions about technology stack, team size, and timeline.")

    # ── Check risks ──────────────────────────────────────────────────
    if not analysis.risks:
        missing_fields.append("risks")
        suggestions.append("No risks identified. Consider technical, business, and operational risks.")
    elif len(analysis.risks) < MIN_RISKS:
        suggestions.append("Consider identifying additional risks related to dependencies, timelines, or technology choices.")

    # ── Check constraints ────────────────────────────────────────────
    if not analysis.constraints:
        missing_fields.append("constraints")
        suggestions.append("No constraints documented. Address budget, timeline, and technology constraints.")

    # ── Check project description ────────────────────────────────────
    if not analysis.project_description or len(analysis.project_description) < 20:
        missing_fields.append("project_description")
        suggestions.append("Project description is too brief. Elaborate on the project's purpose and goals.")

    # ── Calculate completeness score ─────────────────────────────────
    total_checks = 8  # Total categories we check
    passed_checks = total_checks - len(missing_fields)

    # Bonus points for thoroughness
    bonus = 0
    if len(analysis.functional_requirements) >= 5:
        bonus += 5
    if len(analysis.non_functional_requirements) >= 3:
        bonus += 5
    if len(analysis.stakeholders) >= 3:
        bonus += 5
    if len(analysis.risks) >= 3:
        bonus += 5

    completeness_score = min(100, (passed_checks / total_checks) * 80 + bonus)

    # Determine severity
    if completeness_score >= 80:
        severity = "low"
    elif completeness_score >= 50:
        severity = "medium"
    else:
        severity = "high"

    return GapAnalysisResult(
        missing_fields=missing_fields,
        ambiguities=ambiguities,
        suggestions=suggestions,
        completeness_score=round(completeness_score, 1),
        severity=severity,
    )
