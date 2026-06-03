"""Review Agent — Local Python validation (NO Gemini calls).

Verifies the completeness of the generated BRD,
checks for missing or thin sections, and produces a review score.
"""

from app.models.schemas import BRDDocument, ReviewResult

# Required sections and their minimum lengths (characters)
REQUIRED_SECTIONS = {
    "executive_summary": 100,
    "project_scope": 50,
    "stakeholders": 0,  # List — checked separately
    "functional_requirements": 0,  # List
    "non_functional_requirements": 0,  # List
    "assumptions": 0,  # List
    "risks": 0,  # List
    "acceptance_criteria": 0,  # List
    "timeline": 30,
    "budget_considerations": 20,
}

# Minimum list lengths
MIN_LIST_LENGTHS = {
    "stakeholders": 2,
    "functional_requirements": 2,
    "non_functional_requirements": 2,
    "assumptions": 1,
    "risks": 1,
    "acceptance_criteria": 2,
    "constraints": 1,
}


def review_brd(brd: BRDDocument) -> ReviewResult:
    """Review the generated BRD for completeness and quality.

    Uses Python-based validation — no Gemini API calls.

    Args:
        brd: The generated BRD document to review.

    Returns:
        ReviewResult with score, issues, and section status.
    """
    sections_present: list[str] = []
    sections_missing: list[str] = []
    issues: list[str] = []

    total_checks = 0
    passed_checks = 0

    # ── Check text sections ──────────────────────────────────────────
    for section, min_length in REQUIRED_SECTIONS.items():
        total_checks += 1
        value = getattr(brd, section, None)

        if isinstance(value, str):
            if value and len(value.strip()) >= min_length:
                sections_present.append(section)
                passed_checks += 1
            elif value and len(value.strip()) < min_length:
                sections_present.append(section)
                issues.append(
                    f"Section '{section}' is too brief ({len(value.strip())} chars, minimum {min_length})."
                )
                passed_checks += 0.5
            else:
                sections_missing.append(section)
                issues.append(f"Section '{section}' is empty.")
        elif isinstance(value, list):
            if value and len(value) > 0:
                sections_present.append(section)
                passed_checks += 1
            else:
                sections_missing.append(section)
                issues.append(f"Section '{section}' is empty (no items).")

    # ── Check list sections for minimum lengths ──────────────────────
    for section, min_len in MIN_LIST_LENGTHS.items():
        value = getattr(brd, section, None)
        if isinstance(value, list) and 0 < len(value) < min_len:
            issues.append(
                f"Section '{section}' has only {len(value)} item(s), recommend at least {min_len}."
            )

    # ── Cross-reference checks ───────────────────────────────────────
    # Check if acceptance criteria reference functional requirements
    if brd.functional_requirements and brd.acceptance_criteria:
        if len(brd.acceptance_criteria) < len(brd.functional_requirements) // 2:
            issues.append(
                f"Only {len(brd.acceptance_criteria)} acceptance criteria for "
                f"{len(brd.functional_requirements)} functional requirements. "
                f"Consider adding more acceptance criteria."
            )

    # Check for consistency in stakeholders
    if brd.stakeholders and brd.executive_summary:
        summary_lower = brd.executive_summary.lower()
        mentioned_stakeholders = sum(
            1 for s in brd.stakeholders if any(word.lower() in summary_lower for word in s.split()[:2])
        )
        if mentioned_stakeholders == 0:
            issues.append("No stakeholders are referenced in the executive summary.")

    # ── Calculate score ──────────────────────────────────────────────
    completeness_score = (passed_checks / max(total_checks, 1)) * 100

    # Deduct for issues
    deduction = min(30, len(issues) * 3)
    completeness_score = max(0, completeness_score - deduction)

    passed = completeness_score >= 70 and len(sections_missing) == 0

    return ReviewResult(
        completeness_score=round(completeness_score, 1),
        sections_present=sections_present,
        sections_missing=sections_missing,
        issues=issues,
        passed=passed,
    )
