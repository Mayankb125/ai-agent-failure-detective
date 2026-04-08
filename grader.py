"""Scoring engine for AI Agent Failure Detective.

This module compares a model diagnosis against a hidden answer key and returns
component scores plus a final weighted score.
"""

from models import DiagnosisReward, FailureDiagnosisAction


def grade_diagnosis(action: FailureDiagnosisAction, answer_key: dict) -> DiagnosisReward:
    """Grade one diagnosis action against the expected answer key.

    Scoring weights:
    - Classification: 40%
    - Localization: 30%
    - Root cause quality: 20%
    - Fix quality: 10%
    """
    correct_type = answer_key["failure_type"]
    correct_step = answer_key["failure_step"]
    correct_root_cause = answer_key["root_cause"]

    # 1) Failure type classification score.
    classification_score = 0.0
    if action.failure_type == correct_type:
        classification_score = 1.0
    else:
        # Partial credit for closely related labels.
        close_pairs = {
            ("infinite_loop", "budget_explosion"): 0.5,
            ("budget_explosion", "infinite_loop"): 0.5,
            ("silent_wrong_answer", "hallucination"): 0.4,
            ("hallucination", "silent_wrong_answer"): 0.4,
            ("cascade_failure", "tool_misuse"): 0.3,
            ("tool_misuse", "cascade_failure"): 0.3,
            ("context_overflow", "silent_wrong_answer"): 0.35,
        }
        classification_score = close_pairs.get((action.failure_type, correct_type), 0.0)

    # 2) Failure step localization score.
    localization_score = 0.0
    step_diff = abs(action.failure_step - correct_step)
    if step_diff == 0:
        localization_score = 1.0
    elif step_diff == 1:
        localization_score = 0.7
    elif step_diff == 2:
        localization_score = 0.4
    elif step_diff <= 4:
        localization_score = 0.2
    else:
        localization_score = 0.0

    # 3) Root-cause quality score using keyword overlap.
    root_cause_score = 0.0
    if action.root_cause and len(action.root_cause) > 20:
        correct_keywords = _extract_keywords(correct_root_cause)
        agent_keywords = _extract_keywords(action.root_cause)
        if correct_keywords:
            matches = len(correct_keywords & agent_keywords)
            root_cause_score = min(1.0, matches / len(correct_keywords))

    # 4) Suggested-fix quality score using keyword overlap.
    fix_quality_score = 0.0
    correct_fix = answer_key.get("correct_fix", "")
    if action.what_agent_should_have_done and len(action.what_agent_should_have_done) > 15:
        fix_keywords = _extract_keywords(correct_fix)
        agent_fix_keywords = _extract_keywords(action.what_agent_should_have_done)
        if fix_keywords:
            matches = len(fix_keywords & agent_fix_keywords)
            fix_quality_score = min(1.0, matches / max(1, len(fix_keywords)))
        else:
            # Fallback when the answer key has no explicit fix keywords.
            fix_quality_score = 0.6

    # Final weighted total in [0.0, 1.0].
    total_score = (
        classification_score * 0.40
        + localization_score * 0.30
        + root_cause_score * 0.20
        + fix_quality_score * 0.10
    )
    total_score = round(max(0.0, min(1.0, total_score)), 3)

    # Build concise learning feedback text.
    feedback_parts = []
    if classification_score == 1.0:
        feedback_parts.append(f"Correct failure type: {correct_type}")
    elif classification_score > 0:
        feedback_parts.append(
            f"Close but wrong type (said {action.failure_type}, was {correct_type})"
        )
    else:
        feedback_parts.append(
            f"Wrong failure type (said {action.failure_type}, was {correct_type})"
        )

    if localization_score == 1.0:
        feedback_parts.append(f"Correct step: {correct_step}")
    elif localization_score >= 0.5:
        feedback_parts.append(
            f"Near miss on step (said {action.failure_step}, was {correct_step})"
        )
    else:
        feedback_parts.append(
            f"Wrong step (said {action.failure_step}, was {correct_step})"
        )

    if root_cause_score >= 0.7:
        feedback_parts.append("Root cause well explained")
    elif root_cause_score >= 0.4:
        feedback_parts.append("Root cause partially correct")
    else:
        feedback_parts.append("Root cause explanation missing key points")

    return DiagnosisReward(
        total_score=total_score,
        classification_score=round(classification_score, 3),
        localization_score=round(localization_score, 3),
        root_cause_score=round(root_cause_score, 3),
        fix_quality_score=round(fix_quality_score, 3),
        feedback=" | ".join(feedback_parts),
        correct_failure_type=correct_type,
        correct_failure_step=correct_step,
    )


def _extract_keywords(text: str) -> set:
    """Extract a lightweight set of domain keywords from free text."""
    if not text:
        return set()

    domain_keywords = {
        "retry",
        "loop",
        "infinite",
        "budget",
        "token",
        "cost",
        "context",
        "window",
        "overflow",
        "dropped",
        "lost",
        "wrong",
        "incorrect",
        "currency",
        "validate",
        "check",
        "drop",
        "delete",
        "table",
        "database",
        "cascade",
        "sub-agent",
        "orchestrator",
        "agent",
        "tool",
        "step",
        "before",
        "after",
        "sequence",
        "order",
        "stop",
        "limit",
        "backoff",
        "alternative",
        "fallback",
        "silent",
        "hallucination",
        "misuse",
        "checkpoint",
    }

    text_lower = text.lower()
    return {keyword for keyword in domain_keywords if keyword in text_lower}
