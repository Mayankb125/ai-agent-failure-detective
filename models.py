from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# This file defines all structured data used by the project.
# Think of each class as a strict "form" that validates input/output.

class TraceStep(BaseModel):
    """One tool call in a failed agent execution trace."""

    # Basic identity for this step in the timeline.
    step_number: int = Field(description="Step number starting from 1")
    timestamp: str = Field(description="When this step happened e.g. 2026-04-08T09:00:01")

    # Which tool was called and what data was exchanged.
    tool_name: str = Field(description="Which tool the agent called e.g. send_email")
    tool_input: Optional[Dict[str, Any]] = Field(
        default=None,
        description="What the agent passed to the tool",
    )
    tool_output: Optional[str] = Field(
        default=None,
        description="What the tool returned back",
    )
    status: str = Field(description="success / failed / timeout / error")
    error_message: Optional[str] = Field(
        default=None,
        description="Error text if status is failed",
    )

    # Resource usage for cost-aware failure analysis.
    tokens_used: int = Field(default=0, description="Tokens consumed in this step")
    cost_usd: float = Field(default=0.0, description="Dollar cost of this step")


class FailureTraceObservation(BaseModel):
    """What the diagnosing agent receives as input for one episode."""

    # Trace metadata.
    trace_id: str = Field(description="Unique ID for this trace e.g. TRACE-001")
    agent_name: str = Field(description="Name of the failed agent e.g. report-sender-v2")
    task_description: str = Field(description="What this agent was supposed to do")

    # Full execution history.
    steps: List[TraceStep] = Field(description="All steps the agent took - the full log")
    total_steps: int = Field(description="Total number of steps in the trace")
    total_tokens_used: int = Field(description="Total tokens burned across all steps")
    total_cost_usd: float = Field(description="Total dollar cost of this run")
    outcome: str = Field(
        description="What happened: running_forever / crashed / wrong_output / success_but_wrong"
    )
    task_name: str = Field(description="Which task: trace_classification / root_cause / full_report")
    episode_instruction: str = Field(description="What the diagnosing agent must do")


class FailureDiagnosisAction(BaseModel):
    """What the diagnosing agent submits back to the environment."""

    # Core classification output.
    failure_type: str = Field(
        description=(
            "Type of failure: "
            "infinite_loop / silent_wrong_answer / context_overflow / "
            "tool_misuse / hallucination / cascade_failure / budget_explosion"
        )
    )
    failure_step: int = Field(description="Step number where the failure first started")

    # Explanation fields used for qualitative grading.
    root_cause: str = Field(description="WHY did this failure happen - agent's detailed explanation")
    what_agent_should_have_done: str = Field(
        description="What the correct behavior should have been at the failure step"
    )

    # Severity and cost estimate for incident impact.
    severity: str = Field(description="How bad is this: critical / high / medium / low")

    estimated_waste_usd: float = Field(
        default=0.0,
        description="How much money was wasted due to this failure",
    )

    # Confidence is constrained to [0.0, 1.0] by Pydantic.
    confidence: float = Field(
        description="How confident is the agent in its diagnosis 0.0 to 1.0",
        ge=0.0,
        le=1.0,
    )


class DiagnosisReward(BaseModel):
    """Score breakdown returned by the grader after one diagnosis."""

    # Final normalized score.
    total_score: float = Field(description="Final score 0.0 to 1.0")

    # Component scores used to explain grading.
    classification_score: float = Field(description="Score for identifying failure type")
    localization_score: float = Field(description="Score for finding the right step")
    root_cause_score: float = Field(description="Score for explaining why it failed")
    fix_quality_score: float = Field(description="Score for suggesting the right fix")

    # Human-readable feedback plus the correct answer key fields.
    feedback: str = Field(description="What the agent got right and wrong")
    correct_failure_type: str = Field(description="The actual failure type for learning")
    correct_failure_step: int = Field(description="The actual step where failure started")


class DiagnosisState(BaseModel):
    """Lightweight snapshot of environment state for status endpoints."""

    task_name: str
    trace_id: str
    episode_step: int
    current_score: float
    episode_complete: bool
    traces_diagnosed_total: int
