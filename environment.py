"""Core OpenEnv-compatible environment for failure diagnosis training.

This module exposes the environment class used by API endpoints and by
inference/evaluation scripts.
"""

import random
import uuid
from typing import Any, Dict, Tuple

from data.easy_traces import EASY_TRACES
from data.hard_traces import HARD_TRACES
from data.medium_traces import MEDIUM_TRACES
from grader import grade_diagnosis
from models import (
    DiagnosisReward,
    DiagnosisState,
    FailureDiagnosisAction,
    FailureTraceObservation,
    TraceStep,
)


class AgentFailureDetectiveEnvironment:
    """Environment for diagnosing failures in agent execution traces.

    Tasks:
    - trace_classification: easier traces
    - root_cause_analysis: medium traces
    - full_incident_report: hard traces
    """

    TASK_DATA = {
        "trace_classification": EASY_TRACES,
        "root_cause_analysis": MEDIUM_TRACES,
        "full_incident_report": HARD_TRACES,
    }

    TASK_INSTRUCTIONS = {
        "trace_classification": (
            "You are a senior AI engineer. "
            "Read this execution trace of a failed AI agent carefully. "
            "Identify: (1) what TYPE of failure this is, "
            "(2) which STEP number the failure started at, "
            "(3) the ROOT CAUSE in one sentence, "
            "(4) what the agent SHOULD have done instead. "
            "Be specific about step numbers."
        ),
        "root_cause_analysis": (
            "You are a senior AI reliability engineer. "
            "This trace has a complex failure - possibly multiple issues. "
            "Perform a DEEP root cause analysis: "
            "(1) identify the PRIMARY failure type and step, "
            "(2) explain the full chain of events that led to the failure, "
            "(3) identify any secondary failure patterns, "
            "(4) describe what the correct behavior should have been at each key step."
        ),
        "full_incident_report": (
            "You are a principal AI engineer writing a post-incident report. "
            "This trace represents a production incident that caused real damage. "
            "Write a COMPLETE diagnosis: "
            "(1) primary failure type and exact step, "
            "(2) full root cause with technical detail, "
            "(3) all secondary failures and how they cascaded, "
            "(4) estimated financial or operational impact, "
            "(5) specific fixes needed at each failure point, "
            "(6) prevention measures for the future."
        ),
    }

    def __init__(self, task_name: str = "trace_classification", max_steps: int = 8):
        self.task_name = task_name
        self.max_steps = max_steps
        self._reset_internal_state()

    def _reset_internal_state(self) -> None:
        """Reset per-episode internal tracking values."""
        self.current_trace_data = None
        self.current_answer_key = None
        self.step_count = 0
        self.total_score = 0.0
        self.episode_id = str(uuid.uuid4())[:8]
        self.done = False
        self.traces_diagnosed = 0

    def _build_steps(self) -> list[TraceStep]:
        """Convert raw dictionary steps into validated TraceStep objects."""
        steps: list[TraceStep] = []
        for item in self.current_trace_data["steps"]:
            steps.append(
                TraceStep(
                    step_number=item["step_number"],
                    timestamp=item["timestamp"],
                    tool_name=item["tool_name"],
                    tool_input=item.get("tool_input"),
                    tool_output=item.get("tool_output"),
                    status=item["status"],
                    error_message=item.get("error_message"),
                    tokens_used=item.get("tokens_used", 0),
                    cost_usd=item.get("cost_usd", 0.0),
                )
            )
        return steps

    def _build_observation(self, instruction: str) -> FailureTraceObservation:
        """Create an observation payload for the agent from current trace data."""
        steps = self._build_steps()
        return FailureTraceObservation(
            trace_id=self.current_trace_data["trace_id"],
            agent_name=self.current_trace_data["agent_name"],
            task_description=self.current_trace_data["task_description"],
            steps=steps,
            total_steps=len(steps),
            total_tokens_used=self.current_trace_data["total_tokens_used"],
            total_cost_usd=self.current_trace_data["total_cost_usd"],
            outcome=self.current_trace_data["outcome"],
            task_name=self.task_name,
            episode_instruction=instruction,
        )

    def reset(self) -> FailureTraceObservation:
        """Start a new episode by sampling one trace from the chosen task pool."""
        self._reset_internal_state()

        trace_pool = self.TASK_DATA.get(self.task_name, EASY_TRACES)
        self.current_trace_data = random.choice(trace_pool)
        self.current_answer_key = self.current_trace_data["answer_key"]

        return self._build_observation(self.TASK_INSTRUCTIONS[self.task_name])

    def step(
        self,
        action: FailureDiagnosisAction,
    ) -> Tuple[FailureTraceObservation, DiagnosisReward, bool, Dict[str, Any]]:
        """Evaluate a submitted diagnosis and return observation/reward/done/info."""
        if self.done:
            raise RuntimeError("Episode complete. Call reset() to start a new trace.")

        self.step_count += 1
        self.traces_diagnosed += 1

        reward = grade_diagnosis(action, self.current_answer_key)
        self.total_score = reward.total_score
        self.done = True

        observation = self._build_observation(
            f"Diagnosis complete. Score: {reward.total_score:.3f}. {reward.feedback}"
        )

        info = {
            "episode_id": self.episode_id,
            "task": self.task_name,
            "trace_id": self.current_trace_data["trace_id"],
            "total_score": reward.total_score,
            "classification_score": reward.classification_score,
            "localization_score": reward.localization_score,
            "correct_failure_type": reward.correct_failure_type,
            "correct_failure_step": reward.correct_failure_step,
        }

        return observation, reward, self.done, info

    @property
    def state(self) -> DiagnosisState:
        """Expose a lightweight snapshot of current episode progress."""
        return DiagnosisState(
            task_name=self.task_name,
            trace_id=self.current_trace_data["trace_id"] if self.current_trace_data else "none",
            episode_step=self.step_count,
            current_score=self.total_score,
            episode_complete=self.done,
            traces_diagnosed_total=self.traces_diagnosed,
        )
