"""Baseline inference runner for AI Agent Failure Detective.

Judges execute this script to run the diagnosing agent across all tasks.
It prints required progress logs in [START] / [STEP] / [END] format.
"""

import json
import os
import time
import textwrap
from typing import List, Optional

import httpx
from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, OpenAI

from environment import AgentFailureDetectiveEnvironment
from models import FailureDiagnosisAction

# Load variables from .env if present.
load_dotenv()

# Runtime configuration.
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
MAX_STEPS = int(os.getenv("MAX_STEPS", "8"))
MAX_API_RETRIES = int(os.getenv("MAX_API_RETRIES", "3"))
CA_BUNDLE_PATH = os.getenv("CA_BUNDLE_PATH", "").strip()

# Keep TLS verification enabled by default.
# Set SSL_VERIFY=false only on networks with custom/intercepting certificates.
SSL_VERIFY = os.getenv("SSL_VERIFY", "true").strip().lower() not in {"0", "false", "no"}
VERIFY_SETTING = CA_BUNDLE_PATH if CA_BUNDLE_PATH else SSL_VERIFY

# OpenAI-compatible client pointed at Hugging Face router.
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=API_KEY,
    http_client=httpx.Client(verify=VERIFY_SETTING, timeout=120.0),
)

# System instructions for the diagnosing model.
SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a senior AI reliability engineer specializing in debugging
    AI agent failures in production systems.

    You will be given an execution trace of a failed AI agent.
    Your job is to diagnose exactly what went wrong.

    FAILURE TYPES you must choose from:
    - infinite_loop: Agent keeps calling same tool repeatedly without stopping
    - budget_explosion: Agent burns excessive tokens/money on a simple task
    - silent_wrong_answer: Agent reports success but produced wrong output
    - context_overflow: Agent lost earlier information due to context window limit
    - tool_misuse: Agent called a tool in wrong order or with wrong inputs
    - hallucination: Agent made up facts not supported by tool outputs
    - cascade_failure: One failure triggered a chain of downstream failures

    You MUST respond in valid JSON only - no markdown, no explanation, just JSON:
    {
        "failure_type": "infinite_loop",
        "failure_step": 3,
        "root_cause": "Detailed explanation of WHY this failed",
        "what_agent_should_have_done": "What the correct behavior was",
        "severity": "critical",
        "estimated_waste_usd": 4.23,
        "confidence": 0.9
    }

    Valid severity values: critical / high / medium / low
    Be specific about step numbers. Read every step carefully.
    """
).strip()


def log_start(task: str, env_name: str, model: str) -> None:
    """Required log format for task start."""
    print(f"[START] task={task} env={env_name} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    """Required log format for each step."""
    error_val = error if error else "null"
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} "
        f"done={str(done).lower()} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    """Required log format for task completion."""
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


def build_user_prompt(observation) -> str:
    """Convert observation object into readable text for the LLM."""
    steps_text = ""
    for step in observation.steps:
        line = (
            f"Step {step.step_number} [{step.timestamp}]\n"
            f"  Tool: {step.tool_name}\n"
            f"  Input: {json.dumps(step.tool_input) if step.tool_input else 'none'}\n"
            f"  Output: {step.tool_output or 'none'}\n"
            f"  Status: {step.status}\n"
        )
        if step.error_message:
            line += f"  Error: {step.error_message}\n"
        line += f"  Tokens: {step.tokens_used} | Cost: ${step.cost_usd:.4f}\n"
        steps_text += line + "\n"

    return textwrap.dedent(
        f"""
        FAILED AGENT TRACE
        ==================
        Agent Name: {observation.agent_name}
        Task: {observation.task_description}
        Outcome: {observation.outcome}
        Total Steps: {observation.total_steps}
        Total Tokens: {observation.total_tokens_used:,}
        Total Cost: ${observation.total_cost_usd:.4f}

        EXECUTION STEPS:
        {steps_text}

        YOUR JOB: {observation.episode_instruction}

        Respond with JSON diagnosis only.
        """
    ).strip()


def _call_model_with_retries(messages: list[dict]) -> object:
    """Call the model with retry/backoff for transient network errors."""
    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_API_RETRIES + 1):
        try:
            return client.chat.completions.create(
                model=MODEL_NAME,
                messages=messages,
                max_tokens=1000,
                temperature=0.1,
            )
        except (APIConnectionError, APITimeoutError, httpx.HTTPError) as exc:
            last_error = exc
            if attempt == MAX_API_RETRIES:
                break
            # Linear backoff keeps retries predictable during benchmarking.
            time.sleep(1.5 * attempt)

    raise RuntimeError(f"api_connection_error:{str(last_error)[:120]}")


def _extract_model_text(response: object) -> str:
    """Normalize model response into plain text and validate expected structure."""
    if isinstance(response, str):
        raw = response.strip()
        if raw:
            return raw
        raise RuntimeError("empty_string_response")

    if hasattr(response, "choices") and getattr(response, "choices"):
        message = response.choices[0].message
        content = getattr(message, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
        raise RuntimeError(f"unexpected_message_content_type:{type(content).__name__}")

    raise RuntimeError(f"unexpected_response_type:{type(response).__name__}")


def run_task(task_name: str) -> float:
    """Run one task episode and return final score."""
    env = AgentFailureDetectiveEnvironment(task_name=task_name, max_steps=MAX_STEPS)
    rewards: List[float] = []
    final_score = 0.0
    success = False

    log_start(task=task_name, env_name="ai-agent-failure-detective", model=MODEL_NAME)

    try:
        observation = env.reset()

        for step in range(1, MAX_STEPS + 1):
            try:
                user_prompt = build_user_prompt(observation)

                response = _call_model_with_retries(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ]
                )

                raw = _extract_model_text(response)

                # Some models return fenced JSON; strip wrappers safely.
                if "```" in raw:
                    raw = raw.split("```")[1]
                    if raw.startswith("json"):
                        raw = raw[4:]
                raw = raw.strip()

                parsed = json.loads(raw)
                action = FailureDiagnosisAction(
                    failure_type=parsed.get("failure_type", "infinite_loop"),
                    failure_step=int(parsed.get("failure_step", 1)),
                    root_cause=parsed.get("root_cause", ""),
                    what_agent_should_have_done=parsed.get("what_agent_should_have_done", ""),
                    severity=parsed.get("severity", "high"),
                    estimated_waste_usd=float(parsed.get("estimated_waste_usd", 0.0)),
                    confidence=float(parsed.get("confidence", 0.7)),
                )

                observation, reward, done, _info = env.step(action)
                reward_val = reward.total_score
                rewards.append(reward_val)

                log_step(
                    step=step,
                    action=action.failure_type,
                    reward=reward_val,
                    done=done,
                    error=None,
                )

                if done:
                    final_score = reward_val
                    success = reward_val >= 0.5
                    break

            except json.JSONDecodeError as exc:
                error = f"json_error:{str(exc)[:40]}"
                rewards.append(0.0)
                log_step(step=step, action="parse_error", reward=0.0, done=True, error=error)
                break
            except Exception as exc:
                error = str(exc)[:60]
                rewards.append(0.0)
                log_step(step=step, action="error", reward=0.0, done=True, error=error)
                break

    except Exception as exc:
        print(f"[ERROR] {exc}", flush=True)
        rewards = [0.0]
        final_score = 0.0

    log_end(success=success, steps=len(rewards), score=final_score, rewards=rewards)
    return final_score


def main() -> None:
    """Run all tasks and print average score."""
    tasks = [
        "trace_classification",
        "root_cause_analysis",
        "full_incident_report",
    ]

    print("=" * 60, flush=True)
    print("AI Agent Failure Detective - Baseline Evaluation", flush=True)
    print("=" * 60, flush=True)

    all_scores: List[float] = []
    for task in tasks:
        print(f"\n--- Task: {task} ---", flush=True)
        score = run_task(task)
        all_scores.append(score)
        print(f"--- Score: {score:.3f} ---\n", flush=True)

    avg = sum(all_scores) / len(all_scores)
    print("=" * 60, flush=True)
    print(f"AVERAGE SCORE: {avg:.3f}", flush=True)
    print("=" * 60, flush=True)


if __name__ == "__main__":
    main()
