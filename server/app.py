"""FastAPI server for the AI Agent Failure Detective environment.

This app exposes HTTP endpoints used by validators, judges, and local testing.
"""

import os
from typing import Any

from fastapi import FastAPI, HTTPException

from environment import AgentFailureDetectiveEnvironment
from models import DiagnosisState, FailureDiagnosisAction, FailureTraceObservation

# Create the web application object.
app = FastAPI(
    title="AI Agent Failure Detective",
    description=(
        "OpenEnv environment that trains AI agents to diagnose "
        "failures in other AI agent execution traces."
    ),
    version="1.0.0",
)

# Read runtime config from environment variables.
TASK_NAME = os.getenv("TASK_NAME", "trace_classification")
MAX_STEPS = int(os.getenv("MAX_STEPS", "8"))

# Create one environment instance used by API calls.
env = AgentFailureDetectiveEnvironment(task_name=TASK_NAME, max_steps=MAX_STEPS)


@app.get("/health")
def health() -> dict:
    """Simple health endpoint used by validators and deployment checks."""
    return {
        "status": "healthy",
        "environment": "ai-agent-failure-detective",
        "version": "1.0.0",
        "task": TASK_NAME,
    }


@app.get("/metadata")
def metadata() -> dict:
    """Return environment metadata for OpenEnv discovery checks."""
    return {
        "name": "ai-agent-failure-detective",
        "description": "Train AI to diagnose failures in other AI agents",
        "version": "1.0.0",
        "task": TASK_NAME,
    }


@app.get("/schema")
def schema() -> dict:
    """Return Pydantic JSON schemas for action, observation, and state payloads."""
    return {
        "action": FailureDiagnosisAction.model_json_schema(),
        "observation": FailureTraceObservation.model_json_schema(),
        "state": DiagnosisState.model_json_schema(),
    }


@app.post("/mcp")
def mcp(payload: dict[str, Any]) -> dict:
    """Minimal JSON-RPC endpoint for OpenEnv MCP reachability checks."""
    request_id = payload.get("id")
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": -32601,
            "message": "Method not implemented in this environment",
        },
    }


@app.post("/reset")
def reset() -> dict:
    """Start a new episode and return the trace observation to diagnose."""
    try:
        observation = env.reset()
        return {"observation": observation.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/step")
def step(action: FailureDiagnosisAction) -> dict:
    """Submit a diagnosis action and receive reward/feedback."""
    try:
        observation, reward, done, info = env.step(action)
        return {
            "observation": observation.model_dump(),
            "reward": reward.model_dump(),
            "done": done,
            "info": info,
        }
    except RuntimeError as exc:
        # RuntimeError is expected for invalid episode flow (e.g., step after done).
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/state")
def state() -> dict:
    """Return current environment state snapshot."""
    try:
        return {"state": env.state.model_dump()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/")
def root() -> dict:
    """Root metadata endpoint for quick discovery."""
    return {
        "name": "AI Agent Failure Detective",
        "description": "Train AI to diagnose failures in other AI agents",
        "endpoints": ["/health", "/reset", "/step", "/state"],
        "current_task": TASK_NAME,
    }


def main() -> None:
    """Run the FastAPI app for local and scripted entrypoint execution."""
    import uvicorn

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
