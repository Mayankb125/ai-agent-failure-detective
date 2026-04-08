---
title: AI Agent Failure Detective
emoji: 🔎
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
license: other
pinned: false
---

# AI Agent Failure Detective

Meta PyTorch OpenEnv Hackathon submission project.

This environment trains AI systems to diagnose failures in other AI agents by
reading execution traces and identifying what went wrong.

## Why this project matters

Production AI agents can fail silently. That leads to:
- wasted tokens and money,
- delayed incident response,
- manual debugging burden on engineers.

This project provides a training environment where diagnosis quality can be
measured with a repeatable scoring system.

## What this environment does

Given a failed trace, the diagnosing agent must output:
- failure type,
- first failure step,
- root cause,
- better corrective action.

## Task levels

| Task | Difficulty | Goal |
|---|---|---|
| trace_classification | Easy | Identify failure type and failure step |
| root_cause_analysis | Medium | Explain complex chain of failure |
| full_incident_report | Hard | Produce detailed production incident report |

## Project structure

- models.py: Pydantic schemas for observations, actions, rewards, and state.
- data/: Curated easy, medium, and hard failure traces.
- grader.py: Scoring logic and feedback generation.
- environment.py: reset, step, and state environment behavior.
- server/app.py: FastAPI endpoints for health/reset/step/state.
- inference.py: Baseline runner script used by judges.
- openenv.yaml: OpenEnv metadata and task configuration.
- Dockerfile: Container runtime for Hugging Face Spaces.

## Local setup

1. Create and activate a virtual environment.
2. Install requirements:

```bash
pip install -r requirements.txt
```

3. Run API server:

```bash
uvicorn server.app:app --host 0.0.0.0 --port 7860
```

4. Test health endpoint:

```bash
curl http://localhost:7860/health
```

## Run baseline inference

Make sure HF_TOKEN and related env vars are configured, then run:

```bash
python inference.py
```

Expected logging format includes:
- [START]
- [STEP]
- [END]

## Deployment target

This project is designed for Docker deployment on Hugging Face Spaces.
Use the Dockerfile and openenv.yaml in this repository.

## License

Proprietary. No use, copying, modification, distribution, or deployment is
allowed without prior written permission from the copyright owner.

## Team

- Mayank Bansal (Lead)
- Aditya Tak
- Harshit Bhatt
