# Adaptive Cognitive Training Backend (Python)

Modular backend scaffold for an adaptive cognitive training system:

- `tasks.py`: task registry + trial generation + response scoring
- `cps.py`: Cognitive Performance Score (CPS) + rolling performance tracker
- `rl_engine.py`: lightweight contextual bandit policy to pick next task/difficulty
- `main.py`: FastAPI service exposing session/trial endpoints
- `visualization.py`: offline plotting helpers for session histories

## Setup

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn main:app --reload
```

## API flow (minimal)

1. Create a session: `POST /session/create`
2. Get next trial: `POST /trial/next` with `{ "session_id": "..." }`
3. Submit result: `POST /trial/submit` with `{ "session_id": "...", "trial_id": "...", "answer": ..., "reaction_time_ms": 812 }`
4. View stats: `GET /session/{session_id}/stats`

