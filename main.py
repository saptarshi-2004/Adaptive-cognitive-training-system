from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import time
import uuid
import random
import os
import textwrap
import threading

from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from tasks import get_task
from cps import PerformanceTracker, calculate_cps
from rl_engine import QLearningEngine, Q_table, apply_action, choose_action, get_state, update_q_table
from visualization import (
    plot_accuracy_vs_time,
    plot_cps_trend,
    plot_difficulty_trend,
    plot_emotion_distribution,
)
from llm_service import generate_llm_comparison, generate_llm_report

from database import (
    get_user,
    save_session,
    save_trial,
    get_trials,
    save_user,
    list_users,
    list_sessions,
    get_session,
)
from datetime import datetime


app = FastAPI(title="Adaptive Cognitive Training Backend", version="0.1.0")

# Dev CORS: allow the frontend to call this API from the browser.
# NOTE: Keep permissive for development; tighten origins for production deployments.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
)

# Shared time budget used for CPS speed_score. Keep simple and task-agnostic.
MAX_TIME_MS_DEFAULT = 1000

_LLM_FALLBACK = {
    "summary": "LLM unavailable",
    "recommendations": "Continue regular sessions",
}

# In-memory cache for best-effort background LLM generation.
# Keyed by session_id + mode + compare flag.
_llm_cache_lock = threading.Lock()
_llm_cache: Dict[Tuple[str, str, bool], Dict[str, Any]] = {}


def _cache_key(session_id: str, mode: str, compare: bool) -> Tuple[str, str, bool]:
    return (str(session_id or "").strip(), str(mode or "").strip().lower() or "therapist", bool(compare))


def _start_llm_job_if_needed(
    *,
    session_id: str,
    mode: str,
    compare: bool,
    data: Dict[str, Any],
    comparison_prompt: str,
) -> None:
    key = _cache_key(session_id, mode, compare)
    with _llm_cache_lock:
        existing = _llm_cache.get(key)
        if existing and existing.get("status") in {"running", "done"}:
            return
        _llm_cache[key] = {
            "status": "running",
            "started_at": time.time(),
            "llm_output": None,
            "comparison_summary": "",
            "error": "",
        }

    def _run() -> None:
        try:
            llm_output = generate_llm_report(data, mode=mode)
        except Exception as e:
            print("LLM FAILED:", e)
            llm_output = dict(_LLM_FALLBACK)
        comparison_summary = ""
        if compare and comparison_prompt:
            try:
                comparison_summary = str(generate_llm_comparison(comparison_prompt) or "")
            except Exception as e:
                print("LLM COMPARISON FAILED:", e)
                comparison_summary = ""
        with _llm_cache_lock:
            _llm_cache[key] = {
                "status": "done",
                "started_at": _llm_cache.get(key, {}).get("started_at", time.time()),
                "finished_at": time.time(),
                "llm_output": llm_output if isinstance(llm_output, dict) else dict(_LLM_FALLBACK),
                "comparison_summary": comparison_summary,
                "error": "",
            }

    t = threading.Thread(target=_run, name=f"llm_report:{session_id}", daemon=True)
    t.start()


class CreateSessionResponse(BaseModel):
    session_id: str


class CreateSessionRequest(BaseModel):
    user_id: Optional[str] = None


class EndSessionRequest(BaseModel):
    session_id: str


class CreateUserRequest(BaseModel):
    name: str
    condition: str


class CreateUserResponse(BaseModel):
    user_id: str
@app.get("/users")
def read_users(limit: int = 200) -> Dict[str, Any]:
    """
    List users from Firestore.
    """
    try:
        users = list_users(limit=limit)
        # Ensure always-valid JSON response
        cleaned = []
        for u in users:
            cleaned.append(
                {
                    "user_id": str(u.get("id", "")),
                    "name": str(u.get("name", "")),
                    "condition": str(u.get("condition", "")),
                }
            )
        return {"users": cleaned}
    except Exception as e:
        print(f"[users][error] {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Failed to list users")


@app.get("/sessions")
def read_sessions(limit: int = 200, user_id: Optional[str] = None) -> Dict[str, Any]:
    """
    List sessions from Firestore (optionally filtered by user_id).
    """
    try:
        uid = user_id.strip() if isinstance(user_id, str) and user_id.strip() else None
        sessions = list_sessions(limit=limit, user_id=uid)
        cleaned = []
        for s in sessions:
            cleaned.append(
                {
                    "session_id": str(s.get("id", "")),
                    "user_id": str(s.get("user_id", "")) if s.get("user_id") is not None else None,
                    "created_at": str(s.get("created_at", "")),
                }
            )
        return {"sessions": cleaned}
    except Exception as e:
        print(f"[sessions][error] {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Failed to list sessions")


class NextTrialRequest(BaseModel):
    session_id: str
    game_type: Optional[str] = None


class NextTrialResponse(BaseModel):
    session_id: str
    trial_id: str
    difficulty: int
    question: str
    game_type: Optional[str] = None
    sequence: Optional[List[str]] = None
    stimulus: Optional[str] = None
    cells: Optional[List[Dict[str, Any]]] = None


class SubmitResultRequest(BaseModel):
    session_id: str
    trial_id: str
    answer: Any = None
    reaction_time_ms: int = Field(..., ge=0)


class SubmitResultResponse(BaseModel):
    session_id: str
    trial_id: str
    difficulty: int
    new_difficulty: int
    is_correct: bool
    cps: float
    emotion: str
    tracker_summary: Dict[str, float]


class StatsResponse(BaseModel):
    session_id: str
    n: int
    tracker_summary: Dict[str, float]
    recent: List[Dict[str, Any]]


@dataclass
class SessionState:
    session_id: str
    rng: random.Random
    q_table: Q_table
    rl: QLearningEngine
    tracker: PerformanceTracker = field(default_factory=lambda: PerformanceTracker(window=30))
    history: List[Dict[str, Any]] = field(default_factory=list)
    pending_trials: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    last_difficulty: int = 1
    last_cps: float = 0.0
    cps_history: List[float] = field(default_factory=list)
    difficulty_history: List[int] = field(default_factory=list)
    emotion_history: List[str] = field(default_factory=list)
    accuracy_history: List[float] = field(default_factory=list)
    time_history: List[int] = field(default_factory=list)
    is_completed: bool = False


_sessions: Dict[str, SessionState] = {}

def _normalize_answer(value: Any) -> Tuple[str, List[str]]:
    """
    Normalize answer payloads to comparable lowercase string + tokens.
    Canonical separator is '-' for sequence-like values.
    """
    if value is None:
        return "", []

    if isinstance(value, dict):
        # Common frontend shape: { option: "triangle" }
        opt = value.get("option") if hasattr(value, "get") else None
        value = "" if opt is None else opt

    if isinstance(value, list):
        raw_parts = [str(x).strip().lower() for x in value if str(x).strip() != ""]
        normalized_tokens = [p for p in raw_parts if p]
        return "-".join(normalized_tokens), normalized_tokens

    text = str(value).strip().lower()
    if not text:
        return "", []

    # Remove common list wrappers and separators, then split consistently.
    cleaned = (
        text.replace("[", " ")
        .replace("]", " ")
        .replace("(", " ")
        .replace(")", " ")
        .replace(",", " ")
        .replace(";", " ")
        .replace("_", " ")
        .replace("-", " ")
    )
    tokens = [tok for tok in cleaned.split() if tok]
    return "-".join(tokens), tokens


def _evaluate_answer(game_type: str, expected_answer: Any, user_answer: Any) -> Tuple[bool, str, str]:
    expected_norm, expected_tokens = _normalize_answer(expected_answer)
    user_norm, user_tokens = _normalize_answer(user_answer)

    if game_type == "memory":
        # Memory compares full sequence strings (same canonical token join).
        expected = "-".join(expected_tokens) if expected_tokens else expected_norm
        received = "-".join(user_tokens) if user_tokens else user_norm
        return expected == received, expected, received

    if game_type == "reaction":
        # Reaction compares click/no-click actions.
        expected = "click" if expected_norm == "click" else "no-click"
        received = "click" if user_norm == "click" else "no-click"
        return expected == received, expected, received

    if game_type == "pattern":
        # Pattern compares selected option as string.
        expected = expected_norm
        received = user_norm
        return expected == received, expected, received

    # Backward-compatible generic compare for existing tasks.
    return expected_norm == user_norm, expected_norm, user_norm


def _get_session(session_id: str) -> SessionState:
    s = _sessions.get(session_id)
    if not s:
        # Rehydrate session after backend restart using Firestore.
        stored = get_session(session_id)
        if stored is None:
            raise HTTPException(status_code=404, detail="session_id not found")
        seed = int(time.time() * 1000) % (2**31 - 1)
        rng = random.Random(seed)
        q_table: Q_table = {}
        rl = QLearningEngine(
            q_table=q_table,
            rng=rng,
            alpha=0.1,
            gamma=0.9,
            min_difficulty=1,
            max_difficulty=10,
        )
        s = SessionState(session_id=session_id, rng=rng, q_table=q_table, rl=rl)
        _sessions[session_id] = s
    return s


@app.post("/session/create", response_model=CreateSessionResponse)
def create_session(
    req: Optional[CreateSessionRequest] = Body(default=None),
) -> CreateSessionResponse:
    try:
        session_id = str(uuid.uuid4())
        r = req if req is not None else CreateSessionRequest()
        user_id = r.user_id if (r.user_id is not None and str(r.user_id).strip() != "") else None

        print(f"[session/create] user_id={user_id} -> session_id={session_id}")

        save_session(
            session_id,
            {
                "created_at": str(datetime.now()),
                "user_id": user_id,
            },
        )
        seed = int(time.time() * 1000) % (2**31 - 1)
        rng = random.Random(seed)
        q_table: Q_table = {}
        rl = QLearningEngine(
            q_table=q_table,
            rng=rng,
            alpha=0.1,
            gamma=0.9,
            min_difficulty=1,
            max_difficulty=10,
        )
        _sessions[session_id] = SessionState(session_id=session_id, rng=rng, q_table=q_table, rl=rl)
        return CreateSessionResponse(session_id=session_id)
    except HTTPException:
        raise
    except Exception as e:
        print(f"[session/create][error] {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Failed to create session")


@app.post("/user/create", response_model=CreateUserResponse)
def create_user(req: CreateUserRequest) -> CreateUserResponse:
    try:
        name = str(req.name).strip()
        condition = str(req.condition).strip()
        if not name:
            raise HTTPException(status_code=422, detail="name cannot be empty")
        if not condition:
            raise HTTPException(status_code=422, detail="condition cannot be empty")

        user_id = str(uuid.uuid4())
        print(f"[user/create] name={name!r} condition={condition!r} -> user_id={user_id}")

        save_user(user_id, {"name": name, "condition": condition})
        return CreateUserResponse(user_id=user_id)
    except HTTPException:
        raise
    except Exception as e:
        print(f"[user/create][error] {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Failed to create user")


@app.post("/session/end")
def end_session(req: EndSessionRequest) -> Dict[str, Any]:
    try:
        s = _get_session(req.session_id)
        s.is_completed = True
        s.pending_trials.clear()
        print(f"[session/end] session_id={s.session_id} status=completed")
        return {"session_id": s.session_id, "status": "completed"}
    except HTTPException:
        raise
    except Exception as e:
        print(f"[session/end][error] {type(e).__name__}: {e}")
        raise HTTPException(status_code=500, detail="Failed to end session")


@app.get("/user/{user_id}")
def read_user(user_id: str) -> Dict[str, Any]:
    user = get_user(user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="user_id not found")
    return user


@app.post("/trial/next", response_model=NextTrialResponse)
def next_trial(req: NextTrialRequest) -> NextTrialResponse:
    print("ENTER /trial/next")
    try:
        s = _get_session(req.session_id)
        difficulty = int(s.last_difficulty)
        requested_game_type = (req.game_type or "").strip().lower()

        colors = ["red", "green", "blue", "yellow"]
        shapes = ["circle", "square", "triangle"]

        sequence: Optional[List[str]] = None
        stimulus: Optional[str] = None
        cells: Optional[List[Dict[str, Any]]] = None

        if requested_game_type == "memory":
            length = min(12, 3 + max(1, int(difficulty)))
            sequence = [s.rng.choice(colors) for _ in range(length)]
            correct_answer = "-".join(sequence)
            question = "Memorize the color sequence"
            game_type = "memory"
        elif requested_game_type == "reaction":
            stimulus = s.rng.choice(["green", "red"])
            correct_answer = "click" if stimulus == "green" else "no-click"
            question = f"Reaction stimulus: {stimulus}"
            game_type = "reaction"
        elif requested_game_type == "pattern":
            base_shape = s.rng.choice(shapes)
            base_color = s.rng.choice(colors)
            odd_shape = s.rng.choice([x for x in shapes if x != base_shape])
            odd_color = s.rng.choice([x for x in colors if x != base_color])
            odd_id = s.rng.randrange(9)
            cells = []
            for i in range(9):
                if i == odd_id:
                    cells.append({"id": i, "shape": odd_shape, "color": odd_color})
                else:
                    cells.append({"id": i, "shape": base_shape, "color": base_color})
            correct_answer = str(odd_shape)
            question = "Find the odd one out (select the odd shape)"
            game_type = "pattern"
        else:
            # Preserve existing behavior for the original game.
            question, correct_answer = get_task(difficulty, rng=s.rng)
            q = str(question).lower()
            if "memorize this sequence" in q:
                game_type = "memory"
            elif "complete the pattern" in q:
                game_type = "pattern"
            else:
                game_type = "math"
        trial_id = str(uuid.uuid4())
        s.pending_trials[trial_id] = {
            "difficulty": int(difficulty),
            "question": str(question),
            "correct_answer": correct_answer,
            "game_type": game_type,
        }

        print(
            f"[trial/next] session_id={s.session_id} trial_id={trial_id} difficulty={difficulty} "
            f"question={str(question)[:80]!r}"
        )

        return NextTrialResponse(
            session_id=s.session_id,
            trial_id=trial_id,
            difficulty=int(difficulty),
            question=str(question),
            game_type=game_type,
            sequence=sequence,
            stimulus=stimulus,
            cells=cells,
        )
    except HTTPException as e:
        print("ERROR:", e)
        # Safe fallback response even for invalid/unknown sessions.
        trial_id = str(uuid.uuid4())
        return NextTrialResponse(
            session_id=str(getattr(req, "session_id", "") or ""),
            trial_id=trial_id,
            difficulty=1,
            question="Please start a new session and try again",
            game_type=(req.game_type or None),
        )
    except Exception as e:
        print("ERROR:", e)
        # Safe fallback response: keep API responsive even if session state is corrupted/unavailable.
        trial_id = str(uuid.uuid4())
        return NextTrialResponse(
            session_id=str(getattr(req, "session_id", "") or ""),
            trial_id=trial_id,
            difficulty=1,
            question="Please try again",
            game_type=(req.game_type or None),
        )
    finally:
        print("EXIT /trial/next")


@app.post("/trial/submit", response_model=SubmitResultResponse)
def submit_result(req: SubmitResultRequest) -> SubmitResultResponse:
    print("ENTER /trial/submit")
    try:
        s = _get_session(req.session_id)
        trial = s.pending_trials.pop(req.trial_id, None)
        if not trial:
            raise HTTPException(status_code=404, detail="trial_id not found or already submitted")

        difficulty = int(trial["difficulty"])

        correct_answer = trial["correct_answer"]
        user_answer = "" if req.answer is None else req.answer
        game_type = str(trial.get("game_type", "generic")).strip().lower() or "generic"
        print("------ DEBUG START ------")
        print("Game Type:", game_type)
        print("Expected Answer:", correct_answer, type(correct_answer))
        print("Received Answer:", user_answer, type(user_answer))
        print("-------------------------")
        is_correct, expected_norm_str, actual_norm_str = _evaluate_answer(
            game_type=game_type,
            expected_answer=correct_answer,
            user_answer=user_answer,
        )
        print(f"EXPECTED: {expected_norm_str}")
        print(f"RECEIVED: {actual_norm_str}")

        print(
            f"[trial/submit] session_id={s.session_id} trial_id={req.trial_id} "
            f"game_type={game_type} difficulty={difficulty} reaction_time_ms={req.reaction_time_ms} is_correct={is_correct} "
            f"expected_raw={correct_answer!r} actual_raw={user_answer!r} "
            f"expected_norm={expected_norm_str!r} actual_norm={actual_norm_str!r}"
        )

        # Simple CPS: accuracy is 1/0 per trial; time is reaction_time_ms.
        accuracy = 1.0 if is_correct else 0.0
        cps, emotion = calculate_cps(
            accuracy=accuracy,
            time_taken=float(req.reaction_time_ms),
            max_time=float(MAX_TIME_MS_DEFAULT),
        )

        # Reinforcement learning (Q-learning) update, per spec.
        state = get_state(difficulty, cps)
        action = choose_action(s.q_table, state, epsilon=0.2, rng=s.rng)
        new_difficulty = apply_action(
            difficulty,
            action,
            min_difficulty=s.rl.min_difficulty,
            max_difficulty=s.rl.max_difficulty,
        )
        next_state = get_state(new_difficulty, cps)
        update_q_table(
            s.q_table,
            state=state,
            action=action,
            reward=float(cps),
            next_state=next_state,
            alpha=s.rl.alpha,
            gamma=s.rl.gamma,
        )

        s.tracker.add(
            cps=cps,
            is_correct=is_correct,
            time_taken=int(req.reaction_time_ms),
            difficulty=difficulty,
        )

        s.last_cps = float(cps)
        s.last_difficulty = int(new_difficulty)

        # Per-session histories for visualization/analysis.
        s.cps_history.append(float(cps))
        s.difficulty_history.append(int(new_difficulty))
        s.emotion_history.append(str(emotion))
        s.accuracy_history.append(float(accuracy))
        s.time_history.append(int(req.reaction_time_ms))

        rec = {
            "created_at": str(datetime.now()),
            "difficulty": difficulty,
            "new_difficulty": int(new_difficulty),
            "question": str(trial.get("question", "")),
            "is_correct": bool(is_correct),
            "reaction_time_ms": int(req.reaction_time_ms),
            "cps": float(cps),
            "emotion": str(emotion),
            "trial_id": str(req.trial_id),
        }
        save_trial(req.session_id, rec)
        s.history.append(rec)

        return SubmitResultResponse(
            session_id=s.session_id,
            trial_id=str(req.trial_id),
            difficulty=difficulty,
            new_difficulty=int(new_difficulty),
            is_correct=bool(is_correct),
            cps=float(cps),
            emotion=str(emotion),
            tracker_summary=s.tracker.summary(),
        )
    except HTTPException as e:
        print("ERROR:", e)
        return SubmitResultResponse(
            session_id=str(getattr(req, "session_id", "") or ""),
            trial_id=str(getattr(req, "trial_id", "") or ""),
            difficulty=1,
            new_difficulty=1,
            is_correct=False,
            cps=0.0,
            emotion="neutral",
            tracker_summary={},
        )
    except Exception as e:
        print("ERROR:", e)
        # Safe fallback response (must match response_model) to avoid breaking frontend flows.
        return SubmitResultResponse(
            session_id=str(getattr(req, "session_id", "") or ""),
            trial_id=str(getattr(req, "trial_id", "") or ""),
            difficulty=1,
            new_difficulty=1,
            is_correct=False,
            cps=0.0,
            emotion="neutral",
            tracker_summary={},
        )
    finally:
        print("EXIT /trial/submit")


@app.get("/session/{session_id}/stats", response_model=StatsResponse)
def stats(session_id: str, limit: int = 25) -> StatsResponse:
    print("ENTER /session stats")
    try:
        lim = max(0, int(limit))
        trials = get_trials(session_id)
        # Prefer Firestore-backed trials so stats persist across server restarts.
        if trials:
            recent = trials[-lim:] if lim > 0 else []
            tracker = PerformanceTracker(window=30)
            for t in trials:
                tracker.add(
                    cps=float(t.get("cps", 0.0)),
                    is_correct=bool(t.get("is_correct", False)),
                    time_taken=int(t.get("reaction_time_ms", 0)),
                    difficulty=int(t.get("difficulty", 1)),
                )
            return StatsResponse(
                session_id=session_id,
                n=len(trials),
                tracker_summary=tracker.summary(),
                recent=recent,
            )

        # Fallback to in-memory state when Firestore has no trials.
        s = _get_session(session_id)
        recent_mem = s.history[-lim:] if lim > 0 else []
        return StatsResponse(
            session_id=s.session_id,
            n=len(s.history),
            tracker_summary=s.tracker.summary(),
            recent=recent_mem,
        )
    except HTTPException as e:
        print("ERROR:", e)
        return StatsResponse(session_id=str(session_id or ""), n=0, tracker_summary={}, recent=[])
    except Exception as e:
        print("ERROR:", e)
        # Safe fallback stats response.
        return StatsResponse(session_id=str(session_id or ""), n=0, tracker_summary={}, recent=[])
    finally:
        print("EXIT /session stats")


@app.get("/generate_report")
def generate_report(session_id: str, mode: str = "therapist", compare: bool = False) -> Dict[str, Any]:
    print("ENTER /generate_report")
    try:
        s = _sessions.get(session_id)
        trials = get_trials(session_id)
        if len(trials) > 0:
            cps_history: List[float] = []
            difficulty_history: List[int] = []
            emotion_history: List[str] = []
            accuracy_history: List[float] = []
            time_history: List[int] = []
            for t in trials:
                cps_history.append(float(t.get("cps", 0.0)))
                difficulty_history.append(int(t.get("new_difficulty", t.get("difficulty", 1))))
                emotion_history.append(str(t.get("emotion", "")))
                accuracy_history.append(1.0 if t.get("is_correct") else 0.0)
                time_history.append(int(t.get("reaction_time_ms", 0)))
        else:
            if s is None:
                # For frontend robustness, return empty report payload for unknown/empty session.
                cps_history = []
                difficulty_history = []
                emotion_history = []
                accuracy_history = []
                time_history = []
            else:
                cps_history = s.cps_history
                difficulty_history = s.difficulty_history
                emotion_history = s.emotion_history
                accuracy_history = s.accuracy_history
                time_history = s.time_history

        out_dir = os.path.join("reports", session_id)
        os.makedirs(out_dir, exist_ok=True)

        # Keep image report generation for offline artifacts.
        plot_cps_trend(cps_history, out_path=os.path.join(out_dir, "cps_trend.png"))
        plot_difficulty_trend(difficulty_history, out_path=os.path.join(out_dir, "difficulty_trend.png"))
        plot_emotion_distribution(emotion_history, out_path=os.path.join(out_dir, "emotion_distribution.png"))
        plot_accuracy_vs_time(accuracy_history, time_history, out_path=os.path.join(out_dir, "accuracy_vs_time.png"))

        n = len(cps_history)
        avg_cps = (sum(cps_history) / n) if n > 0 else 0.0
        avg_acc = (sum(accuracy_history) / n) if n > 0 else 0.0

        # Normalize mode strictly.
        normalized_mode = (mode or "therapist").strip().lower() or "therapist"
        if normalized_mode not in {"therapist", "child"}:
            normalized_mode = "therapist"

        avg_rt = (sum(time_history) / len(time_history)) if len(time_history) > 0 else 0.0
        emotion_counts: Dict[str, int] = {}
        for em in emotion_history:
            key = str(em) if str(em).strip() else "neutral"
            emotion_counts[key] = emotion_counts.get(key, 0) + 1
        dominant_emotion = max(emotion_counts, key=emotion_counts.get) if emotion_counts else ""

        data = {
            "condition": "",
            "avg_cps": float(avg_cps),
            "accuracy": float(avg_acc),
            "reaction_time": float(avg_rt),
            "cps_trend": list(cps_history),
            "difficulty_trend": list(difficulty_history),
            "emotion": dominant_emotion or None,
        }

        # Compute compare deltas without involving LLM (fast, deterministic).
        comparison_summary = ""
        cps_difference = 0.0
        accuracy_difference = 0.0
        comparison_prompt = ""
        if compare:
            try:
                sess_doc = get_session(session_id) or {}
                user_id = sess_doc.get("user_id")
                user_id = str(user_id).strip() if user_id is not None else ""

                def _parse_created_at(v: Any) -> datetime:
                    try:
                        return datetime.fromisoformat(str(v))
                    except Exception:
                        return datetime.min

                if user_id:
                    all_sessions = list_sessions(limit=200, user_id=user_id)
                    all_sessions.sort(key=lambda x: _parse_created_at(x.get("created_at")), reverse=True)

                    ordered_ids = [str(x.get("id", "") or "") for x in all_sessions if str(x.get("id", "") or "").strip()]
                    if session_id in ordered_ids:
                        idx = ordered_ids.index(session_id)
                        prev_id = ordered_ids[idx + 1] if idx + 1 < len(ordered_ids) else ""
                    else:
                        prev_id = ordered_ids[1] if len(ordered_ids) >= 2 else ""

                    def _session_avgs(sid: str) -> Tuple[float, float]:
                        if not sid:
                            return 0.0, 0.0
                        ts = get_trials(sid)
                        if not ts:
                            return 0.0, 0.0
                        cps_vals = [float(t.get("cps", 0.0)) for t in ts]
                        acc_vals = [1.0 if t.get("is_correct") else 0.0 for t in ts]
                        n_local = len(ts)
                        return (sum(cps_vals) / n_local), (sum(acc_vals) / n_local)

                    prev_avg_cps, prev_avg_acc = _session_avgs(prev_id)
                    cps_difference = float(avg_cps) - float(prev_avg_cps)
                    accuracy_difference = float(avg_acc) - float(prev_avg_acc)

                    comparison_prompt = (
                        "Compare two sessions and identify improvement, decline, or stability.\n\n"
                        f"Current session ({session_id}): avg_cps={float(avg_cps):.3f}, accuracy={float(avg_acc):.3f}\n"
                        f"Previous session ({prev_id or 'N/A'}): avg_cps={float(prev_avg_cps):.3f}, accuracy={float(prev_avg_acc):.3f}\n"
                        f"Differences (current - previous): cps_difference={float(cps_difference):.3f}, "
                        f"accuracy_difference={float(accuracy_difference):.3f}\n\n"
                        "Return a short comparison summary in 2-4 sentences."
                    )
            except Exception as e:
                print("ERROR:", e)
                comparison_prompt = ""

        # NEVER block API response on LLM: use cache if ready, otherwise enqueue background job and return fallback.
        key = _cache_key(session_id, normalized_mode, compare)
        with _llm_cache_lock:
            cached = _llm_cache.get(key) or {}
        if cached.get("status") == "done" and isinstance(cached.get("llm_output"), dict):
            llm_output = cached.get("llm_output") or dict(_LLM_FALLBACK)
            if compare:
                comparison_summary = str(cached.get("comparison_summary", "") or "")
            llm_status = "ready"
        else:
            _start_llm_job_if_needed(
                session_id=session_id,
                mode=normalized_mode,
                compare=compare,
                data=data,
                comparison_prompt=comparison_prompt,
            )
            llm_output = dict(_LLM_FALLBACK)
            llm_status = "pending"

        return {
            "session_id": session_id,
            "samples": n,
            "avg_cps": float(avg_cps),
            "accuracy": float(avg_acc),
            "cps_history": cps_history,
            "accuracy_history": accuracy_history,
            "difficulty_history": difficulty_history,
            "emotion_history": emotion_history,
            "summary": str(llm_output.get("summary", "")),
            "recommendations": str(llm_output.get("recommendations", "")),
            **(
                {
                    "comparison_summary": str(comparison_summary),
                    "cps_difference": float(cps_difference),
                    "accuracy_difference": float(accuracy_difference),
                }
                if compare
                else {}
            ),
            "llm_status": llm_status,
            "message": "Report generated successfully",
            "output_dir": out_dir,
        }
    except Exception as e:
        print("ERROR:", e)
        # Safe fallback report response (never crash/hang the API).
        return {
            "session_id": str(session_id or ""),
            "samples": 0,
            "avg_cps": 0.0,
            "accuracy": 0.0,
            "cps_history": [],
            "accuracy_history": [],
            "difficulty_history": [],
            "emotion_history": [],
            "summary": _LLM_FALLBACK["summary"],
            "recommendations": _LLM_FALLBACK["recommendations"],
            "llm_status": "unavailable",
            "message": "Report generated successfully",
            "output_dir": os.path.join("reports", str(session_id or "")),
        }
    finally:
        print("EXIT /generate_report")


@app.get("/download_report/{session_id}")
def download_report(session_id: str, mode: str = "therapist") -> FileResponse:
    try:
        trials = get_trials(session_id)
        s = _sessions.get(session_id)
        if len(trials) == 0 and s is None:
            raise HTTPException(status_code=404, detail="session_id not found")

        # Child Info (best-effort)
        condition = "—"
        try:
            sess_doc = get_session(session_id) or {}
            user_id = sess_doc.get("user_id")
            user_id = str(user_id).strip() if user_id is not None else ""
            if user_id:
                user_doc = get_user(user_id) or {}
                cond = str(user_doc.get("condition", "") or "").strip()
                condition = cond if cond else "—"
        except Exception as e:
            print("ERROR:", e)
            condition = "—"

        # 1) Fetch session stats (fast, deterministic)
        if len(trials) > 0:
            cps_history: List[float] = []
            difficulty_history: List[int] = []
            accuracy_history: List[float] = []
            time_history: List[int] = []
            for t in trials:
                cps_history.append(float(t.get("cps", 0.0)))
                difficulty_history.append(int(t.get("new_difficulty", t.get("difficulty", 1))))
                accuracy_history.append(1.0 if t.get("is_correct") else 0.0)
                time_history.append(int(t.get("reaction_time_ms", 0)))
        else:
            cps_history = list(s.cps_history)
            difficulty_history = list(s.difficulty_history)
            accuracy_history = list(s.accuracy_history)
            time_history = list(s.time_history)

        n = len(cps_history)
        avg_cps = (sum(cps_history) / n) if n > 0 else 0.0
        avg_acc = (sum(accuracy_history) / n) if n > 0 else 0.0
        avg_rt = (sum(time_history) / len(time_history)) if len(time_history) > 0 else 0.0
        rt_label = f"{avg_rt:.0f} ms" if avg_rt > 0 else "—"

        # 2) Call LLM (therapist) with safe fallback
        data = {
            "condition": condition if condition != "—" else "",
            "avg_cps": float(avg_cps),
            "accuracy": float(avg_acc),
            "reaction_time": float(avg_rt),
            "cps_trend": list(cps_history),
            "difficulty_trend": list(difficulty_history),
        }

        try:
            llm_output = generate_llm_report(data, mode="therapist")
        except Exception as e:
            print("LLM FAILED:", e)
            llm_output = dict(_LLM_FALLBACK)

        clinical_summary = str((llm_output or {}).get("summary", "") or "").strip() or _LLM_FALLBACK["summary"]
        recommendations = (
            str((llm_output or {}).get("recommendations", "") or "").strip() or _LLM_FALLBACK["recommendations"]
        )

        # Cognitive interpretation (deterministic) so the PDF always has this section.
        def _trend_direction(xs: List[float]) -> str:
            if len(xs) < 2:
                return "stable"
            return "improving" if xs[-1] > xs[0] else "declining" if xs[-1] < xs[0] else "stable"

        cps_dir = _trend_direction([float(x) for x in cps_history])
        acc_dir = _trend_direction([float(x) for x in accuracy_history])
        diff_dir = _trend_direction([float(x) for x in difficulty_history])
        cognitive_interpretation = (
            f"Engagement appears {cps_dir}. Response consistency is {acc_dir}. "
            f"Adaptive scaling indicates difficulty progression is {diff_dir}. "
            f"Average reaction time is {rt_label}."
        )

        def generate_chart(data: List[float], title: str, filename: str, ylabel: str) -> None:
            # Matplotlib chart export (PNG) for embedding into the PDF.
            xs = list(range(1, len(data) + 1))
            plt.figure(figsize=(8, 3.5))
            if len(xs) > 0:
                plt.plot(xs, data, linewidth=2)
            plt.title(title)
            plt.xlabel("Trials")
            plt.ylabel(ylabel)
            plt.grid(True, alpha=0.25)
            plt.tight_layout()
            plt.savefig(filename, dpi=160)
            plt.close()

        # 3) Generate charts before PDF creation
        out_dir = os.path.join("reports", session_id)
        os.makedirs(out_dir, exist_ok=True)
        cps_png = os.path.join(out_dir, "cps.png")
        accuracy_png = os.path.join(out_dir, "accuracy.png")
        difficulty_png = os.path.join(out_dir, "difficulty.png")

        generate_chart([float(x) for x in cps_history], "CPS Trend", cps_png, "CPS")
        generate_chart([float(x) for x in accuracy_history], "Accuracy Trend", accuracy_png, "Accuracy")
        generate_chart([float(x) for x in difficulty_history], "Difficulty Progression", difficulty_png, "Difficulty")

        pdf_path = os.path.join(out_dir, "report.pdf")

        # 4) Generate PDF with charts embedded (ReportLab)
        styles = getSampleStyleSheet()
        style_title = styles["Title"]
        style_h = styles["Heading2"]
        style_body = styles["BodyText"]
        style_body.leading = 14

        doc = SimpleDocTemplate(pdf_path, pagesize=letter, rightMargin=54, leftMargin=54, topMargin=54, bottomMargin=54)
        story: List[Any] = []

        # Keep existing text content; only extend by inserting "3. Performance Charts" with images.
        story.append(Paragraph("NeuroGrowth AI Cognitive Report", style_title))
        story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("1. Child Info", style_h))
        story.append(Paragraph(f"- Condition: {condition}", style_body))
        story.append(Paragraph(f"- Session ID: {session_id}", style_body))
        story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("2. Performance Metrics", style_h))
        story.append(Paragraph(f"- CPS (avg): {avg_cps:.2f}", style_body))
        story.append(Paragraph(f"- Accuracy (avg): {avg_acc * 100:.1f}%", style_body))
        story.append(Paragraph(f"- Reaction Time (avg): {rt_label}", style_body))
        story.append(Spacer(1, 0.25 * inch))

        story.append(Paragraph("3. Performance Charts", style_h))
        story.append(Spacer(1, 0.1 * inch))
        story.append(RLImage(cps_png, width=400, height=200))
        story.append(Spacer(1, 0.15 * inch))
        story.append(RLImage(accuracy_png, width=400, height=200))
        story.append(Spacer(1, 0.15 * inch))
        story.append(RLImage(difficulty_png, width=400, height=200))
        story.append(Spacer(1, 0.25 * inch))

        story.append(Paragraph("4. AI Cognitive Assessment", style_h))
        story.append(Spacer(1, 0.1 * inch))
        story.append(Paragraph("Clinical Summary", styles["Heading3"]))
        story.append(Paragraph(textwrap.fill(clinical_summary, width=96), style_body))
        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("Cognitive Interpretation", styles["Heading3"]))
        story.append(Paragraph(textwrap.fill(cognitive_interpretation, width=96), style_body))
        story.append(Spacer(1, 0.15 * inch))
        story.append(Paragraph("Recommendations", styles["Heading3"]))
        story.append(Paragraph(textwrap.fill(recommendations, width=96), style_body))

        doc.build(story)

        # 6) Cleanup: delete temp images
        for p in (cps_png, accuracy_png, difficulty_png):
            try:
                os.remove(p)
            except Exception:
                pass

        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename="report.pdf",
        )
    finally:
        print("EXIT /download_report")
