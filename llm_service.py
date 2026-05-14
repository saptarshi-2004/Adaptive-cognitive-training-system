from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import requests


OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma:7b"
# HARD TIMEOUT (CRITICAL): never allow LLM HTTP calls to block indefinitely.
OLLAMA_TIMEOUT_S = 8


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


def _first_last(values: Any) -> Tuple[Optional[float], Optional[float]]:
    if not isinstance(values, list) or len(values) == 0:
        return None, None
    first = _safe_float(values[0], default=float("nan"))
    last = _safe_float(values[-1], default=float("nan"))
    if not math.isfinite(first) or not math.isfinite(last):
        return None, None
    return first, last


def _trend_label(values: Any) -> str:
    first, last = _first_last(values)
    if first is None or last is None:
        return "unknown"
    if last > first + 1e-9:
        return "improving"
    if last < first - 1e-9:
        return "declining"
    return "stable"


def _fallback_report(data: Dict[str, Any], mode: str) -> Dict[str, str]:
    # Fixed fallback copy (per requirement) to guarantee robust behavior when LLM is unavailable.
    return {
        "summary": "Performance shows moderate improvement with stable engagement.",
        "recommendations": "Continue regular practice and gradually increase difficulty.",
    }


def build_prompt(data: Dict[str, Any], mode: str) -> str:
    m = (mode or "therapist").strip().lower() or "therapist"
    d = data if isinstance(data, dict) else {}

    condition = str(d.get("condition", "") or "").strip()
    cps = _safe_float(d.get("avg_cps", 0.0))
    acc = _safe_float(d.get("accuracy", 0.0))
    rt = _safe_float(d.get("reaction_time", 0.0))

    acc_pct = max(0.0, min(1.0, acc)) * 100.0
    rt_label = f"{rt:.0f} ms" if rt > 0 else "—"
    condition_line = f"Condition: {condition}" if condition else "Condition: —"

    if m == "child":
        return (
            f"{condition_line}\n"
            f"CPS: {cps:.2f}\n"
            f"Accuracy: {acc_pct:.0f}%\n"
            f"Reaction Time: {rt_label}\n\n"
            "Explain the performance in a simple, friendly and encouraging way for a child.\n"
            "Focus on positivity and motivation.\n"
            "Generate summary and recommendations."
        )

    return (
        f"{condition_line}\n"
        f"CPS: {cps:.2f}\n"
        f"Accuracy: {acc_pct:.0f}%\n"
        f"Reaction Time: {rt_label}\n\n"
        "Generate summary and recommendations."
    )


def generate_llm_report(data: Dict[str, Any], mode: str = "therapist") -> Dict[str, str]:
    """
    Generate a session report using a local Ollama LLM.

    Input `data` should contain:
      - condition
      - avg_cps
      - accuracy
      - reaction_time
      - cps_trend
      - difficulty_trend
      - emotion (optional)

    Returns:
      { "summary": "...", "recommendations": "..." }
    """
    try:
        prompt = build_prompt(data, mode)
        print("LLM PROMPT:", prompt[:200])

        response = requests.post(
            OLLAMA_GENERATE_URL,
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False},
            headers={"Content-Type": "application/json"},
            timeout=OLLAMA_TIMEOUT_S,
        )

        if response.status_code != 200:
            raise Exception(f"LLM failed: {response.text}")

        result = response.json()
        text_output = result.get("response", "")

        return {"summary": text_output, "recommendations": text_output}
    except Exception as e:
        print("LLM ERROR:", e)
        return _fallback_report(data if isinstance(data, dict) else {}, mode=mode)


def generate_llm_comparison(prompt: str) -> str:
    """
    Generate a short comparison summary between two sessions.
    Always returns a string; never raises.
    """
    try:
        safe_prompt = str(prompt or "").strip()
        if not safe_prompt:
            return "Comparison unavailable. Continue regular practice and gradually increase difficulty."
        response = requests.post(
            OLLAMA_GENERATE_URL,
            json={"model": OLLAMA_MODEL, "prompt": safe_prompt, "stream": False},
            headers={"Content-Type": "application/json"},
            timeout=OLLAMA_TIMEOUT_S,
        )
        if response.status_code != 200:
            raise Exception(f"LLM failed: {response.text}")
        result = response.json()
        out = str(result.get("response", "") or "").strip()
        return out or "Comparison unavailable. Continue regular practice and gradually increase difficulty."
    except Exception:
        return "Comparison unavailable. Continue regular practice and gradually increase difficulty."

