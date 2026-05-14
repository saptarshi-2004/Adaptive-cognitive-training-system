from __future__ import annotations

from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

from collections import deque


def calculate_cps(accuracy: float, time_taken: float, max_time: float) -> tuple[float, str]:
    """
    Calculate CPS for an adaptive cognitive training step.

    Steps (per spec):
    - speed_score = max(0, 1 - (time_taken / max_time))
    - emotion:
        accuracy > 0.8  -> "happy"       (emotion_score = 1)
        accuracy > 0.5  -> "neutral"     (emotion_score = 0)
        else            -> "frustrated"  (emotion_score = -1)
    - CPS = 0.5 * accuracy + 0.3 * speed_score + 0.2 * emotion_score

    Returns:
    - cps (float)
    - emotion (string)
    """

    acc = float(accuracy)
    t = float(time_taken)
    mt = float(max_time)

    if mt <= 0:
        raise ValueError("max_time must be > 0")

    speed_score = max(0.0, 1.0 - (t / mt))

    if acc > 0.8:
        emotion = "happy"
        emotion_score = 1.0
    elif acc > 0.5:
        emotion = "neutral"
        emotion_score = 0.0
    else:
        emotion = "frustrated"
        emotion_score = -1.0

    cps = 0.5 * acc + 0.3 * float(speed_score) + 0.2 * float(emotion_score)
    cps = max(0.0, min(1.0, float(cps)))
    return float(cps), emotion


@dataclass
class PerformanceTracker:
    """
    Maintains recent performance statistics for an adaptive session.
    """

    window: int = 30
    history: Deque[Tuple[float, bool, int, int]] = field(default_factory=deque)  # (cps, correct, time_taken, difficulty)

    def add(self, *, cps: float, is_correct: bool, time_taken: int, difficulty: int) -> None:
        self.history.append((float(cps), bool(is_correct), int(time_taken), int(difficulty)))
        while len(self.history) > self.window:
            self.history.popleft()

    def summary(self) -> Dict[str, float]:
        if not self.history:
            return {
                "n": 0.0,
                "cps_mean": 0.0,
                "acc_mean": 0.0,
                "time_mean": 0.0,
                "difficulty_mean": 0.0,
            }
        n = len(self.history)
        cps_mean = sum(x[0] for x in self.history) / n
        acc_mean = sum(1.0 if x[1] else 0.0 for x in self.history) / n
        time_mean = sum(float(x[2]) for x in self.history) / n
        diff_mean = sum(float(x[3]) for x in self.history) / n
        return {
            "n": float(n),
            "cps_mean": float(round(cps_mean, 4)),
            "acc_mean": float(round(acc_mean, 4)),
            "time_mean": float(round(time_mean, 2)),
            "difficulty_mean": float(round(diff_mean, 4)),
        }

