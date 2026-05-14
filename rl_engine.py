from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import random


# State: (difficulty_level, cps_bucket)
State = Tuple[int, str]

# Actions:
# 0 = decrease difficulty
# 1 = same
# 2 = increase difficulty
Action = int

# Dictionary Q-table:
# Q_table[state][action] = value
Q_table = Dict[State, Dict[Action, float]]


def _cps_bucket(cps: float) -> str:
    """
    CPS buckets:
    - low < 0.4
    - medium < 0.75
    - high >= 0.75
    """

    c = float(cps)
    if c < 0.4:
        return "low"
    if c < 0.75:
        return "medium"
    return "high"


def get_state(difficulty: int, cps: float) -> State:
    """
    Build a discrete state tuple.
    """

    return int(difficulty), _cps_bucket(cps)


def _ensure_state(Q: Q_table, state: State) -> None:
    if state not in Q:
        Q[state] = {0: 0.0, 1: 0.0, 2: 0.0}


def choose_action(Q: Q_table, state: State, epsilon: float = 0.2, rng: random.Random | None = None) -> Action:
    """
    Epsilon-greedy action selection.
    """

    _ensure_state(Q, state)
    r = rng or random

    if r.random() < float(epsilon):
        return r.choice([0, 1, 2])

    q_s = Q[state]
    max_q = max(q_s.values())
    best_actions = [a for a, v in q_s.items() if v == max_q]
    return r.choice(best_actions)


def update_q_table(
    Q: Q_table,
    state: State,
    action: Action,
    reward: float,
    next_state: State,
    *,
    alpha: float = 0.1,
    gamma: float = 0.9,
) -> None:
    """
    Q-learning update:
    Q[s,a] = Q[s,a] + alpha * (reward + gamma * max_a' Q[s',a'] - Q[s,a])
    """

    _ensure_state(Q, state)
    _ensure_state(Q, next_state)

    q_sa = float(Q[state][int(action)])
    best_next = max(Q[next_state].values())
    td_target = float(reward) + float(gamma) * float(best_next)
    Q[state][int(action)] = q_sa + float(alpha) * (td_target - q_sa)


def apply_action(difficulty: int, action: Action, *, min_difficulty: int = 1, max_difficulty: int = 10) -> int:
    """
    Apply difficulty adjustment action with clamping.
    """

    d = int(difficulty)
    a = int(action)
    if a == 0:
        d -= 1
    elif a == 2:
        d += 1
    return max(int(min_difficulty), min(int(max_difficulty), d))


@dataclass
class QLearningEngine:
    """
    Small convenience wrapper around the pure functions above.
    """

    q_table: Q_table
    rng: random.Random
    alpha: float = 0.1
    gamma: float = 0.9
    min_difficulty: int = 1
    max_difficulty: int = 10

    def select_action(self, difficulty: int, cps: float, epsilon: float = 0.2) -> Action:
        state = get_state(difficulty, cps)
        return choose_action(self.q_table, state, epsilon=epsilon, rng=self.rng)

    def step_update(self, difficulty: int, cps: float, action: Action, reward: float, next_difficulty: int, next_cps: float) -> None:
        state = get_state(difficulty, cps)
        next_state = get_state(next_difficulty, next_cps)
        update_q_table(self.q_table, state, action, reward, next_state, alpha=self.alpha, gamma=self.gamma)

