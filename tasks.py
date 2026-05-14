from __future__ import annotations

from typing import Callable, Tuple

import random


TaskFn = Callable[[int, random.Random], Tuple[str, object]]


def math_task(difficulty: int, rng: random.Random | None = None) -> tuple[str, int]:
    """
    Math Task:
    - Generates addition/subtraction questions.
    - Difficulty controls the number range.
    """

    r = rng or random.Random()
    d = max(1, int(difficulty))
    max_n = 5 + d * 5
    a = r.randint(0, max_n)
    b = r.randint(0, max_n)
    op = r.choice(["+", "-"])

    if op == "-":
        # Keep non-negative by default (simpler for early difficulty).
        if b > a:
            a, b = b, a
        question = f"What is {a} - {b}?"
        return question, a - b

    question = f"What is {a} + {b}?"
    return question, a + b


def memory_task(difficulty: int, rng: random.Random | None = None) -> tuple[str, str]:
    """
    Memory Task:
    - Generates a number sequence to remember.
    - Difficulty controls sequence length.
    """

    r = rng or random.Random()
    d = max(1, int(difficulty))
    length = min(12, 3 + d)  # keeps prompts readable
    digits = [str(r.randint(0, 9)) for _ in range(length)]
    seq = " ".join(digits)
    question = f"Memorize this sequence, then type it back exactly:\n{seq}"
    correct_answer = "".join(digits)  # canonical (no spaces) for easier checking
    return question, correct_answer


def pattern_task(difficulty: int, rng: random.Random | None = None) -> tuple[str, int]:
    """
    Pattern Task:
    - Generates sequences like 2,4,6,?
    - Difficulty controls complexity (step size and whether it's arithmetic or geometric).
    """

    r = rng or random.Random()
    d = max(1, int(difficulty))

    # Increase complexity with difficulty: larger steps and occasional geometric sequences.
    use_geometric = d >= 6 and r.random() < 0.35

    if use_geometric:
        ratio = r.choice([2, 3])
        start = r.randint(1, 3 + d)
        seq = [start]
        for _ in range(3):
            seq.append(seq[-1] * ratio)
        correct = seq[-1] * ratio
        shown = ", ".join(str(x) for x in seq)
        question = f"Complete the pattern: {shown}, ?"
        return question, correct

    step = r.randint(1, 2 + d)  # arithmetic step grows with difficulty
    start = r.randint(0, 5 + d)
    seq = [start + step * i for i in range(4)]
    correct = start + step * 4
    shown = ", ".join(str(x) for x in seq)
    question = f"Complete the pattern: {shown}, ?"
    return question, correct


def get_task(difficulty: int, rng: random.Random | None = None) -> tuple[str, object]:
    """
    Randomly select and run one task.
    """

    r = rng or random.Random()
    task_fn: TaskFn = r.choice([math_task, memory_task, pattern_task])
    return task_fn(int(difficulty), r)

