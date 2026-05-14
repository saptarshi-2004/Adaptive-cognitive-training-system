from __future__ import annotations

from typing import Iterable, List, Sequence

import os
import time

import matplotlib.pyplot as plt


def _default_path(stem: str) -> str:
    ts = int(time.time() * 1000)
    return os.path.join("plots", f"{stem}_{ts}.png")


def _save(fig: plt.Figure, out_path: str) -> str:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def plot_cps_trend(cps_list: Sequence[float], out_path: str | None = None) -> str:
    """
    Line plot of CPS values over trials.
    Saves a PNG and returns the file path.
    """

    out = out_path or _default_path("cps_trend")
    xs = list(range(len(cps_list)))
    ys = [float(x) for x in cps_list]

    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(xs, ys, linewidth=2)
    ax.set_title("CPS trend")
    ax.set_xlabel("Trial #")
    ax.set_ylabel("CPS")
    ax.set_ylim(0.0, 1.0)
    ax.grid(True, alpha=0.25)
    return _save(fig, out)


def plot_difficulty_trend(difficulty_list: Sequence[int], out_path: str | None = None) -> str:
    """
    Step plot of difficulty over trials.
    Saves a PNG and returns the file path.
    """

    out = out_path or _default_path("difficulty_trend")
    xs = list(range(len(difficulty_list)))
    ys = [int(x) for x in difficulty_list]

    fig = plt.figure(figsize=(10, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.step(xs, ys, where="mid", linewidth=2)
    ax.set_title("Difficulty trend")
    ax.set_xlabel("Trial #")
    ax.set_ylabel("Difficulty")
    ax.grid(True, alpha=0.25)
    return _save(fig, out)


def plot_emotion_distribution(emotions: Sequence[str], out_path: str | None = None) -> str:
    """
    Bar chart of emotion counts.
    Saves a PNG and returns the file path.
    """

    out = out_path or _default_path("emotion_distribution")
    counts: dict[str, int] = {}
    for e in emotions:
        key = str(e)
        counts[key] = counts.get(key, 0) + 1

    labels = list(counts.keys())
    values = [counts[k] for k in labels]

    fig = plt.figure(figsize=(8, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.bar(labels, values)
    ax.set_title("Emotion distribution")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Count")
    ax.grid(True, axis="y", alpha=0.25)
    return _save(fig, out)


def plot_accuracy_vs_time(
    accuracy_list: Sequence[float], time_list: Sequence[float], out_path: str | None = None
) -> str:
    """
    Scatter plot of accuracy vs time_taken.
    Saves a PNG and returns the file path.
    """

    if len(accuracy_list) != len(time_list):
        raise ValueError("accuracy_list and time_list must have the same length")

    out = out_path or _default_path("accuracy_vs_time")
    xs = [float(t) for t in time_list]
    ys = [float(a) for a in accuracy_list]

    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(1, 1, 1)
    ax.scatter(xs, ys)
    ax.set_title("Accuracy vs time")
    ax.set_xlabel("Time taken")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(True, alpha=0.25)
    return _save(fig, out)

