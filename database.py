from __future__ import annotations

import os
from typing import Any

import firebase_admin
from firebase_admin import credentials, firestore

_KEY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "firebase_key.json")

try:
    firebase_admin.get_app()
except ValueError:
    firebase_admin.initialize_app(credentials.Certificate(_KEY_PATH))

_db = firestore.client()


def save_session(session_id: str, session_data: dict[str, Any]) -> None:
    _db.collection("sessions").document(session_id).set(session_data)


def save_user(user_id: str, user_data: dict[str, Any]) -> None:
    _db.collection("users").document(user_id).set(user_data)


def save_trial(session_id: str, trial_data: dict[str, Any]) -> None:
    _db.collection("sessions").document(session_id).collection("trials").add(trial_data)


def get_session(session_id: str) -> dict[str, Any] | None:
    snap = _db.collection("sessions").document(session_id).get()
    if not snap.exists:
        return None
    return snap.to_dict()


def get_trials(session_id: str) -> list[dict[str, Any]]:
    snaps = _db.collection("sessions").document(session_id).collection("trials").stream()
    return [snap.to_dict() or {} for snap in snaps]


def get_user(user_id: str) -> dict[str, Any] | None:
    snap = _db.collection("users").document(user_id).get()
    if not snap.exists:
        return None
    return snap.to_dict()


def list_users(limit: int = 200) -> list[dict[str, Any]]:
    """
    Return user documents from Firestore.
    Each item includes an `id` field (document id) plus stored fields.
    """
    lim = max(1, min(int(limit), 1000))
    snaps = _db.collection("users").limit(lim).stream()
    out: list[dict[str, Any]] = []
    for s in snaps:
        d = s.to_dict() or {}
        d["id"] = s.id
        out.append(d)
    return out


def list_sessions(limit: int = 200, user_id: str | None = None) -> list[dict[str, Any]]:
    """
    Return session documents from Firestore.
    Each item includes an `id` field (document id) plus stored fields.
    Optionally filter by user_id.
    """
    lim = max(1, min(int(limit), 1000))
    q = _db.collection("sessions")
    if user_id:
        q = q.where("user_id", "==", user_id)
    snaps = q.limit(lim).stream()
    out: list[dict[str, Any]] = []
    for s in snaps:
        d = s.to_dict() or {}
        d["id"] = s.id
        out.append(d)
    return out
