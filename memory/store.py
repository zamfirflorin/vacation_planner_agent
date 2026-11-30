"""Persistență simplă pe disc pentru conversații + preferințe.

Memoria in-process se golește la fiecare reload uvicorn; fișierul JSON
păstrează sloturile și istoricul între restart-uri locale.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_DATA_PATH = Path(__file__).resolve().parent / "data.json"


def _empty() -> dict[str, Any]:
    return {"conversations": {}, "preferences": {}}


def load() -> tuple[dict[str, dict], dict[str, list[str]]]:
    with _LOCK:
        if not _DATA_PATH.exists():
            return {}, {}
        try:
            raw = json.loads(_DATA_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}, {}
        convs = raw.get("conversations") or {}
        prefs = raw.get("preferences") or {}
        if not isinstance(convs, dict):
            convs = {}
        if not isinstance(prefs, dict):
            prefs = {}
        # preferințe: asigură list[str]
        clean_prefs: dict[str, list[str]] = {}
        for uid, vals in prefs.items():
            if isinstance(vals, list):
                clean_prefs[str(uid)] = [str(v) for v in vals]
            else:
                clean_prefs[str(uid)] = []
        return dict(convs), clean_prefs


def save(
    conversations: dict[str, dict],
    preferences: dict[str, list[str]],
) -> None:
    with _LOCK:
        _DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "conversations": conversations,
            "preferences": preferences,
        }
        tmp = _DATA_PATH.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp.replace(_DATA_PATH)
