"""SHA-keyed disk cache for API responses. Identical reruns are free."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any

CACHE_DIR = Path(__file__).parent / ".cache" / "api"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

def _key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()

def get(payload: dict[str, Any]) -> dict | None:
    p = CACHE_DIR / f"{_key(payload)}.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None

def put(payload: dict[str, Any], response: dict) -> None:
    p = CACHE_DIR / f"{_key(payload)}.json"
    p.write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
