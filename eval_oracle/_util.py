"""Small self-contained utilities: ids, clocks, tolerant JSON extraction."""
from __future__ import annotations

import itertools
import json
import threading
import time
import uuid
from typing import Any

_counter = itertools.count(1)
_counter_lock = threading.Lock()


def new_id(prefix: str = "id") -> str:
    """Return a sortable, unique id like ``ec_000123_ab12cd``.

    Monotonic counter (process-local) gives stable ordering within a run; the
    uuid suffix guarantees global uniqueness across runs/processes.
    """
    with _counter_lock:
        n = next(_counter)
    return f"{prefix}_{n:06d}_{uuid.uuid4().hex[:6]}"


class Clock:
    """Wall-clock time source. Override in tests for determinism."""

    def now(self) -> float:
        return time.time()

    def iso(self) -> str:
        return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(self.now())) + "Z"

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class ManualClock(Clock):
    """A controllable clock for deterministic tests."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def advance(self, seconds: float) -> float:
        self._t += float(seconds)
        return self._t

    def sleep(self, seconds: float) -> None:  # virtual sleep
        self.advance(seconds)


def extract_json(text: str) -> Any:
    """Tolerant JSON extraction: parse the whole string, else the first balanced
    object/array found. Returns ``{"_raw": text}`` if nothing parses."""
    text = (text or "").strip()
    if not text:
        return None
    # strip markdown fences
    if text.startswith("```"):
        body = text.split("```", 2)
        if len(body) >= 2:
            chunk = body[1]
            if chunk.lstrip().lower().startswith("json"):
                chunk = chunk.lstrip()[4:]
            text = chunk.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        for idx in range(start, len(text)):
            ch = text[idx]
            if ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:idx + 1])
                    except json.JSONDecodeError:
                        break
    return {"_raw": text}
