"""Every node appends one JSON line to runs/<run_id>/trace.jsonl (replayable later)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple | set):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if hasattr(obj, "model_dump"):
        return _plain(obj.model_dump())
    return obj


class Tracer:
    def __init__(self, run_dir: Path | None, echo: bool = True) -> None:
        self.dir, self.echo = run_dir, echo
        self.events: list[dict] = []
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "trace.jsonl").write_text("", encoding="utf-8")

    def log(self, node: str, step: int, message: str = "", **data) -> None:
        event = {
            "t": round(time.time(), 3),
            "node": node,
            "step": step,
            "message": message,
            **_plain(data),
        }
        self.events.append(event)
        if self.dir is not None:
            with open(self.dir / "trace.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(event, default=str) + "\n")
        if self.echo and message:
            print(f"[agent] step {step} {node:14s} {message}", flush=True)

    def write(self, name: str, text: str) -> None:
        if self.dir is not None:
            (self.dir / name).write_text(text, encoding="utf-8")
