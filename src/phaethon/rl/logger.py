"""Append-only JSON-lines metric logger."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JSONLLogger:
    """Writes one JSON object per ``log`` call: {"step": ..., <metric>: ...}."""

    def __init__(self, path: str | Path, echo: bool = False) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self._file = open(self.path, "a", encoding="utf-8", newline="\n")

    def log(self, step: int, **metrics: float) -> None:
        row = {"step": step, **{k: float(v) for k, v in metrics.items()}}
        self._file.write(json.dumps(row) + "\n")
        self._file.flush()
        if self.echo:
            print(
                " ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()
                )
            )

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> JSONLLogger:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
