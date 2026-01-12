from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def append_metric(path: Path, record: dict[str, Any], run_id: str | None = None) -> None:
    payload = dict(record)
    if run_id is not None:
        payload["run_id"] = run_id
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
