from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize JSONL metric logs.")
    parser.add_argument("--log", type=Path, required=True)
    return parser


def summarize_log(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    entries = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    if not entries:
        raise RuntimeError("log is empty")
    losses = [entry["loss"] for entry in entries if "loss" in entry]
    return {
        "count": len(entries),
        "loss_min": min(losses) if losses else None,
        "loss_max": max(losses) if losses else None,
        "loss_last": losses[-1] if losses else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = summarize_log(args.log)
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
