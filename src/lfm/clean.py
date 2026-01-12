from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Archive or prune metrics logs.")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output path for filtered log.")
    parser.add_argument("--keep", type=int, default=0, help="Keep last N lines (0 keeps all).")
    parser.add_argument("--min-step", type=int, default=None, help="Drop entries with step < min-step.")
    parser.add_argument("--max-step", type=int, default=None, help="Drop entries with step > max-step.")
    parser.add_argument("--range", type=str, default=None, help="Step range as start:end.")
    parser.add_argument("--run-id", type=str, default=None, help="Filter to a specific run ID.")
    parser.add_argument("--sample-every", type=int, default=0, help="Keep every Nth line (0 disables).")
    parser.add_argument("--prune", action="store_true", help="Overwrite log with filtered output.")
    return parser


def parse_range(value: str | None) -> tuple[int | None, int | None]:
    if value is None:
        return None, None
    parts = value.split(":")
    if len(parts) != 2:
        raise ValueError("range must be start:end")
    start = int(parts[0]) if parts[0] else None
    end = int(parts[1]) if parts[1] else None
    return start, end


def clean_log(
    log_path: Path,
    output_path: Path,
    keep: int,
    min_step: int | None = None,
    max_step: int | None = None,
    run_id: str | None = None,
    step_range: str | None = None,
    sample_every: int = 0,
) -> int:
    if keep < 0:
        raise ValueError("keep must be non-negative")
    if sample_every < 0:
        raise ValueError("sample_every must be non-negative")
    if sample_every == 0:
        sample_every = 1
    range_start, range_end = parse_range(step_range)
    if min_step is not None and min_step < 0:
        raise ValueError("min_step must be non-negative")
    if max_step is not None and max_step < 0:
        raise ValueError("max_step must be non-negative")
    if range_start is not None and range_start < 0:
        raise ValueError("range start must be non-negative")
    if range_end is not None and range_end < 0:
        raise ValueError("range end must be non-negative")
    if min_step is not None and max_step is not None and min_step > max_step:
        raise ValueError("min_step must be <= max_step")
    if range_start is not None and range_end is not None and range_start > range_end:
        raise ValueError("range start must be <= range end")
    if not log_path.exists():
        raise FileNotFoundError(log_path)
    lines = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if min_step is not None or max_step is not None or run_id is not None or step_range is not None:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if run_id is not None and payload.get("run_id") != run_id:
                continue
            step = int(payload.get("step", 0))
            if min_step is not None and step < min_step:
                continue
            if max_step is not None and step > max_step:
                continue
            if range_start is not None and step < range_start:
                continue
            if range_end is not None and step > range_end:
                continue
        lines.append(line)
    if keep > 0:
        lines = lines[-keep:]
    if sample_every > 1:
        lines = lines[::sample_every]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    count = clean_log(
        args.log,
        args.output,
        args.keep,
        min_step=args.min_step,
        max_step=args.max_step,
        run_id=args.run_id,
        step_range=args.range,
        sample_every=args.sample_every,
    )
    if args.prune:
        args.log.write_text(args.output.read_text(encoding="utf-8"), encoding="utf-8")
    print({"kept": count})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
