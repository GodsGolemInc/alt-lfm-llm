from __future__ import annotations

import argparse
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Archive or prune metrics logs.")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output path for filtered log.")
    parser.add_argument("--keep", type=int, default=0, help="Keep last N lines (0 keeps all).")
    parser.add_argument("--prune", action="store_true", help="Overwrite log with filtered output.")
    return parser


def clean_log(log_path: Path, output_path: Path, keep: int) -> int:
    if keep < 0:
        raise ValueError("keep must be non-negative")
    if not log_path.exists():
        raise FileNotFoundError(log_path)
    lines = [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if keep > 0:
        lines = lines[-keep:]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    count = clean_log(args.log, args.output, args.keep)
    if args.prune:
        args.log.write_text(args.output.read_text(encoding="utf-8"), encoding="utf-8")
    print({"kept": count})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
