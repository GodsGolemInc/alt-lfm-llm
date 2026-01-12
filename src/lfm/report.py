from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize JSONL metric logs.")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--bucket", type=int, default=0, help="Optional step bucket size.")
    parser.add_argument("--run-id", type=str, default=None, help="Filter to a specific run ID.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    parser.add_argument("--csv", action="store_true", help="Emit CSV output.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output file for summary.")
    return parser


def _group_summary(entries: list[dict], bucket: int) -> dict:
    grouped: dict[int, list[float]] = {}
    for entry in entries:
        step = int(entry.get("step", 0))
        loss = entry.get("loss")
        if loss is None:
            continue
        key = (step // bucket) * bucket
        grouped.setdefault(key, []).append(float(loss))
    return {
        str(key): {
            "count": len(values),
            "loss_min": min(values),
            "loss_max": max(values),
            "loss_last": values[-1],
        }
        for key, values in sorted(grouped.items())
    }


def _filter_entries(entries: list[dict], run_id: str | None) -> list[dict]:
    if run_id is None:
        return entries
    return [entry for entry in entries if entry.get("run_id") == run_id]


def _group_by_run(entries: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = {}
    for entry in entries:
        key = str(entry.get("run_id", "none"))
        grouped.setdefault(key, []).append(entry)
    return grouped


def summarize_log(path: Path, bucket: int = 0, run_id: str | None = None) -> dict:
    if not path.exists():
        raise FileNotFoundError(path)
    entries = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    entries = _filter_entries(entries, run_id)
    if not entries:
        raise RuntimeError("log is empty")
    if run_id is None:
        grouped = _group_by_run(entries)
        return {
            "bucket": bucket,
            "runs": {
                run: summarize_log_for_entries(run_entries, bucket)
                for run, run_entries in grouped.items()
            },
        }
    return summarize_log_for_entries(entries, bucket, run_id=run_id)


def summarize_log_for_entries(entries: list[dict], bucket: int, run_id: str | None = None) -> dict:
    if bucket > 0:
        return {"bucket": bucket, "groups": _group_summary(entries, bucket), "run_id": run_id}
    losses = [entry["loss"] for entry in entries if "loss" in entry]
    return {
        "count": len(entries),
        "loss_min": min(losses) if losses else None,
        "loss_max": max(losses) if losses else None,
        "loss_last": losses[-1] if losses else None,
        "run_id": run_id,
    }


def to_csv(summary: dict) -> str:
    runs = summary.get("runs")
    if "groups" in summary:
        rows = ["run_id,bucket,count,loss_min,loss_max,loss_last"]
        run_id = summary.get("run_id", "")
        for bucket, stats in summary["groups"].items():
            rows.append(
                f"{run_id},{bucket},{stats.get('count')},{stats.get('loss_min')},{stats.get('loss_max')},{stats.get('loss_last')}"
            )
        return "\n".join(rows) + "\n"
    if runs is None:
        rows = ["run_id,count,loss_min,loss_max,loss_last"]
        run_id = summary.get("run_id", "")
        rows.append(
            f"{run_id},{summary.get('count')},{summary.get('loss_min')},{summary.get('loss_max')},{summary.get('loss_last')}"
        )
        return "\n".join(rows) + "\n"
    rows = []
    header = None
    for run_id, stats in runs.items():
        if "groups" in stats:
            if header is None:
                header = "run_id,bucket,count,loss_min,loss_max,loss_last"
                rows.append(header)
            for bucket, group_stats in stats["groups"].items():
                rows.append(
                    f"{run_id},{bucket},{group_stats.get('count')},{group_stats.get('loss_min')},{group_stats.get('loss_max')},{group_stats.get('loss_last')}"
                )
        else:
            if header is None:
                header = "run_id,count,loss_min,loss_max,loss_last"
                rows.append(header)
            rows.append(
                f"{run_id},{stats.get('count')},{stats.get('loss_min')},{stats.get('loss_max')},{stats.get('loss_last')}"
            )
    return "\n".join(rows) + "\n"


def write_output(output_path: Path, payload: dict, as_json: bool, as_csv: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if as_csv:
        output_path.write_text(to_csv(payload), encoding="utf-8")
        return
    if as_json:
        output_path.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
    else:
        output_path.write_text(str(payload), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = summarize_log(args.log, bucket=args.bucket, run_id=args.run_id)
    if args.csv:
        output = to_csv(summary)
    elif args.json:
        output = json.dumps(summary, ensure_ascii=True)
    else:
        output = str(summary)
    print(output)
    if args.output is not None:
        write_output(args.output, summary, as_json=args.json, as_csv=args.csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
