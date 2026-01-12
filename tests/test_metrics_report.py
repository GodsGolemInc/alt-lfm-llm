import runpy
import sys

import pytest

from lfm.metrics import append_metric
from lfm.report import build_arg_parser, summarize_log


def test_metrics_and_report(tmp_path):
    log_path = tmp_path / "metrics.jsonl"
    append_metric(log_path, {"step": 1, "loss": 1.5}, run_id="exp1")
    append_metric(log_path, {"step": 2, "loss": 1.0})
    append_metric(log_path, {"step": 3})
    summary = summarize_log(log_path)
    assert summary["count"] == 3
    assert summary["loss_min"] == 1.0
    assert summary["loss_max"] == 1.5
    assert summary["loss_last"] == 1.0

    bucketed = summarize_log(log_path, bucket=2)
    assert bucketed["bucket"] == 2
    assert "0" in bucketed["groups"]

    parser = build_arg_parser()
    args = parser.parse_args(["--log", str(log_path), "--bucket", "2"])
    assert args.log == log_path

    argv = ["lfm.report", "--log", str(log_path), "--bucket", "2"]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.report", run_name="__main__")


def test_report_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        summarize_log(tmp_path / "missing.jsonl")
    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("\n", encoding="utf-8")
    with pytest.raises(RuntimeError):
        summarize_log(empty_path)
