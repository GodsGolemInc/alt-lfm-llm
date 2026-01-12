import runpy
import sys

import pytest

from lfm.clean import build_arg_parser as clean_parser, clean_log
from lfm.metrics import append_metric
from lfm.report import build_arg_parser as report_parser, summarize_log


def test_clean_log(tmp_path):
    log_path = tmp_path / "metrics.jsonl"
    append_metric(log_path, {"step": 1, "loss": 1.0}, run_id="a")
    append_metric(log_path, {"step": 2, "loss": 0.5}, run_id="b")
    append_metric(log_path, {"step": 3, "loss": 0.25}, run_id="a")

    out_path = tmp_path / "trimmed.jsonl"
    kept = clean_log(log_path, out_path, keep=2)
    assert kept == 2
    assert out_path.read_text(encoding="utf-8").count("\n") == 2

    parser = clean_parser()
    args = parser.parse_args(["--log", str(log_path), "--output", str(out_path), "--keep", "1"])
    assert args.log == log_path

    argv = ["lfm.clean", "--log", str(log_path), "--output", str(out_path), "--keep", "1", "--prune"]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.clean", run_name="__main__")


def test_clean_log_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        clean_log(tmp_path / "missing.jsonl", tmp_path / "out.jsonl", keep=1)
    with pytest.raises(ValueError):
        clean_log(tmp_path / "missing.jsonl", tmp_path / "out.jsonl", keep=-1)


def test_report_filters(tmp_path):
    log_path = tmp_path / "metrics.jsonl"
    append_metric(log_path, {"step": 1, "loss": 1.0}, run_id="a")
    append_metric(log_path, {"step": 2, "loss": 0.5}, run_id="b")
    append_metric(log_path, {"step": 3, "loss": 0.25}, run_id="a")

    summary = summarize_log(log_path, run_id="a")
    assert summary["count"] == 2
    assert summary["run_id"] == "a"

    bucketed = summarize_log(log_path, bucket=2, run_id="a")
    assert bucketed["bucket"] == 2
    assert bucketed["run_id"] == "a"

    parser = report_parser()
    args = parser.parse_args(["--log", str(log_path), "--run-id", "a"])
    assert args.run_id == "a"
