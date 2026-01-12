import json
import runpy
import sys
from unittest import mock

import pytest

from lfm.metrics import append_metric
from lfm.report import build_arg_parser, main, to_csv, write_output


def test_report_output(tmp_path):
    log_path = tmp_path / "metrics.jsonl"
    append_metric(log_path, {"step": 1, "loss": 1.5}, run_id="exp1")

    output_path = tmp_path / "summary.json"
    write_output(output_path, {"ok": True}, as_json=True, as_csv=False)
    assert json.loads(output_path.read_text(encoding="utf-8")) == {"ok": True}

    write_output(output_path, {"ok": True}, as_json=False, as_csv=False)
    assert output_path.read_text(encoding="utf-8").strip() == "{'ok': True}"

    parser = build_arg_parser()
    args = parser.parse_args(["--log", str(log_path), "--json", "--output", str(output_path)])
    assert args.output == output_path

    with mock.patch("builtins.print") as fake_print:
        assert main(["--log", str(log_path), "--json", "--output", str(output_path)]) == 0
        payload = json.loads(fake_print.call_args.args[0])
        assert "runs" in payload

    with mock.patch("builtins.print") as fake_print:
        assert main(["--log", str(log_path), "--csv", "--bucket", "2"]) == 0
        assert "bucket" in fake_print.call_args.args[0]

    csv_output = to_csv({"run_id": "exp1", "count": 1, "loss_min": 1.0, "loss_max": 1.0, "loss_last": 1.0})
    assert "run_id" in csv_output
    csv_output = to_csv({"runs": {"a": {"count": 2, "loss_min": 1.0, "loss_max": 2.0, "loss_last": 2.0}}})
    assert "a,2,1.0,2.0,2.0" in csv_output
    csv_output = to_csv({"run_id": "exp1", "groups": {"0": {"count": 2, "loss_min": 1.0, "loss_max": 2.0, "loss_last": 2.0}}})
    assert "exp1,0,2,1.0,2.0,2.0" in csv_output
    csv_output = to_csv({"runs": {"a": {"groups": {"0": {"count": 2, "loss_min": 1.0, "loss_max": 2.0, "loss_last": 2.0}}}}})
    assert "a,0,2,1.0,2.0,2.0" in csv_output

    with mock.patch("builtins.print") as fake_print:
        assert main(["--log", str(log_path), "--csv"]) == 0
        assert "run_id,count" in fake_print.call_args.args[0]

    csv_path = tmp_path / "summary.csv"
    write_output(
        csv_path,
        {"runs": {"a": {"count": 1, "loss_min": 1.0, "loss_max": 1.0, "loss_last": 1.0}}},
        as_json=False,
        as_csv=True,
    )
    assert csv_path.read_text(encoding="utf-8").startswith("run_id,count")

    argv = ["lfm.report", "--log", str(log_path), "--json", "--output", str(output_path)]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.report", run_name="__main__")
