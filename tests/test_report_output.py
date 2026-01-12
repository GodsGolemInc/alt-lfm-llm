import json
import runpy
import sys
from unittest import mock

import pytest

from lfm.metrics import append_metric
from lfm.report import build_arg_parser, main, write_output


def test_report_output(tmp_path):
    log_path = tmp_path / "metrics.jsonl"
    append_metric(log_path, {"step": 1, "loss": 1.5}, run_id="exp1")

    output_path = tmp_path / "summary.json"
    write_output(output_path, {"ok": True}, as_json=True)
    assert json.loads(output_path.read_text(encoding="utf-8")) == {"ok": True}

    write_output(output_path, {"ok": True}, as_json=False)
    assert output_path.read_text(encoding="utf-8").strip() == "{'ok': True}"

    parser = build_arg_parser()
    args = parser.parse_args(["--log", str(log_path), "--json", "--output", str(output_path)])
    assert args.output == output_path

    with mock.patch("builtins.print") as fake_print:
        assert main(["--log", str(log_path), "--json", "--output", str(output_path)]) == 0
        payload = json.loads(fake_print.call_args.args[0])
        assert "runs" in payload

    argv = ["lfm.report", "--log", str(log_path), "--json", "--output", str(output_path)]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.report", run_name="__main__")
