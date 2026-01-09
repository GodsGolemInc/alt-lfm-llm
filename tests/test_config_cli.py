import runpy
import sys

import pytest

from lfm.config import ModelConfig
from lfm.config_cli import build_arg_parser, main


def test_config_cli(tmp_path):
    config = ModelConfig(hidden_dim=8, num_layers=1, max_seq_len=8)
    path = tmp_path / "config.json"
    config.save_json(path)

    parser = build_arg_parser()
    args = parser.parse_args(["--config", str(path)])
    assert args.config == path

    assert main(["--config", str(path)]) == 0
    assert main(["--config", str(path), "--validate"]) == 0

    argv = ["lfm.config_cli", "--config", str(path)]
    with pytest.raises(SystemExit):
        sys.argv = argv
        runpy.run_module("lfm.config_cli", run_name="__main__")
