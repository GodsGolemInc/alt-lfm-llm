from lfm.clean import clean_log
from lfm.metrics import append_metric


def test_clean_log_skips_blank(tmp_path):
    log_path = tmp_path / "metrics.jsonl"
    append_metric(log_path, {"step": 1, "loss": 1.0})
    log_path.write_text(log_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    out_path = tmp_path / "trimmed.jsonl"
    kept = clean_log(log_path, out_path, keep=0, min_step=None)
    assert kept == 1
