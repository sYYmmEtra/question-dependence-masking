"""The baseline trainer and the masking trainer: the stored diff is current, and `--cond sft` equals plain SFT.

The second test trains a tiny random model with both scripts (CPU, under a minute). It needs the tokenizer files, like test_e2e_tiny.py:

    QD_TEST_TOKENIZER=<directory> python -m pytest -q tests/test_baseline.py
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOK = os.environ.get("QD_TEST_TOKENIZER")


@pytest.mark.skipif(not shutil.which("git"), reason="needs git")
def test_stored_diff_is_current():
    p = subprocess.run(["git", "diff", "--no-index", "--no-color", "--no-ext-diff", "baseline/train_sft.py", "scripts/train.py"],
                       cwd=ROOT, capture_output=True, text=True)
    lines = [x for x in p.stdout.splitlines() if not x.startswith("index ")]
    stored = (ROOT / "baseline" / "train.diff").read_text().splitlines()
    assert [x for x in stored if not x.startswith("index ")] == lines


@pytest.mark.slow
@pytest.mark.skipif(not TOK, reason="set QD_TEST_TOKENIZER to run")
def test_sft_condition_equals_baseline(tmp_path):
    import torch
    from safetensors.torch import load_file

    from test_e2e_tiny import make_data, make_tiny_model, write_config

    make_tiny_model(tmp_path / "model", Path(TOK))
    make_data(tmp_path / "data")
    write_config(tmp_path / "cfg.yaml")
    env = dict(os.environ, QD_MODEL_DIR=str(tmp_path / "model"), QD_DATA=str(tmp_path / "data"), QD_RUNS=str(tmp_path / "runs"),
               QD_TMP=str(tmp_path / "tmp"), QD_CONFIG=str(tmp_path / "cfg.yaml"), HF_HUB_OFFLINE="1")

    def train(name, *args):
        out = tmp_path / name
        p = subprocess.run([sys.executable, *args, "--seed", "0", "--lr", "5e-3", "--out", str(out)], cwd=ROOT, env=env,
                           capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-4000:]
        log = [json.loads(x) for x in open(out / "train_log.jsonl")]
        return log, load_file(out / "adapter" / "adapter_model.safetensors")

    log_a, w_a = train("plain", "baseline/train_sft.py")
    log_b, w_b = train("cond_sft", "scripts/train.py", "--cond", "sft")
    assert len(log_a) == len(log_b) > 1
    for a, b in zip(log_a, log_b):
        assert (a["objective"], a["ce"], a["entropy"], a["grad_norm"]) == (b["objective"], b["ce_selected"], b["entropy"], b["grad_norm"])
    assert log_a[0]["ce"] != log_a[-1]["ce"]  # the model did train
    assert w_a.keys() == w_b.keys() and all(torch.equal(w_a[k], w_b[k]) for k in w_a)
