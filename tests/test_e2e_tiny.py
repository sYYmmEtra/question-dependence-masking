"""End-to-end smoke test: run the whole pipeline with a tiny random Qwen3.5 (same weight format and tokenizer as the real model).

    QD_TEST_TOKENIZER=<directory with Qwen3.5's config.json, tokenizer*.json, vocab.json, merges.txt> \\
        python -m pytest -q -m slow tests/test_e2e_tiny.py

Set QD_TEST_CONFIG=configs/qwen35_0.8b_4090.yaml to test the 0.8B config (with SmallMath); the default is configs/base.yaml.

Checks that every step runs, writes its files and agrees with the other steps, not accuracy (the model is random). A few minutes on a CPU.
"""
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TOK = os.environ.get("QD_TEST_TOKENIZER")
BASE_CFG = os.environ.get("QD_TEST_CONFIG", "configs/base.yaml")
pytestmark = [pytest.mark.slow, pytest.mark.skipif(not TOK, reason="set QD_TEST_TOKENIZER to run")]
ROOT = Path(__file__).resolve().parents[1]


def make_tiny_model(dst: Path, tok_dir: Path) -> None:
    import torch
    import yaml  # noqa: F401
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    real = json.loads((tok_dir / "config.json").read_text())
    tc = dict(real["text_config"])
    tc.update(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
              layer_types=["linear_attention"] * 3 + ["full_attention"], num_attention_heads=2, num_key_value_heads=1,
              head_dim=32, linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16,
              linear_value_head_dim=16, mtp_num_hidden_layers=0)
    tc["rope_parameters"] = dict(tc["rope_parameters"], mrope_section=[2, 1, 1])
    vc = dict(real["vision_config"])
    vc.update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    cfg = dict(real, text_config=tc, vision_config=vc)
    cfg = Qwen3_5Config(**{k: v for k, v in cfg.items() if k not in ("architectures", "transformers_version")})
    torch.manual_seed(0)
    Qwen3_5ForConditionalGeneration(cfg).save_pretrained(dst)  # stored in fp32, so bf16 rounding does not affect the merge check
    for f in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        shutil.copy(tok_dir / f, dst / f)


def make_data(d: Path, tag: str = "") -> None:
    rng = random.Random(0)
    names, items = ["Tom", "Anna", "Liam", "Maya", "Omar", "Zoe"], ["apples", "books", "cards", "pens"]

    def gsm(i):
        n, it = rng.choice(names), rng.choice(items)
        a, b = rng.randint(5, 60), rng.randint(2, 30)
        c = rng.randint(1, a + b - 1)
        q = f"{n} has {a} {it}. {n} buys {b} more {it} and then gives away {c}. How many {it} does {n} have now?"
        s = f"{n} has {a}+{b} = {a + b} {it} after buying.\nThen {n} has {a + b}-{c} = {a + b - c} {it} left.\n#### {a + b - c}"
        return {"idx": i, "question": q, "solution": s, "gold": str(a + b - c)}

    (d / "processed").mkdir(parents=True)
    with open(d / "processed" / "gsm8k_train.jsonl", "w") as f:
        for i in range(40):
            f.write(json.dumps(gsm(i)) + "\n")
    with open(d / "processed" / "gsm8k_test.jsonl", "w") as f:
        for i in range(6):
            f.write(json.dumps(gsm(i)) + "\n")
    with open(d / "processed" / "math500.jsonl", "w") as f:
        for i in range(4):
            a, b = rng.randint(1, 9), rng.randint(1, 9)
            f.write(json.dumps({"idx": i, "question": f"What is ${a}+{b}$?", "answer": str(a + b), "subject": "Algebra",
                                "level": 1 + i % 2, "unique_id": f"t{i}"}) + "\n")
    with open(d / "processed" / "smallmath.jsonl", "w") as f:
        for i in range(6):
            a, b = rng.randint(10, 99), rng.randint(10, 99)
            f.write(json.dumps({"idx": i, "question": f"Compute ${a} \\times {b}$.", "answer": str(a * b), "level": 1 + i,
                                "competition": "Test 2026", "problem_idx": i}) + "\n")
    (d / "splits.json").write_text(json.dumps({"seed": 0, "dev_size": 8, "dev": list(range(32, 40)), "train": list(range(32))}))
    if tag:  # teacher solutions: longer; one in five problems missing (teacher failed)
        rows = [json.loads(line) for line in open(d / "processed" / "gsm8k_train.jsonl")][:32]
        with open(d / "processed" / f"train_{tag}.jsonl", "w") as f:
            for r in rows:
                if r["idx"] % 5 == 4:
                    continue
                body = r["solution"].split("####")[0].rstrip()
                sol = f"Let us read the problem carefully.\n{body}\nSo the final answer is {r['gold']}.\n#### {r['gold']}"
                f.write(json.dumps({**r, "solution": sol, "attempt": "greedy"}) + "\n")


def write_config(path: Path) -> None:
    import yaml

    cfg = yaml.safe_load((ROOT / BASE_CFG).read_text())
    cfg["mask"]["copy_check_n"] = 10
    cfg["train"].update(epochs=1, global_batch=8, micro_batch=4, log_every=1)
    cfg["score"]["batch_tokens"] = 2048
    cfg["sweep"]["lrs"] = [5.0e-3, 1.0e-2]
    cfg["eval"].update(gsm8k_max_tokens=8, math_max_tokens=8, pass_k=2, hf_batch_size=8)
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True))


def test_full_pipeline(tmp_path):
    import yaml

    tok_dir = Path(TOK)
    model = tmp_path / "model"
    make_tiny_model(model, tok_dir)
    tag = (yaml.safe_load((ROOT / BASE_CFG).read_text()).get("data") or {}).get("train_solutions") or ""
    make_data(tmp_path / "data", tag)
    write_config(tmp_path / "cfg.yaml")
    runs = tmp_path / "runs" / tag if tag else tmp_path / "runs"  # results go to a subdirectory when the training solutions change
    scores = tmp_path / "data" / "scores" / tag if tag else tmp_path / "data" / "scores"
    n_train = 26 if tag else 32  # the teacher solutions lack 6 of the 32 problems
    env = dict(os.environ, QD_MODEL_DIR=str(model), QD_DATA=str(tmp_path / "data"), QD_RUNS=str(tmp_path / "runs"),
               QD_TMP=str(tmp_path / "tmp"), QD_CONFIG=str(tmp_path / "cfg.yaml"), HF_HUB_OFFLINE="1")

    def run(*args):
        p = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)
        if p.returncode != 0:
            print(p.stdout[-6000:])
            print(p.stderr[-6000:])
        assert p.returncode == 0, f"{args} failed"
        return p.stdout

    from qdmask.conditions import CONDITIONS

    out = run("scripts/score_tokens.py")
    run("scripts/score_kl.py")
    kl = __import__("numpy").load(scores / "train_kl.npz")["kl"]
    assert (kl >= 0).all() and kl.mean() > 0
    assert "already exists" in run("scripts/score_kl.py")
    assert f"{n_train if tag else 40} problems" in out  # human solutions: all 40 problems are scored (as in the first round)
    run("scripts/copy_check.py")
    decision = json.loads((scores / "copy_check.json").read_text())
    assert decision["definition"] in ("qd", "qd_nocopy")
    assert "already decided" in run("scripts/copy_check.py")  # not overwritten

    run("scripts/run_matrix.py", "--phase", "probe", "--probe-steps", "2", "--eval-engine", "hf")
    est = json.loads((runs / "probe" / "estimate.json").read_text())
    assert est["hours_total"] > 0
    run("scripts/run_matrix.py", "--phase", "base", "--eval-engine", "hf")
    run("scripts/run_matrix.py", "--phase", "sweep", "--eval-engine", "hf")
    chosen = json.loads((runs / "sweep" / "chosen_lr.json").read_text())
    assert chosen["lr"] in (5.0e-3, 1.0e-2)
    run("scripts/run_matrix.py", "--phase", "main", "--seeds", "0", "--eval-engine", "hf")
    extra = ["qdhard20", "entqd20", "qdkl20", "qdw20", "ent10", "ent50",  # conditions outside the config, run with --only
             "entw20", "randw20", "qdw30", "qdw50", "ent50qdw", "ent50randw", "ent50entw"]
    run("scripts/run_matrix.py", "--phase", "main", "--only", ",".join(extra), "--seeds", "0", "--keep-going",
        "--eval-engine", "hf")
    run("scripts/run_matrix.py", "--phase", "main", "--only", "sft", "--seeds", "2", "--eval-engine", "hf")  # third seed
    # Re-evaluation with a higher GSM8K limit (no retraining): results and merge record are stored apart from eval/ and merge.json
    before = {c: ((runs / "main" / f"{c}_s0" / "merge.json").read_text(),
                  (runs / "main" / f"{c}_s0" / "eval" / "metrics.json").read_text()) for c in ("sft", "qd20")}
    run("scripts/run_matrix.py", "--phase", "long", "--only", "sft,qd20", "--seeds", "0", "--gsm8k-max-tokens", "16",
        "--eval-engine", "hf")
    for c in ("sft", "qd20"):
        d = runs / "main" / f"{c}_s0"
        lm = json.loads((d / "eval_gsm8k16" / "metrics.json").read_text())
        assert set(lm) - {"_load_seconds", "_versions"} == {"gsm8k_test"} and lm["gsm8k_test"]["max_tokens"] == 16
        assert json.loads((d / "eval_gsm8k16" / "merge.json").read_text())["verify"]["mean_abs_diff"] < 1e-3
        assert ((d / "merge.json").read_text(), (d / "eval" / "metrics.json").read_text()) == before[c]
        assert json.loads((d / "eval" / "metrics.json").read_text())["gsm8k_test"]["max_tokens"] == 8
    assert "merge" not in run("scripts/run_matrix.py", "--phase", "long", "--only", "sft,qd20", "--seeds", "0",
                              "--gsm8k-max-tokens", "16", "--eval-engine", "hf")  # already evaluated: skipped
    bad = subprocess.run([sys.executable, "scripts/run_matrix.py", "--phase", "long", "--only", "sft", "--seeds", "0",
                          "--gsm8k-max-tokens", "8"], cwd=ROOT, env=env, capture_output=True, text=True)
    assert bad.returncode != 0 and "larger than 8" in bad.stderr
    cfg_tasks = yaml.safe_load((tmp_path / "cfg.yaml").read_text())["main"].get("eval_tasks", [])

    conds = yaml.safe_load((tmp_path / "cfg.yaml").read_text())["main"]["conditions"] + extra
    rho = {"20": (0.15, 0.75), "50": (0.15, 0.75), "10": (0.05, 0.5), "80": (0.5, 0.95)}
    for c in conds:
        d = runs / "main" / f"{c}_s0"
        assert (d / "DONE").exists() and (d / "adapter" / "adapter_model.safetensors").exists()
        m = json.loads((d / "eval" / "metrics.json").read_text())
        assert {"gsm8k_test", "gsm8k_pass8", "math500"} <= set(m)
        if "smallmath" in cfg_tasks:
            assert set(m["smallmath"]["acc_by_level"]) == {"1", "2", "3", "4", "5", "6"}
        run_info = json.loads((d / "run.json").read_text())
        mj = json.loads((d / "merge.json").read_text())
        assert mj["verify"]["mean_abs_diff"] < 1e-3
        assert run_info["n_examples"] == n_train
        cond = CONDITIONS[c]
        if c in ("sft", "dft"):
            assert run_info["loss_token_share"] == 1.0
        elif cond.weight is not None:  # soft weighting: all tokens, selected ones doubled (share = sum of weights / tokens)
            assert 1.05 < run_info["loss_token_share"] < 1 + cond.rho * (cond.weight - 1) + 0.01, (c, run_info["loss_token_share"])
        elif cond.boost is not None:  # hard mask + weighting inside: about boost_rho x 50% more than the entropy 50% mask
            assert 0.15 < run_info["loss_token_share"] < 0.75 + cond.rho * cond.boost_rho * (cond.boost_weight - 1), (c, run_info["loss_token_share"])
        elif cond.within == "unknown":  # below 20% if too few tokens are allowed
            assert 0.0 < run_info["loss_token_share"] < 0.75, (c, run_info["loss_token_share"])
        else:
            lo, hi = rho[c[-2:]]
            assert lo < run_info["loss_token_share"] < hi, (c, run_info["loss_token_share"])
        if cond.needs_scores:  # only QD conditions use the copy-check definition; entropy and KL do not
            assert run_info["mask_definition"] == (decision["definition"] if "qd" in (cond.score, cond.boost) else None), c
    share = {c: json.loads((runs / "main" / f"{c}_s0" / "run.json").read_text())["loss_token_share"]
             for c in conds}
    assert abs(share["qd20"] - share["rand20"]) < 1e-9 or decision["definition"] == "qd_nocopy"
    assert share["qd50"] > share["qd20"]
    if "ent20" in conds:  # entropy does not exclude copied tokens: same count as random 20%, different tokens
        assert abs(share["ent20"] - share["rand20"]) < 1e-9
        assert share["qd10"] < share["qd20"] < share["qd50"] < share["qd80"]
    merged = (tmp_path / "tmp" / tag if tag else tmp_path / "tmp") / "merged"
    assert not merged.exists() or not any(merged.iterdir())

    out = run("scripts/summarize.py")
    assert "Full SFT" in out and "QD top 20%" in out
    assert "QD top 20% within entropy top 40%" in out and "Position-level QD (KL) top 20%" in out  # conditions outside the config are included
    assert "Seed 2" in out
    assert (runs / "summary.md").exists()
    # SFT has seeds 0 and 2, the others only seed 0: "vs SFT" pairs seed 0 and does not use SFT's mean over both seeds
    S = json.loads((runs / "summary.json").read_text())["conditions"]
    assert S["sft"]["seeds"] == [0, 2] and S["sft"]["gsm8k_delta_vs_sft"] is None
    for c in conds:
        if c == "sft":
            continue
        assert S[c]["delta_seeds"] == [0], c
        assert abs(S[c]["gsm8k_delta_vs_sft"] - (S[c]["gsm8k_acc"]["0"] - S["sft"]["gsm8k_acc"]["0"])) < 1e-12, c
    # Table of the higher limit: only re-evaluated conditions, paired on seed 0
    assert "GSM8K generation limit 8 → 16 tokens" in out
    L = json.loads((runs / "summary.json").read_text())["long_eval"]["16"]
    assert set(L) == {"sft", "qd20"} and L["qd20"]["delta_seeds"] == [0] and L["sft"]["delta_vs_sft_long"] is None
    assert abs(L["qd20"]["acc_short"] - S["qd20"]["gsm8k_acc"]["0"]) < 1e-12
    assert "long" in json.loads((runs / "summary.json").read_text())["gpu_hours"]
    # Summarise seed 0 only: writes summary_s0, leaves summary.md alone, and SFT's seed 2 stays out
    full = (runs / "summary.md").read_text()
    out0 = run("scripts/summarize.py", "--seeds", "0")
    assert "Seed 2" not in out0 and "Only seeds 0" in out0 and (runs / "summary.md").read_text() == full
    S0 = json.loads((runs / "summary_s0.json").read_text())
    assert S0["seeds"] == [0] and S0["conditions"]["sft"]["seeds"] == [0]
    assert S0["conditions"]["sft"]["gsm8k_acc_mean"] == S["sft"]["gsm8k_acc"]["0"]
