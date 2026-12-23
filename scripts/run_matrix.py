#!/usr/bin/env python
"""Run the experiments phase by phase. Every step (train, merge, evaluate) is its own subprocess, so GPU memory is fully released
in between. Finished steps are skipped: after an interruption, run the same command again.

    python scripts/run_matrix.py --phase probe    # throughput: 30 SFT steps + merge check + base model on gsm8k_test; estimates GPU hours
    python scripts/run_matrix.py --phase base     # the untrained base model: development set + all main evaluation tasks
    python scripts/run_matrix.py --phase sweep    # full SFT x 4 learning rates (seed 0); picks the best on the development set
    python scripts/run_matrix.py --phase main     # all conditions in the config: first every condition with seed 0, then seed 1
    python scripts/run_matrix.py --phase main --only qd20,sft --seeds 0   # only some of them
    python scripts/run_matrix.py --phase long --only qd20,sft --seeds 0,1 --gsm8k-max-tokens 1024
        # no retraining: evaluate trained models on GSM8K again with a higher limit, into runs/main/<name>/eval_gsm8k1024/

Before starting, it checks that no other process is using the GPU memory.
Logs of every step are in runs/<phase>/<name>/logs/, times in runs/ledger.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from qdmask import conditions, runinfo  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.paths import runs_dir, scores_dir, tmp_dir  # noqa: E402

PY = sys.executable
SCRIPTS = ROOT / "scripts"


def main_tasks(cfg: dict) -> list[str]:
    """Tasks of the main evaluation; the default is the three tasks of the first (2B) round."""
    return list(cfg["main"].get("eval_tasks", ["gsm8k_test", "gsm8k_pass8", "math500"]))


def sweep_tasks(cfg: dict) -> list[str]:
    """Tasks of the learning-rate sweep. The first must be gsm8k_dev (the only one used to choose); the rest are just recorded."""
    tasks = list(cfg["sweep"].get("eval_tasks", ["gsm8k_dev"]))
    if tasks[0] != "gsm8k_dev":
        raise SystemExit("The first entry of sweep.eval_tasks must be gsm8k_dev")
    return tasks


def child_env() -> dict:
    return dict(os.environ, PYTHONUNBUFFERED="1")


def ledger(entry: dict) -> None:
    p = runs_dir() / "ledger.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({**entry, "ts": runinfo.now()}, ensure_ascii=False) + "\n")


def sh(cmd: list[str], log: Path, *, phase: str, run: str, step: str) -> float:
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[matrix] {phase}/{run}/{step}: {' '.join(cmd[1:])}", flush=True)
    timer = runinfo.Timer()
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {runinfo.now()} {' '.join(cmd)}\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=child_env())
        for line in p.stdout:
            f.write(line)
            if line.startswith(("[", "Traceback", "RuntimeError", "SystemExit")) or "Error" in line:
                print("   " + line.rstrip(), flush=True)
        code = p.wait()
    secs = timer.seconds()
    ledger({"phase": phase, "run": run, "step": step, "seconds": secs, "ok": code == 0})
    if code != 0:
        raise SystemExit(f"[matrix] {phase}/{run}/{step} failed (exit code {code}), log: {log}")
    return secs


def gpu_busy_gb() -> float | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split()
        return float(out[0]) / 1024 if out else None
    except Exception:  # noqa: BLE001
        return None


def check_gpu(allow_busy: bool) -> None:
    used = gpu_busy_gb()
    if used is not None and used > 2 and not allow_busy:
        raise SystemExit(
            f"[matrix] {used:.1f} GB of GPU memory is already in use. "
            "Stop the other process, or pass --allow-busy-gpu if that is fine."
        )


def train_and_eval(phase: str, out: Path, cond: str, seed: int, lr: float, tasks: list[str], args,
                   extra_train: list[str] | None = None) -> None:
    run = out.name
    logs = out / "logs"
    if not (out / "DONE").exists():
        sh([PY, str(SCRIPTS / "train.py"), "--cond", cond, "--seed", str(seed), "--lr", repr(lr), "--out", str(out),
            *(extra_train or [])], logs / "train.log", phase=phase, run=run, step="train")
    metrics = runinfo.read_json(out / "eval" / "metrics.json", {})
    missing = [t for t in tasks if t not in metrics]
    if not missing:
        return
    merge_and_eval(phase, out, out / "eval", missing, args)


def merge_and_eval(phase: str, out: Path, eval_out: Path, tasks: list[str], args, extra_eval: list[str] | None = None,
                   record: Path | None = None) -> None:
    """Merge LoRA -> evaluate -> delete the merged model. record: where to store the merge record (re-evaluation must not overwrite merge.json)."""
    run = out.name
    logs = out / "logs"
    merged = tmp_dir() / "merged" / f"{phase}_{run}"
    tag = "" if eval_out.name == "eval" else f"_{eval_out.name}"
    sh([PY, str(SCRIPTS / "merge_lora.py"), "--run", str(out), "--out", str(merged), "--verify",
        *(["--record", str(record)] if record else [])],
       logs / f"merge{tag}.log", phase=phase, run=run, step="merge")
    try:
        sh([PY, str(SCRIPTS / "evaluate.py"), "--model-dir", str(merged), "--out", str(eval_out),
            "--tasks", ",".join(tasks), "--engine", args.eval_engine, *(extra_eval or [])],
           logs / f"eval{tag}.log", phase=phase, run=run, step="eval")
    finally:
        if not args.keep_merged:
            shutil.rmtree(merged, ignore_errors=True)


def long_eval_dir(n: int) -> str:
    return f"eval_gsm8k{n}"


def lr_tag(lr: float) -> str:
    return f"{lr:.0e}".replace("e-0", "e-")


# --------------------------------------------------------------------------- #
def phase_probe(cfg, args) -> None:
    pdir = runs_dir() / "probe"
    tdir = pdir / "train"
    lr = args.lr or 2e-4
    steps = args.probe_steps
    if not (tdir / "run.json").exists():
        sh([PY, str(SCRIPTS / "train.py"), "--cond", "sft", "--seed", "0", "--lr", repr(lr), "--out", str(tdir),
            "--max-steps", str(steps)], pdir / "logs" / "train.log", phase="probe", run="train", step="train")
    merged = tmp_dir() / "merged" / "probe"
    if not (tdir / "merge.json").exists():
        sh([PY, str(SCRIPTS / "merge_lora.py"), "--run", str(tdir), "--out", str(merged), "--verify"],
           pdir / "logs" / "merge.log", phase="probe", run="train", step="merge")
        shutil.rmtree(merged, ignore_errors=True)
    sh([PY, str(SCRIPTS / "evaluate.py"), "--out", str(runs_dir() / "base" / "eval"), "--tasks", "gsm8k_test",
        "--engine", args.eval_engine],
       pdir / "logs" / "eval.log", phase="probe", run="base", step="eval")

    run = runinfo.read_json(tdir / "run.json")
    mj = runinfo.read_json(tdir / "merge.json")
    em = runinfo.read_json(runs_dir() / "base" / "eval" / "metrics.json")
    per_step_tokens = run["tokens_seen"] / run["steps"]
    train_h = per_step_tokens * run["total_steps_planned"] / run["tokens_per_s"] / 3600
    merge_h = (mj["merge_seconds"] + mj.get("verify_seconds", 0)) / 3600
    g = em["gsm8k_test"]
    load_h = em.get("_load_seconds", 60) / 3600
    test_h = g["seconds"] / 3600
    # pass@8: 8 times the generation; vLLM is more efficient with larger batches, so 8x is a safe upper bound
    # MATH-500: 0.38 times the 1319 problems, and outputs assumed twice as long
    pass8_h = 8 * test_h
    math_h = 0.38 * 2 * test_h
    dev_h = 500 / 1319 * test_h
    eval_main_h = load_h + test_h + pass8_h + math_h
    eval_dev_h = load_h + dev_h
    n_sweep = len(cfg["sweep"]["lrs"])
    n_main = len(cfg["main"]["conditions"]) * len(cfg["main"]["seeds"])
    est = {
        "measured": {
            "probe_steps": run["steps"], "tokens_per_s": run["tokens_per_s"], "peak_mem_gb": run["peak_mem_gb"],
            "tokens_per_step": per_step_tokens, "total_steps_per_run": run["total_steps_planned"],
            "merge_verify_seconds": mj["merge_seconds"] + mj.get("verify_seconds", 0),
            "gsm8k_test_seconds": g["seconds"], "vllm_load_seconds": em.get("_load_seconds"),
            "base_gsm8k_test_acc": g["acc"], "fast_path": run.get("fast_path"), "gpu": run.get("gpu"),
        },
        "hours_per_run": {"train": train_h, "merge_verify": merge_h, "eval_main": eval_main_h, "eval_dev": eval_dev_h},
        "hours_by_phase": {
            "sweep": n_sweep * (train_h + merge_h + eval_dev_h),
            "base": load_h + dev_h + test_h + pass8_h + math_h,
            "main": n_main * (train_h + merge_h + eval_main_h),
        },
    }
    est["hours_by_phase"]["reproduce_main"] = est["hours_by_phase"]["main"]
    est["hours_total"] = sum(est["hours_by_phase"].values())
    runinfo.write_json(pdir / "estimate.json", est)
    print("\n[probe] measured: " + json.dumps(est["measured"], ensure_ascii=False))
    print(f"[probe] per run: training ≈ {train_h:.2f} h, merge + check ≈ {merge_h:.2f} h, main evaluation ≈ {eval_main_h:.2f} h")
    for k, v in est["hours_by_phase"].items():
        print(f"[probe]   {k:15s} ≈ {v:.1f} GPU GPU hours")
    print(f"[probe] total ≈ {est['hours_total']:.1f} GPU hours → {pdir / 'estimate.json'}")


def phase_base(cfg, args) -> None:
    out = runs_dir() / "base" / "eval"
    metrics = runinfo.read_json(out / "metrics.json", {})
    missing = [t for t in ["gsm8k_dev", *main_tasks(cfg)] if t not in metrics]
    if missing:
        sh([PY, str(SCRIPTS / "evaluate.py"), "--out", str(out), "--tasks", ",".join(missing), "--engine", args.eval_engine],
           runs_dir() / "base" / "logs" / "eval.log", phase="base", run="base", step="eval")


def choose_lr(cfg) -> dict:
    rows = []
    for lr in cfg["sweep"]["lrs"]:
        m = runinfo.read_json(runs_dir() / "sweep" / f"sft_lr{lr_tag(lr)}_s{cfg['sweep']['seed']}" / "eval" / "metrics.json")
        if not m or "gsm8k_dev" not in m:
            raise SystemExit(f"No development-set result yet for learning rate {lr}")
        rows.append({"lr": lr, "dev_acc": m["gsm8k_dev"]["acc"]})
    best = max(rows, key=lambda r: (round(r["dev_acc"], 6), -r["lr"]))  # ties go to the smaller learning rate
    return {"lr": best["lr"], "dev_acc": best["dev_acc"], "all": rows, "rule": "highest greedy accuracy on the development set; ties go to the smaller one", "created": runinfo.now()}


def phase_sweep(cfg, args) -> None:
    seed = cfg["sweep"]["seed"]
    for lr in cfg["sweep"]["lrs"]:
        out = runs_dir() / "sweep" / f"sft_lr{lr_tag(lr)}_s{seed}"
        train_and_eval("sweep", out, "sft", seed, lr, sweep_tasks(cfg), args)
    chosen = choose_lr(cfg)
    path = runs_dir() / "sweep" / "chosen_lr.json"
    old = runinfo.read_json(path)
    if old and old["lr"] != chosen["lr"]:
        raise SystemExit(f"{path} already fixes lr={old['lr']}, but the sweep now gives {chosen['lr']}. Delete the file by hand if you mean to change it.")
    runinfo.write_json(path, chosen)
    print("[sweep] " + "  ".join(f"lr={r['lr']:g}: {r['dev_acc']:.3f}" for r in chosen["all"]))
    print(f"[sweep] chose lr={chosen['lr']:g} (development set {chosen['dev_acc']:.3f}) → {path}")


def phase_main(cfg, args) -> None:
    chosen = runinfo.read_json(runs_dir() / "sweep" / "chosen_lr.json")
    lr = args.lr or (chosen and chosen["lr"])
    if not lr:
        raise SystemExit("No learning rate chosen yet: run --phase sweep first or pass --lr")
    conds = args.only.split(",") if args.only else cfg["main"]["conditions"]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["main"]["seeds"]
    if any(conditions.get(c).needs_scores for c in conds) and not (scores_dir() / "copy_check.json").exists():
        raise SystemExit("The QD conditions need the copy-check decision: run scripts/copy_check.py first")
    failed = []
    for seed in seeds:
        for c in conds:
            try:
                train_and_eval("main", runs_dir() / "main" / f"{c}_s{seed}", c, seed, lr, main_tasks(cfg), args)
            except SystemExit as e:
                if not args.keep_going:
                    raise
                print(f"[main] {c}_s{seed} failed, moving on: {e}", flush=True)
                failed.append(f"{c}_s{seed}")
    if failed:
        raise SystemExit(f"[main] these failed (run the same command again to resume): {', '.join(failed)}")
    print("[main] done. Summary: python scripts/summarize.py")


def phase_long(cfg, args) -> None:
    """No retraining: evaluate trained main models on the test set again with a higher GSM8K generation limit."""
    if not args.only:
        raise SystemExit("--phase long needs --only")
    n = args.gsm8k_max_tokens
    if n is None or n <= cfg["eval"]["gsm8k_max_tokens"]:
        raise SystemExit(f"--phase long needs --gsm8k-max-tokens larger than {cfg['eval']['gsm8k_max_tokens']}, the limit in the config")
    conds = args.only.split(",")
    for c in conds:
        conditions.get(c)
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else cfg["main"]["seeds"]
    failed = []
    for seed in seeds:
        for c in conds:
            out = runs_dir() / "main" / f"{c}_s{seed}"
            eout = out / long_eval_dir(n)
            if "gsm8k_test" in runinfo.read_json(eout / "metrics.json", {}):
                continue
            try:
                if not (out / "DONE").exists():
                    raise SystemExit(f"[long] {out.name} is not trained yet: run --phase main first")
                merge_and_eval("long", out, eout, ["gsm8k_test"], args, ["--gsm8k-max-tokens", str(n)],
                               record=eout / "merge.json")
            except SystemExit as e:
                if not args.keep_going:
                    raise
                print(f"[long] {c}_s{seed} failed, moving on: {e}", flush=True)
                failed.append(f"{c}_s{seed}")
    if failed:
        raise SystemExit(f"[long] these failed (run the same command again to resume): {', '.join(failed)}")
    print("[long] done. Summary: python scripts/summarize.py")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["probe", "base", "sweep", "main", "long"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--lr", type=float, default=None, help="probe learning rate for probe, or override it for main")
    ap.add_argument("--only", default=None, help="mainmain / long: only these conditions, comma-separated")
    ap.add_argument("--seeds", default=None, help="mainmain / long: only these seeds, comma-separated")
    ap.add_argument("--keep-going", action="store_true", help="main / long: if a run fails, go on with the next (for unattended runs)")
    ap.add_argument("--gsm8k-max-tokens", type=int, default=None, help="longlong: generation limit for the GSM8K re-evaluation")
    ap.add_argument("--probe-steps", type=int, default=30)
    ap.add_argument("--keep-merged", action="store_true", help="keep merged models after evaluation")
    ap.add_argument("--allow-busy-gpu", action="store_true")
    ap.add_argument("--eval-engine", choices=["vllm", "hf"], default="vllm", help="hf: without vLLM (much slower; only if vLLM does not work)")
    args = ap.parse_args(argv)
    cfg = activate_config(args.config)  # written to QD_CONFIG so child processes use it too
    check_gpu(args.allow_busy_gpu)
    {"probe": phase_probe, "base": phase_base, "sweep": phase_sweep, "main": phase_main,
     "long": phase_long}[args.phase](cfg, args)


if __name__ == "__main__":
    main()
