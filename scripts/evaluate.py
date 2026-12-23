#!/usr/bin/env python
"""Evaluate one model. Uses vLLM by default (a merged directory or the base model); --engine hf uses transformers (slow; for debugging or without vLLM).

    python scripts/evaluate.py --model-dir $QD_TMP/merged/qd20_s0 --out runs/main/qd20_s0/eval \\
        --tasks gsm8k_test,gsm8k_pass8,math500
    python scripts/evaluate.py --out runs/base/eval --tasks gsm8k_dev,gsm8k_test     # the untrained base model
    python scripts/evaluate.py --model-dir ... --out runs/main/qd20_s0/eval_gsm8k1024 --tasks gsm8k_test \
        --gsm8k-max-tokens 1024                                                       # re-evaluation with a higher limit

Tasks:
    gsm8k_dev    500 development problems, greedy (only used to choose the learning rate)
    gsm8k_test   1319 test problems, greedy (main metric), with error types
    gsm8k_pass8  8 samples per test problem (temperature 0.7, top-p 0.95): pass@8, pass@1, maj@8
    math500      MATH-500, greedy (out of distribution)
    smallmath    SmallMath, 600 competition problems from 2026 with integer answers, greedy, also by difficulty level (6 levels)

Output: <out>/<task>.jsonl (outputs and grades per problem), <out>/metrics.json (summary; tasks already in it are skipped)
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdmask import answer, errors, runinfo, stats  # noqa: E402
from qdmask import data as qdata  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.modeling import load_tokenizer  # noqa: E402
from qdmask.paths import model_dir as get_model_dir  # noqa: E402

TASKS = {
    "gsm8k_dev": {"split": "dev", "kind": "gsm8k", "sample": False},
    "gsm8k_test": {"split": "test", "kind": "gsm8k", "sample": False},
    "gsm8k_pass8": {"split": "test", "kind": "gsm8k", "sample": True},
    "math500": {"split": "math500", "kind": "math", "sample": False},
    "smallmath": {"split": "smallmath", "kind": "math", "sample": False},
}


class VllmEngine:
    def __init__(self, model_dir: Path, ecfg: dict, stop_ids: list[int]):
        # Do not use flashinfer's top-k/top-p sampler: it compiles with nvcc on first use and vLLM fails to start if the CUDA
        # toolchain does not match exactly. vLLM's own sampler needs no compilation; greedy decoding is unaffected.
        # Must be set before vLLM starts, because the engine process inherits this environment variable.
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        from vllm import LLM

        self.stop_ids = stop_ids
        kw = dict(
            model=str(model_dir), dtype="bfloat16", max_model_len=ecfg["max_model_len"],
            gpu_memory_utilization=ecfg["vllm_gpu_util"], seed=0,
            limit_mm_per_prompt={"image": 0, "video": 0},
        )
        try:
            self.llm = LLM(**kw, language_model_only=True)  # do not load the vision encoder
        except TypeError as e:
            if "language_model_only" not in str(e):
                raise
            self.llm = LLM(**kw)

    def generate(self, prompts, *, n, temperature, top_p, max_tokens, seed):
        from vllm import SamplingParams

        sp = SamplingParams(
            n=n, temperature=temperature, top_p=top_p if temperature > 0 else 1.0, max_tokens=max_tokens,
            stop_token_ids=self.stop_ids, seed=seed if temperature > 0 else None, skip_special_tokens=True,
        )
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], sp)
        return [[{"text": o.text, "n_tokens": len(o.token_ids), "finish": o.finish_reason} for o in out.outputs]
                for out in outs]


class HfEngine:
    def __init__(self, model_dir: Path, adapter: Path | None, stop_ids: list[int], pad_id: int, batch_size: int, tok):
        from qdmask.modeling import load_lm

        self.model, _ = load_lm(model_dir)
        if adapter:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter))
        self.model.eval()
        self.stop_ids, self.pad_id, self.bs, self.tok = stop_ids, pad_id, batch_size, tok

    def generate(self, prompts, *, n, temperature, top_p, max_tokens, seed):
        import torch

        torch.manual_seed(seed)
        dev = next(self.model.parameters()).device
        flat = [p for p in prompts for _ in range(n)]
        res = []
        for s in range(0, len(flat), self.bs):
            chunk = flat[s : s + self.bs]
            L = max(len(p) for p in chunk)
            ids = torch.tensor([[self.pad_id] * (L - len(p)) + p for p in chunk], device=dev)
            attn = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in chunk], device=dev)
            with torch.inference_mode():
                gen = self.model.generate(
                    input_ids=ids, attention_mask=attn, max_new_tokens=max_tokens, do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None, top_p=top_p if temperature > 0 else None,
                    eos_token_id=self.stop_ids, pad_token_id=self.pad_id,
                )
            for row in gen[:, L:].tolist():
                cut = next((i for i, t in enumerate(row) if t in self.stop_ids), None)
                toks = row if cut is None else row[:cut]
                res.append({"text": self.tok.decode(toks, skip_special_tokens=True), "n_tokens": len(toks) + (cut is not None),
                            "finish": "length" if cut is None else "stop"})
        return [res[i * n : (i + 1) * n] for i in range(len(prompts))]


def judge(kind: str, text: str, gold: str) -> tuple[str | None, bool, bool]:
    if kind == "gsm8k":
        pred, fmt = answer.extract_gsm8k(text)
        return pred, fmt, answer.gsm8k_correct(pred, gold)
    pred, fmt = answer.extract_math(text)
    return pred, fmt, answer.math_correct(pred, gold)


def run_task(engine, enc, recs, spec, ecfg) -> tuple[list[dict], dict]:
    k = ecfg["pass_k"] if spec["sample"] else 1
    temp = ecfg["temperature"] if spec["sample"] else 0.0
    max_tokens = ecfg["gsm8k_max_tokens"] if spec["kind"] == "gsm8k" else ecfg["math_max_tokens"]
    prompts = [enc.prompt_ids(r["question"]) for r in recs]
    timer = runinfo.Timer()
    gens = engine.generate(prompts, n=k, temperature=temp, top_p=ecfg["top_p"], max_tokens=max_tokens,
                           seed=ecfg["sample_seed"])
    seconds = timer.seconds()

    rows = []
    for r, outs in zip(recs, gens):
        gold = r["gold"] if spec["kind"] == "gsm8k" else r["answer"]
        judged = []
        for o in outs:
            pred, fmt, ok = judge(spec["kind"], o["text"], gold)
            judged.append({**o, "pred": pred, "format_ok": fmt, "correct": ok})
        row = {"idx": r["idx"], "gold": gold, "outputs": judged}
        if spec["kind"] == "gsm8k" and not spec["sample"]:
            o = judged[0]
            row["category"] = errors.classify(o["text"], correct=o["correct"], pred=o["pred"], finish_reason=o["finish"])
        if spec["kind"] == "math":
            row["level"] = r["level"]
        rows.append(row)

    n = len(rows)
    flat = [o for r in rows for o in r["outputs"]]
    m = {
        "n": n,
        "samples_per_problem": k,
        "mean_gen_tokens": sum(o["n_tokens"] for o in flat) / len(flat),
        "gen_tokens_total": sum(o["n_tokens"] for o in flat),
        "format_ok": sum(o["format_ok"] for o in flat) / len(flat),
        "truncated": sum(o["finish"] == "length" for o in flat) / len(flat),
        "max_tokens": max_tokens,
        "seconds": seconds,
    }
    if spec["sample"]:
        m["pass@k"] = sum(stats.pass_at_k(k, sum(o["correct"] for o in r["outputs"]), k) for r in rows) / n
        m["pass@1"] = sum(o["correct"] for o in flat) / len(flat)
        maj = 0
        for r in rows:
            vote = stats.majority([o["pred"] for o in r["outputs"]])
            maj += answer.gsm8k_correct(vote, r["gold"]) if spec["kind"] == "gsm8k" else answer.math_correct(vote, r["gold"])
        m["maj@k"] = maj / n
    else:
        m["acc"] = sum(r["outputs"][0]["correct"] for r in rows) / n
    if "category" in rows[0]:
        m["error_split"] = dict(Counter(r["category"] for r in rows))
    if spec["kind"] == "math":
        by = {}
        for r in rows:
            by.setdefault(r["level"], []).append(r["outputs"][0]["correct"])
        m["acc_by_level"] = {str(lv): sum(v) / len(v) for lv, v in sorted(by.items())}
    return rows, m


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=None, help="merged model directory; default: the base model")
    ap.add_argument("--adapter", type=Path, default=None, help="only with --engine hf: attach LoRA directly without merging")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tasks", default="gsm8k_test,gsm8k_pass8,math500")
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems of each task (debugging)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--force", action="store_true", help="run tasks again even if results exist")
    ap.add_argument("--gsm8k-max-tokens", type=int, default=None,
                    help="override the GSM8K generation limit of the config (for re-evaluation; write to a different --out directory)")
    args = ap.parse_args(argv)
    cfg = activate_config(args.config)
    ecfg = dict(cfg["eval"])
    if args.gsm8k_max_tokens is not None:
        if args.gsm8k_max_tokens >= ecfg["max_model_len"]:
            raise SystemExit(f"--gsm8k-max-tokens {args.gsm8k_max_tokens} must be below eval.max_model_len {ecfg['max_model_len']} (the question needs room too)")
        ecfg["gsm8k_max_tokens"] = args.gsm8k_max_tokens
    tasks = [t for t in args.tasks.split(",") if t]
    for t in tasks:
        if t not in TASKS:
            raise SystemExit(f"Unknown task {t}; choose from: {', '.join(TASKS)}")
    if args.adapter and args.engine != "hf":
        raise SystemExit("--adapter works only with --engine hf; for vLLM run merge_lora.py first")

    mdir = Path(args.model_dir) if args.model_dir else get_model_dir(None)
    metrics_path = args.out / "metrics.json"
    metrics = runinfo.read_json(metrics_path, {})
    todo = [t for t in tasks if args.force or t not in metrics]
    if not todo:
        print(f"[eval] all of {tasks} already evaluated in {args.out}, skipping")
        return

    tok = load_tokenizer(mdir)
    enc = qdata.Encoder(tok)
    load_timer = runinfo.Timer()
    if args.engine == "vllm":
        engine = VllmEngine(mdir, ecfg, enc.stop_ids())
    else:
        engine = HfEngine(mdir, args.adapter, enc.stop_ids(), enc.pad_id, ecfg["hf_batch_size"], tok)
    load_seconds = load_timer.seconds()

    for t in todo:
        spec = TASKS[t]
        recs = qdata.load_split(spec["split"])
        if args.limit:
            recs = recs[: args.limit]
        rows, m = run_task(engine, enc, recs, spec, ecfg)
        m.update({"engine": args.engine, "model_dir": str(mdir), "adapter": str(args.adapter) if args.adapter else None,
                  "limit": args.limit, "created": runinfo.now(), **runinfo.gpu_info()})
        qdata.write_jsonl(args.out / f"{t}.jsonl", rows)
        metrics[t] = m
        metrics["_load_seconds"] = metrics.get("_load_seconds", 0) + load_seconds
        load_seconds = 0
        metrics["_versions"] = runinfo.versions()
        runinfo.write_json(metrics_path, metrics)
        main_key = "pass@k" if spec["sample"] else "acc"
        print(f"[eval] {t}: {main_key}={m[main_key]:.4f}  format ok {m['format_ok']:.3f}  truncated {m['truncated']:.3f}  "
              f"mean {m['mean_gen_tokens']:.0f} tokens  {m['seconds']:.0f} s")


if __name__ == "__main__":
    main()
