#!/usr/bin/env python
"""Let a stronger model (the teacher) write solutions for the GSM8K training problems, to replace the human-written ones.

Why: GSM8K's human solutions are much shorter than the model's own (92 tokens on average). After SFT on them the model also writes
93 tokens, loses its habit of reading the question and planning, and scores below the untrained base model (first round and 0.8B sweep).
Here a stronger instruction model of the same family (Qwen3.5-4B, thinking mode off) writes the solutions; only correct ones are kept.

    modelscope download --model Qwen/Qwen3.5-4B --local_dir $QD_WORK/models/Qwen3.5-4B
    python scripts/gen_teacher.py --config configs/qwen35_0.8b_4090_teacher.yaml \\
        --teacher-dir $QD_WORK/models/Qwen3.5-4B

Method:
  1. Decode every training problem (without the development set) greedily once.
  2. If the answer is wrong, "#### <answer>" is missing or the output is truncated, sample up to --retries times (temperature 0.7)
     and keep the first correct one.
  3. The solution is the reasoning before "####" plus "#### <gold answer>" (qdmask.data.teacher_solution).
  4. Problems with no correct output are dropped.
Output (tag = data.train_solutions in the config):
  data/processed/train_<tag>.jsonl          idx, question, solution, gold, attempt, n_tokens (counted with the student tokenizer)
  data/processed/train_<tag>.summary.json   coverage, lengths, time, teacher, prompt
Skipped if the file exists (the training data is generated once; use --force to redo it).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from qdmask import data as qdata  # noqa: E402
from qdmask import runinfo  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.modeling import load_tokenizer  # noqa: E402
from qdmask.paths import model_dir as get_model_dir  # noqa: E402

INSTRUCTION = (
    "Solve the following math problem step by step. Explain your reasoning in plain text "
    "(no LaTeX, no Markdown headings). On the last line, write the final answer as "
    '"#### <number>" with just the number.\n\n{question}'
)


def teacher_prompt(tok, question: str) -> str:
    """Teacher prompt: the official chat template with thinking mode off (Qwen3.5 instruction models think at length by default)."""
    return tok.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION.format(question=question)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def pick(outputs: list[dict], gold: str) -> tuple[str, int] | None:
    """Return (training solution, output tokens) of the first output that is correct and not truncated."""
    for o in outputs:
        if o["finish"] != "stop":
            continue
        sol = qdata.teacher_solution(o["text"], gold)
        if sol is not None:
            return sol, o["n_tokens"]
    return None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="a config with data.train_solutions set, e.g. configs/qwen35_0.8b_4090_teacher.yaml configs/qwen35_0.8b_4090_teacher.yaml")
    ap.add_argument("--teacher-dir", type=Path, required=True)
    ap.add_argument("--max-tokens", type=int, default=512, help="same as the GSM8K generation limit in evaluation")
    ap.add_argument("--retries", type=int, default=4, help="samples to draw if the greedy output is wrong")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="only the first N problems (debugging); not written to the real file")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)

    cfg = activate_config(args.config)
    tag = qdata.train_solutions_tag(cfg)
    if not tag:
        raise SystemExit("The config has no data.train_solutions: use --config configs/qwen35_0.8b_4090_teacher.yaml")
    out = qdata.teacher_path(tag) if not args.limit else qdata.processed_path(f"train_{tag}.limit{args.limit}.jsonl")
    summary_path = out.with_suffix(".summary.json")
    if out.exists() and not args.force:
        print(f"[teacher] {out} already exists, skipping (generated once; use --force to redo it)")
        return
    if not (args.teacher_dir / "config.json").exists():
        raise SystemExit(f"{args.teacher_dir} has no config.json; is the teacher download complete?")

    recs = sorted(qdata.load_split("train"), key=lambda r: r["idx"])  # training part only; the development set is used only to choose the learning rate
    if args.limit:
        recs = recs[: args.limit]
    tok = load_tokenizer(args.teacher_dir)
    student_tok = load_tokenizer(get_model_dir())
    prompts = [tok(teacher_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"] for r in recs]
    print(f"[teacher] {len(recs)} training problems; teacher {args.teacher_dir}; example prompt:\n{teacher_prompt(tok, recs[0]['question'])}")

    from evaluate import VllmEngine  # same vLLM settings (language model only, no flashinfer sampler)

    engine = VllmEngine(args.teacher_dir, cfg["eval"], qdata.Encoder(tok).stop_ids())
    timer = runinfo.Timer()
    gens = engine.generate(prompts, n=1, temperature=0.0, top_p=1.0, max_tokens=args.max_tokens, seed=args.seed)
    chosen: dict[int, tuple[str, int, str]] = {}
    for i, (r, outs) in enumerate(zip(recs, gens)):
        got = pick(outs, r["gold"])
        if got:
            chosen[i] = (*got, "greedy")
    greedy_ok = len(chosen)
    truncated = sum(o[0]["finish"] != "stop" for o in gens)
    print(f"[teacher] greedy: {greedy_ok}/{len(recs)} correct ({greedy_ok / len(recs):.1%}), {truncated} truncated")

    todo = [i for i in range(len(recs)) if i not in chosen]
    if todo and args.retries > 0:
        gens2 = engine.generate([prompts[i] for i in todo], n=args.retries, temperature=cfg["eval"]["temperature"],
                                top_p=cfg["eval"]["top_p"], max_tokens=args.max_tokens, seed=args.seed + 1)
        for i, outs in zip(todo, gens2):
            got = pick(outs, recs[i]["gold"])
            if got:
                chosen[i] = (*got, "sample")
    seconds = timer.seconds()

    rows = []
    for i in sorted(chosen):
        r = recs[i]
        sol, teacher_tokens, attempt = chosen[i]
        n_student = len(student_tok(sol, add_special_tokens=False)["input_ids"])
        rows.append({"idx": r["idx"], "question": r["question"], "solution": sol, "gold": r["gold"],
                     "attempt": attempt, "n_tokens": n_student, "teacher_tokens": teacher_tokens})
    tmp = out.with_suffix(".jsonl.tmp")
    qdata.write_jsonl(tmp, rows)
    tmp.replace(out)

    human = [len(student_tok(r["solution"], add_special_tokens=False)["input_ids"]) for r in recs]
    lens = [r["n_tokens"] for r in rows]
    summary = {
        "created": runinfo.now(), "tag": tag, "teacher_dir": str(args.teacher_dir), "instruction": INSTRUCTION,
        "max_tokens": args.max_tokens, "retries": args.retries, "seed": args.seed, "limit": args.limit,
        "n_train": len(recs), "n_kept": len(rows), "kept_greedy": greedy_ok, "kept_sample": len(rows) - greedy_ok,
        "dropped": len(recs) - len(rows), "greedy_truncated": truncated, "coverage": len(rows) / len(recs),
        "student_tokens": {"mean": statistics.mean(lens), "median": statistics.median(lens),
                           "p95": sorted(lens)[int(0.95 * (len(lens) - 1))], "max": max(lens)} if lens else None,
        "human_tokens_mean": statistics.mean(human), "seconds": round(seconds, 1),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    runinfo.write_json(summary_path, summary)
    print(f"[teacher] kept {len(rows)}/{len(recs)} ({summary['coverage']:.1%}; {greedy_ok} greedy, "
          f"{len(rows) - greedy_ok} sampled), mean length {summary['student_tokens']['mean']:.0f} tokens"
          f" (human solutions {summary['human_tokens_mean']:.0f}), {seconds / 60:.1f} minutes → {out}")
    for r in random.Random(0).sample(rows, min(2, len(rows))):
        print(f"\n----- example idx={r['idx']} ({r['attempt']}, {r['n_tokens']} tokens) -----\n{r['question']}\n>>>\n{r['solution']}")


if __name__ == "__main__":
    main()
