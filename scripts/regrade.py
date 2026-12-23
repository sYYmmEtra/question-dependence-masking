#!/usr/bin/env python
"""Grade the saved MATH-500 and SmallMath answers again with the current grader (qdmask/answer.py). No model is run.

Needed after a change to the grader: updates "correct" in the per-problem files and the accuracies in metrics.json, and
writes every changed grade to regraded.csv in the runs directory. Run scripts/summarize.py afterwards.

    QD_RUNS=results python scripts/regrade.py --dry-run   # count the changes only
    QD_RUNS=results python scripts/regrade.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import math_verify  # noqa: E402, F401 -- without it the grader would silently fall back to comparing strings

from qdmask import answer  # noqa: E402
from qdmask import data as qdata  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.paths import runs_dir  # noqa: E402

TASKS = ("math500", "smallmath")
grade = lru_cache(None)(answer.math_correct)


def save(path: Path, rows: list[dict]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    path.write_bytes(gzip.compress(text, 9, mtime=0) if path.suffix == ".gz" else text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    activate_config(args.config)
    root, changes = runs_dir(), []
    for mpath in sorted(root.glob("**/eval/metrics.json")):
        metrics, touched = json.loads(mpath.read_text(encoding="utf-8")), False
        for task in TASKS:
            path = qdata.find_jsonl(mpath.parent / f"{task}.jsonl")
            if path is None:
                continue
            rows, by_level, n = qdata.read_jsonl(path), defaultdict(list), len(changes)
            for r in rows:
                for o in r["outputs"]:
                    ok = grade(o["pred"], r["gold"])
                    if ok != o["correct"]:
                        changes.append([str(mpath.parent.parent.relative_to(root)), task, r["idx"], r["gold"], o["pred"], o["correct"], ok])
                        o["correct"] = ok
                by_level[r["level"]].append(r["outputs"][0]["correct"])
            if len(changes) > n:
                touched = True
                metrics[task]["acc"] = sum(map(sum, by_level.values())) / len(rows)
                metrics[task]["acc_by_level"] = {str(k): sum(v) / len(v) for k, v in sorted(by_level.items())}
                if not args.dry_run:
                    save(path, rows)
        if touched and not args.dry_run:
            mpath.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for task in TASKS:
        c = [x for x in changes if x[1] == task]
        print(f"[regrade] {task}: {sum(x[6] for x in c)} wrong -> correct, {sum(not x[6] for x in c)} correct -> wrong")
    if changes and not args.dry_run:
        with open(root / "regraded.csv", "w", encoding="utf-8", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([["run", "task", "idx", "gold", "pred", "before", "after"], *changes])


if __name__ == "__main__":
    main()
