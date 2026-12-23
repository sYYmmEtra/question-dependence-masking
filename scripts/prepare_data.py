#!/usr/bin/env python
"""Download GSM8K and MATH-500, check sha256 (also of SmallMath), clean, and split off the development set. No GPU needed.

    python scripts/fetch_smallmath.py           # first: SmallMath comes from Hugging Face (needs pyarrow)
    python scripts/prepare_data.py              # download to data/raw, write data/processed and data/splits.json
    python scripts/prepare_data.py --raw-dir X  # use raw files already downloaded to X

Output:
    data/raw/{gsm8k_train,gsm8k_test,math500,smallmath}.jsonl   raw files (sha256 must match the values below)
    data/processed/gsm8k_train.jsonl                  7473 rows: idx, question, solution (without <<...>>), gold
    data/processed/gsm8k_test.jsonl                   1319 rows, same fields
    data/processed/math500.jsonl                      500 rows: idx, question, answer, subject, level, unique_id
    data/processed/smallmath.jsonl                    600 rows: idx, question, answer, level, competition, problem_idx
    data/splits.json                                  indices of the 500 development and 6973 training problems
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qdmask import data as qdata  # noqa: E402
from qdmask.config import activate_config  # noqa: E402
from qdmask.paths import data_dir  # noqa: E402

GSM = "openai/grade-school-math@master/grade_school_math/data"
RAW = {
    "gsm8k_train.jsonl": {
        "sha256": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
        "lines": 7473,
        "urls": [
            "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
            f"https://cdn.jsdelivr.net/gh/{GSM}/train.jsonl",
        ],
    },
    "gsm8k_test.jsonl": {
        "sha256": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
        "lines": 1319,
        "urls": [
            "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
            f"https://cdn.jsdelivr.net/gh/{GSM}/test.jsonl",
        ],
    },
    "math500.jsonl": {  # PRM800K's math_splits/test.jsonl, identical to HuggingFaceH4/MATH-500
        "sha256": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
        "lines": 500,
        "urls": [
            "https://hf-mirror.com/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
            "https://media.githubusercontent.com/media/openai/prm800k/main/prm800k/math_splits/test.jsonl",
            "https://huggingface.co/datasets/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
        ],
    },
    "smallmath.jsonl": {  # converted from the official parquet file (24 November 2026) by scripts/fetch_smallmath.py
        "sha256": "d4873c993b4b48d55ab8b18068a28c885451ddc1417b6c6333ba32b03c25ebc6",
        "lines": 600,
        "urls": [],
        "hint": "Run python scripts/fetch_smallmath.py on a machine that can reach Hugging Face, then put smallmath.jsonl into data/raw",
    },
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, spec: dict, raw_dir: Path) -> Path:
    dest = raw_dir / name
    if dest.exists() and sha256(dest) == spec["sha256"]:
        print(f"[data] {name} exists, checksum ok")
        return dest
    tmp = dest.with_suffix(".part")
    for url in spec["urls"]:
        try:
            print(f"[data] downloading {name} ← {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "qdmask-data/0.1"})
            with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            got = sha256(tmp)
            if got == spec["sha256"]:
                tmp.replace(dest)
                return dest
            print(f"[data]   wrong sha256 ({got[:12]}…), trying the next source")
        except Exception as e:  # noqa: BLE001
            print(f"[data]   failed: {type(e).__name__}: {e}")
    tmp.unlink(missing_ok=True)
    if "hint" in spec:
        raise SystemExit(f"{dest} is missing or has the wrong sha256. {spec['hint']}")
    raise SystemExit(f"All sources failed for {name}. Download it elsewhere and pass its directory with --raw-dir.")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=None, help="directory with raw files already downloaded (same names as in data/raw)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = activate_config(args.config)

    raw_dir = data_dir() / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    if args.raw_dir:
        for name in RAW:
            src = args.raw_dir / name
            if src.exists() and src.resolve() != (raw_dir / name).resolve():
                shutil.copy2(src, raw_dir / name)
    paths = {name: fetch(name, spec, raw_dir) for name, spec in RAW.items()}
    for name, spec in RAW.items():
        n = sum(1 for _ in open(paths[name], encoding="utf-8"))
        assert n == spec["lines"], f"{name} has {n} lines, expected {spec['lines']}"

    def gsm(path):
        rows = qdata.read_jsonl(path)
        return [
            {"idx": i, "question": r["question"], "solution": qdata.clean_solution(r["answer"]),
             "gold": qdata.gold_from_solution(r["answer"])}
            for i, r in enumerate(rows)
        ]

    train = gsm(paths["gsm8k_train.jsonl"])
    test = gsm(paths["gsm8k_test.jsonl"])
    math500 = [
        {"idx": i, "question": r["problem"], "answer": r["answer"], "subject": r["subject"],
         "level": r["level"], "unique_id": r["unique_id"]}
        for i, r in enumerate(qdata.read_jsonl(paths["math500.jsonl"]))
    ]
    smallmath = qdata.smallmath_records(qdata.read_jsonl(paths["smallmath.jsonl"]))
    for r in train + test:
        assert "<<" not in r["solution"] and r["solution"].rstrip().split("\n")[-1].startswith("####"), r["idx"]

    qdata.write_jsonl(qdata.processed_path("gsm8k_train.jsonl"), train)
    qdata.write_jsonl(qdata.processed_path("gsm8k_test.jsonl"), test)
    qdata.write_jsonl(qdata.processed_path("math500.jsonl"), math500)
    qdata.write_jsonl(qdata.processed_path("smallmath.jsonl"), smallmath)

    splits_path = data_dir() / "splits.json"
    tr_ids, dev_ids = qdata.make_splits(len(train), cfg["data"]["dev_size"], cfg["data"]["split_seed"])
    splits = {
        "seed": cfg["data"]["split_seed"],
        "dev_size": cfg["data"]["dev_size"],
        "raw_sha256": {name: spec["sha256"] for name, spec in RAW.items()},
        "dev": dev_ids,
        "train": tr_ids,
    }
    if splits_path.exists():
        old = json.loads(splits_path.read_text())
        if old["dev"] != dev_ids:
            raise SystemExit(f"{splits_path} exists with a different development set. The split is frozen; delete the file by hand if you mean to change it.")
    splits_path.write_text(json.dumps(splits))
    print(f"[data] {len(tr_ids)} training, {len(dev_ids)} development, {len(test)} test, {len(math500)} MATH-500, "
          f"{len(smallmath)} SmallMath problems")
    print(f"[data] written to {data_dir()}")


if __name__ == "__main__":
    main()
