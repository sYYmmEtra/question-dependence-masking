#!/usr/bin/env python
"""Download SmallMath (MathArena, released 24 November 2026, 600 problems), check it and convert it to data/raw/smallmath.jsonl.

Run once on a machine that can reach Hugging Face (needs pyarrow).

    python scripts/fetch_smallmath.py                    # download the official parquet file
    python scripts/fetch_smallmath.py --parquet X.parquet  # use a file already downloaded

Source: https://huggingface.co/datasets/MathArena/smallmath (one train split with 600 rows).
Licence: CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike). Used for evaluation only, never for training.
All 18 official fields are kept, in the official order.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARQUET = "data/train-00000-of-00001.parquet"
URLS = [
    f"https://huggingface.co/datasets/MathArena/smallmath/resolve/main/{PARQUET}",
    f"https://hf-mirror.com/datasets/MathArena/smallmath/resolve/main/{PARQUET}",
]
PARQUET_SHA256 = "fb7ef44b6c9aa51a8b498f3c16654424cfe03d5b6b51edb7c2b3f7758bf1641a"  # version of 24 November 2026


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(dest: Path) -> None:
    for url in URLS:
        try:
            print(f"[smallmath] downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "qdmask-data/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return
        except Exception as e:  # noqa: BLE001
            print(f"[smallmath]   failed: {type(e).__name__}: {e}")
    raise SystemExit("All sources failed")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=None, help="an official parquet file already downloaded")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "smallmath.jsonl")
    args = ap.parse_args(argv)
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("pyarrow is required: pip install pyarrow") from None

    with tempfile.TemporaryDirectory() as tmp:
        src = args.parquet
        if src is None:
            src = Path(tmp) / "smallmath.parquet"
            download(src)
        got = sha256(src)
        if got != PARQUET_SHA256:
            raise SystemExit(f"sha256 of the parquet file is {got}, not that of the 24 November 2026 version ({PARQUET_SHA256[:12]}…). "
                             "The dataset may have been updated: check what changed before updating the hash here.")
        rows = pq.read_table(src).to_pylist()

    assert len(rows) == 600, len(rows)
    levels = sorted({r["level"] for r in rows})
    assert levels == [1, 2, 3, 4, 5, 6], levels
    for r in rows:
        assert str(r["answer"]).lstrip("-").isdigit(), r["problem_idx"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[smallmath] {len(rows)} problems → {args.out} (sha256 {sha256(args.out)})")


if __name__ == "__main__":
    main()
