#!/usr/bin/env bash
# The main experiments from scratch: scoring, training and evaluation of all conditions, then the tables.
# About 27 GPU hours on one RTX 4090. Finished steps are skipped, so run it again after an interruption.
# Before: install requirements-server.txt, download the base model, `source env.sh` (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
export QD_CONFIG="$PWD/configs/qwen35_0.8b_4090_teacher.yaml"
export QD_RUNS="${QD_RUNS:-$PWD/runs}"
PY="${PYTHON:-python}"

[ -f data/raw/smallmath.jsonl ] || $PY scripts/fetch_smallmath.py
$PY scripts/prepare_data.py
# The teacher's solutions are included (data/processed/train_qwen35_4b.jsonl). To generate them again, delete that file and run
#   python scripts/gen_teacher.py --teacher-dir <Qwen3.5-4B directory>
$PY scripts/score_tokens.py
$PY scripts/score_kl.py
$PY scripts/copy_check.py

EXTRA=qdhard20,entqd20,qdkl20,qdw20,ent10,ent50,entw20,randw20,qdw30,qdw50,ent50qdw,ent50randw,ent50entw
ALL=sft,dft,qd10,qd20,qd50,qd80,rand10,rand20,rand50,rand80,qdlow20,ent20,$EXTRA
THIRD=sft,qd50,qd80,rand50,rand80,qdw20,entw20,randw20   # conditions with a third seed (appendix of the report)

$PY scripts/run_matrix.py --phase base
$PY scripts/run_matrix.py --phase sweep                                  # learning rate, chosen on the development set
$PY scripts/run_matrix.py --phase main                                   # the 12 conditions in the config, seeds 0 and 1
$PY scripts/run_matrix.py --phase main --only $EXTRA --seeds 0,1
$PY scripts/run_matrix.py --phase main --only $THIRD --seeds 2
$PY scripts/run_matrix.py --phase long --only $ALL --seeds 0,1 --gsm8k-max-tokens 1024
$PY scripts/run_matrix.py --phase long --only $THIRD --seeds 2 --gsm8k-max-tokens 1024

$PY scripts/summarize.py --seeds 0,1 > /dev/null
$PY scripts/summarize.py > /dev/null
$PY scripts/report_stats.py
