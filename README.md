# Does SFT Need Every Token? Question-Dependence Token Masking

Supervised fine-tuning (SFT) computes its loss on every token of a reference solution, although a small model already predicts most of them. **Is a subset of the tokens enough, and how should it be chosen?**

We score each solution token by *question dependence* (QD): how much the question raises its log-probability under the frozen base model.

```
s_t = log p0(y_t | question, y_<t) − log p0(y_t | y_<t)
```

We train only on the top-scoring tokens and compare with random selection, selection by the entropy of the base model, and full SFT.

**SFT does not need every token.** Training on the half of the solution tokens with the highest entropy matches full SFT on GSM8K: **66.6%** against 66.7%.

- **QD is not the right filter.** With 20% of the tokens it reaches 57.4%, against 60.7% for random selection and 65.4% for entropy.
- **QD works better as a weight.** Training on all tokens and doubling the top 20% by QD can score slightly above full SFT: +1.3 points (+1.9 with a longer generation limit) over the two main seeds, and +0.2 (+0.9) over three seeds, which is not significant.

## Main results

Qwen3.5-0.8B-Base + LoRA, trained on 6,645 GSM8K problems with solutions written by Qwen3.5-4B. Accuracy in %, mean of two seeds, greedy decoding. The 512-token limit was planned; the 1,024-token limit is a follow-up on the same models.

| Tokens kept | Method | GSM8K (512) | GSM8K (1,024) | pass@8 | MATH-500 | SmallMath |
|---|---|---:|---:|---:|---:|---:|
| – | Base model | 56.6 | – | 84.8 | 35.6 | 17.3 |
| 100% | Full SFT | 66.7 | 68.3 | 89.7 | 31.7 | 15.8 |
| 100% | DFT | 49.5 | 61.9 | 71.3 | 21.2 | 11.8 |
| 100% | Top 20% by QD weighted ×2 | 67.9 | 70.2 | 89.7 | 32.7 | 16.6 |
| 20% | QD (ours) | 57.4 | 62.2 | 85.0 | 28.3 | 13.2 |
| 20% | Random | 60.7 | 62.3 | 86.1 | 31.2 | 15.1 |
| 20% | Entropy | **65.4** | **66.9** | **89.2** | **31.8** | **15.4** |
| 20% | Reverse QD | 3.6 | 3.6 | 16.6 | 6.7 | 3.3 |
| 50% | QD (ours) | 64.4 | 67.9 | 87.9 | **34.0** | 14.4 |
| 50% | Random | 65.4 | 66.3 | 88.1 | 31.4 | 15.1 |
| 50% | Entropy | **66.6** | **68.5** | **89.4** | 33.1 | **16.2** |

Two diagnostics account for much of QD's failure as a filter: 39% of the tokens QD selects are already predicted with probability above 0.9 (entropy: 0%), and QD-trained models keep re-checking their work, so 26% of their outputs hit the 512-token limit.

Entropy at 50% and the weighted variant were added after the first test results, so these findings are exploratory. The study covers one small model and one training set.

## Reproduce the tables from the saved outputs

No GPU or download needed; takes about 10 seconds.

```bash
pip install numpy pyyaml
python scripts/report_stats.py
```

This recomputes every accuracy, truncation rate and paired test from the per-problem outputs in `results/`, and checks them against the numbers printed in the report. To redraw the figures: `pip install matplotlib`, then `python scripts/report_figures.py`.

## Run the experiments from scratch

One 24 GB GPU (we used an RTX 4090), Ubuntu 22.04, Python 3.12, a driver that supports CUDA 13.0. All runs together took 26.5 GPU hours; one training run takes about 17 minutes.

```bash
pip install -r requirements-server.txt pyarrow
cp env.example.sh env.sh                 # set the paths in env.sh
source env.sh
modelscope download --model Qwen/Qwen3.5-0.8B-Base --local_dir $QD_MODEL_DIR
python scripts/check_env.py              # GPU, model loading, one training step, vLLM
bash run_all.sh
```

`run_all.sh` does everything from data preparation to the final table and skips finished steps when run again. We ran the same commands in several batches; the combined script has been checked for valid commands but not run end to end on a GPU. Expect small differences from our numbers: training on a GPU is not bit-for-bit deterministic.

The steps, each of which reads its settings from `configs/qwen35_0.8b_4090_teacher.yaml`:

| Script | Purpose |
|---|---|
| `fetch_smallmath.py`, `prepare_data.py` | download the data, check the hashes, freeze the development split |
| `gen_teacher.py` | teacher solutions (already included, see below) |
| `score_tokens.py`, `score_kl.py` | QD, entropy and position-level QD of every solution token |
| `copy_check.py` | a rule fixed before training: exclude copied tokens from QD if they dominate its top 20% (they did not) |
| `run_matrix.py` | base model, learning-rate sweep, training + merging + evaluation of every condition, 1,024-token re-evaluation |
| `summarize.py`, `report_stats.py`, `report_figures.py` | tables, tests and figures |
| `regrade.py` | grade the saved MATH-500 and SmallMath answers again after a change to the grader |
| `diagnose_tokens.py` | which tokens each rule selects |

## Repository

```
qdmask/        library: data, masks, conditions, losses, LoRA merging, grading, statistics
scripts/       the steps above
configs/       settings; every run stores a digest of its config
tests/         unit tests and an end-to-end test with a tiny random model
data/          frozen split and the teacher-written training solutions
results/       outputs, grades, training logs and metrics of every run
```

The 25 trained conditions are defined in `qdmask/conditions.py`. The first 12 were fixed before the main experiments; the others were added after the first test results and are exploratory.

In `results/qwen35_4b/main/<condition>_s<seed>/`:

- `eval/*.jsonl.gz`: output, extracted answer and grade for every problem. The sampled outputs for pass@8 are stored without their text to save space.
- `eval_gsm8k1024/`: GSM8K with the 1,024-token limit.
- `train_log.jsonl`, `run.json`: training log, settings, library versions, time.

On 23 December 2026 we fixed two faults in the MATH-500 and SmallMath grader and regraded the saved outputs: it missed correct answers in plain-text notation such as `(5,∞)`, and accepted some wrong ones such as `50\pi` for 50. `results/qwen35_4b/regraded.csv` lists all 246 changed grades. MATH-500 rose by up to 1.2 points for the trained models, SmallMath fell by at most 0.2, and no GSM8K grade changed. Our poster uses the earlier numbers.

`results/qwen35_4b/summary_s01.md` is the full table for seeds 0 and 1, and `summary.md` also includes the third seed. `results/round1.md` summarises the first round with human-written solutions. LoRA weights are not included.

Tests: `pip install -e '.[dev,train]'`, then `python -m pytest -m "not slow"`. The end-to-end test needs the Qwen3.5 tokenizer files; see `tests/test_e2e_tiny.py`.

## Data and licences

- [GSM8K](https://github.com/openai/grade-school-math): MIT. `data/processed/train_qwen35_4b.jsonl` contains GSM8K questions with solutions generated by Qwen3.5-4B (Apache 2.0).
- [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500), a subset of MATH: downloaded by `prepare_data.py`.
- [SmallMath](https://huggingface.co/datasets/MathArena/smallmath) (MathArena, version of 24 November 2026): CC BY-NC-SA 4.0. Used for evaluation only. The files `results/**/smallmath.jsonl.gz` contain its answers and model outputs on its problems, and are shared under the same licence.

## Authors

Wang Feiqi, Jia Yukun, Zhang Zhiwen. Final project for the Natural Language Processing course (CSC5051 / CSC6052 / MDS5110), The Chinese University of Hong Kong, Shenzhen, Fall 2026.

The code was written with Claude Code; the report describes how generative AI was used.
