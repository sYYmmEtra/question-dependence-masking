# First round: human-written solutions

These runs came before the main experiments and used GSM8K's own solutions. Only summary numbers are included.

## Qwen3.5-2B-Base (`configs/base.yaml`)

GSM8K test set, greedy decoding, 512-token limit; pass@8; MATH-500. Accuracy in %. The MATH-500 column uses the first version of the grader (see the README): not all outputs of this round were kept, so it could not be regraded. In this round the copy check excluded copied tokens from QD.

| Condition | Tokens in loss | Seed 0 | Seed 1 | Mean | vs SFT | McNemar p | pass@8 | MATH-500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base model (untrained) | – | – | – | 70.2 | – | – | 93.6 | 53.2 |
| Full SFT | 100% | 67.0 | 66.3 | 66.7 | – | – | 89.8 | 32.0 |
| DFT | 100% | 63.9 | 64.4 | 64.1 | −2.5 | 0.009 | 73.8 | 29.2 |
| QD top 20% | 25% | 57.4 | 57.5 | 57.4 | −9.2 | <0.001 | 86.0 | 41.2 |
| QD top 50% | 53% | 58.5 | 57.0 | 57.8 | −8.9 | <0.001 | 86.1 | 41.1 |
| Random 20% | 25% | 60.7 | 63.8 | 62.2 | −4.5 | <0.001 | 86.8 | 31.0 |
| Random 50% | 53% | 63.8 | 64.1 | 63.9 | −2.7 | 0.003 | 89.0 | 29.9 |
| QD lowest 20% (reverse) | 25% | 2.7 | 2.9 | 2.8 | −63.9 | <0.001 | 14.8 | 4.5 |

## Qwen3.5-0.8B-Base (`configs/qwen35_0.8b_4090.yaml`), learning-rate sweep of full SFT

| Learning rate | GSM8K dev | GSM8K test | MATH-500 | SmallMath |
|---|---:|---:|---:|---:|
| Base model (untrained) | 60.4 | 56.6 | 35.6 | 17.3 |
| 5e-5 | 58.0 | 53.1 | 21.4 | 10.2 |
| 1e-4 | 55.2 | 52.8 | 20.4 | 9.3 |
| 2e-4 | 54.0 | 53.8 | 18.6 | 8.7 |
| 4e-4 | 53.0 | 50.3 | 13.4 | 6.5 |

SFT on human-written solutions scored below the untrained model in both cases, so the main experiments use solutions written by Qwen3.5-4B.
