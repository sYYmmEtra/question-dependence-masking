# Results

Generated: 2026-12-23T12:03:00

Only seeds 0, 1 (--seeds). The compute table covers all training runs regardless of seed.

## Main table (GSM8K test set, 1319 problems, greedy decoding)

| Condition | Tokens in loss | Seed 0 | Seed 1 | Mean | vs SFT | McNemar p | pass@8 | MATH-500 | SmallMath | Arithmetic errors / wrong |
|---|---|---|---|---|---|---|---|---|---|---|
| Base model (untrained) | – | – | – | 56.6 | – | – | 84.8 | 35.6 | 17.3 | – |
| Full SFT | 100% | 66.9 | 66.5 | 66.7 |  |  | 89.7 | 31.7 | 15.8 | 0.8% |
| DFT | 100% | 50.3 | 48.7 | 49.5 | -17.2 | 0.000 | 71.3 | 21.2 | 11.8 | 0.6% |
| QD top 20% | 22% | 56.0 | 58.8 | 57.4 | -9.2 | 0.000 | 85.0 | 28.3 | 13.2 | 4.3% |
| QD top 50% | 51% | 63.7 | 65.1 | 64.4 | -2.3 | 0.017 | 87.9 | 34.0 | 14.4 | 2.3% |
| Random 20% | 22% | 60.7 | 60.7 | 60.7 | -6.0 | 0.000 | 86.1 | 31.2 | 15.1 | 0.8% |
| Random 50% | 51% | 64.7 | 66.2 | 65.4 | -1.3 | 0.174 | 88.1 | 31.4 | 15.1 | 1.0% |
| QD lowest 20% (reverse) | 22% | 3.6 | 3.6 | 3.6 | -63.1 | 0.000 | 16.6 | 6.7 | 3.2 | 0.7% |
| Entropy top 20% | 22% | 65.4 | 65.4 | 65.4 | -1.3 | 0.149 | 89.2 | 31.8 | 15.4 | 1.6% |
| QD top 10% | 12% | 48.7 | 49.7 | 49.2 | -17.5 | 0.000 | 81.0 | 28.2 | 12.5 | 7.9% |
| Random 10% | 12% | 58.7 | 60.6 | 59.6 | -7.1 | 0.000 | 85.2 | 29.4 | 14.4 | 1.6% |
| QD top 80% | 80% | 65.4 | 66.3 | 65.9 | -0.8 | 0.421 | 87.5 | 34.7 | 15.4 | 2.4% |
| Random 80% | 80% | 65.8 | 66.9 | 66.4 | -0.3 | 0.745 | 89.8 | 31.2 | 15.4 | 1.4% |
| QD top 20% among tokens not yet learned | 22% | 61.3 | 61.2 | 61.3 | -5.4 | 0.000 | 87.5 | 32.6 | 13.8 | 4.4% |
| QD top 20% within entropy top 40% | 22% | 62.1 | 63.9 | 63.0 | -3.7 | 0.000 | 87.1 | 30.9 | 15.5 | 3.5% |
| Position-level QD (KL) top 20% | 22% | 63.1 | 63.3 | 63.2 | -3.5 | 0.000 | 87.8 | 34.2 | 15.0 | 1.5% |
| All tokens, QD top 20% weighted ×2 | 120% | 68.0 | 67.9 | 67.9 | +1.3 | 0.131 | 89.7 | 32.7 | 16.6 | 1.1% |
| Entropy top 10% | 12% | 65.0 | 64.8 | 64.9 | -1.7 | 0.057 | 87.6 | 32.6 | 15.8 | 1.5% |
| Entropy top 50% | 51% | 66.6 | 66.5 | 66.6 | -0.1 | 0.916 | 89.4 | 33.1 | 16.2 | 1.5% |
| All tokens, entropy top 20% weighted ×2 | 120% | 67.9 | 65.6 | 66.8 | +0.1 | 0.958 | 89.5 | 33.1 | 15.9 | 1.4% |
| All tokens, random 20% weighted ×2 | 120% | 65.9 | 65.6 | 65.7 | -0.9 | 0.219 | 89.2 | 32.0 | 15.1 | 1.3% |
| All tokens, QD top 30% weighted ×2 | 129% | 68.1 | 68.4 | 68.2 | +1.6 | 0.058 | 89.7 | 32.4 | 15.3 | 0.8% |
| All tokens, QD top 50% weighted ×2 | 149% | 67.9 | 68.5 | 68.2 | +1.5 | 0.079 | 89.2 | 33.1 | 14.8 | 0.8% |
| Entropy top 50%, of which QD top 40% weighted ×2 | 71% | 66.0 | 67.9 | 66.9 | +0.3 | 0.779 | 89.4 | 32.2 | 15.3 | 1.1% |
| Entropy top 50%, of which random 40% weighted ×2 | 71% | 66.9 | 66.3 | 66.6 | -0.1 | 0.962 | 89.0 | 30.3 | 14.3 | 1.2% |
| Entropy top 50%, of which entropy top 40% weighted ×2 | 71% | 65.9 | 66.2 | 66.0 | -0.6 | 0.447 | 89.7 | 33.0 | 14.1 | 1.3% |

At 20% (QD top / random / QD lowest): 57.4 / 60.7 / 3.6 (the standard error of one seed is about 1.3 points; do not read much into gaps below 3 points)

## Budget curve (mean GSM8K test / MATH-500 / SmallMath)

| Budget | QD top | Random | Entropy top | QD − random (GSM8K) |
|---|---|---|---|---|
| 10% | 49.2 / 28.2 / 12.5 | 59.6 / 29.4 / 14.4 | 64.9 / 32.6 / 15.8 | -10.5 |
| 20% | 57.4 / 28.3 / 13.2 | 60.7 / 31.2 / 15.1 | 65.4 / 31.8 / 15.4 | -3.3 |
| 50% | 64.4 / 34.0 / 14.4 | 65.4 / 31.4 / 15.1 | 66.6 / 33.1 / 16.2 | -1.0 |
| 80% | 65.9 / 34.7 / 15.4 | 66.4 / 31.2 / 15.4 | – | -0.5 |

## GSM8K generation limit 512 → 1024 tokens (same models, no retraining)

| Condition | Seeds | 512: accuracy | 512: truncated | 1024: accuracy | 1024: truncated | Truncated at 512, correct at 1024 | 1024: vs SFT | McNemar p |
|---|---|---|---|---|---|---|---|---|
| Full SFT | 0,1 | 66.7 | 8.8% | 68.3 | 3.5% | 30.0% (of 233) |  |  |
| DFT | 0,1 | 49.5 | 34.6% | 61.9 | 6.1% | 45.0% (of 914) | -6.4 | 0.000 |
| QD top 20% | 0,1 | 57.4 | 26.2% | 62.2 | 15.0% | 29.8% (of 691) | -6.1 | 0.000 |
| QD top 50% | 0,1 | 64.4 | 16.1% | 67.9 | 8.0% | 30.0% (of 426) | -0.5 | 0.658 |
| Random 20% | 0,1 | 60.7 | 9.2% | 62.3 | 4.4% | 24.8% (of 242) | -6.0 | 0.000 |
| Random 50% | 0,1 | 65.4 | 8.8% | 66.3 | 4.4% | 24.1% (of 232) | -2.0 | 0.032 |
| QD lowest 20% (reverse) | 0,1 | 3.6 | 2.1% | 3.6 | 0.7% | 1.8% (of 55) | -64.7 | 0.000 |
| Entropy top 20% | 0,1 | 65.4 | 8.6% | 66.9 | 2.9% | 24.1% (of 228) | -1.4 | 0.115 |
| QD top 10% | 0,1 | 49.2 | 35.1% | 56.0 | 21.8% | 28.9% (of 927) | -12.3 | 0.000 |
| Random 10% | 0,1 | 59.6 | 8.8% | 61.7 | 4.0% | 26.4% (of 231) | -6.6 | 0.000 |
| QD top 80% | 0,1 | 65.9 | 15.2% | 69.3 | 7.1% | 31.9% (of 401) | +1.0 | 0.285 |
| Random 80% | 0,1 | 66.4 | 8.5% | 67.9 | 3.8% | 28.1% (of 224) | -0.4 | 0.636 |
| QD top 20% among tokens not yet learned | 0,1 | 61.3 | 19.8% | 65.7 | 10.5% | 29.7% (of 522) | -2.6 | 0.007 |
| QD top 20% within entropy top 40% | 0,1 | 63.0 | 17.8% | 66.2 | 9.8% | 28.4% (of 469) | -2.1 | 0.031 |
| Position-level QD (KL) top 20% | 0,1 | 63.2 | 12.0% | 65.4 | 5.0% | 27.5% (of 316) | -2.9 | 0.002 |
| All tokens, QD top 20% weighted ×2 | 0,1 | 67.9 | 10.5% | 70.2 | 4.7% | 31.0% (of 277) | +1.9 | 0.025 |
| Entropy top 10% | 0,1 | 64.9 | 7.2% | 66.0 | 3.4% | 22.1% (of 190) | -2.3 | 0.011 |
| Entropy top 50% | 0,1 | 66.6 | 8.9% | 68.5 | 3.9% | 27.5% (of 236) | +0.2 | 0.841 |
| All tokens, entropy top 20% weighted ×2 | 0,1 | 66.8 | 8.3% | 67.8 | 3.7% | 23.7% (of 219) | -0.5 | 0.547 |
| All tokens, random 20% weighted ×2 | 0,1 | 65.7 | 8.2% | 68.0 | 3.4% | 30.0% (of 217) | -0.3 | 0.689 |
| All tokens, QD top 30% weighted ×2 | 0,1 | 68.2 | 9.2% | 70.1 | 4.1% | 27.2% (of 243) | +1.8 | 0.028 |
| All tokens, QD top 50% weighted ×2 | 0,1 | 68.2 | 9.5% | 69.8 | 4.2% | 27.5% (of 251) | +1.5 | 0.061 |
| Entropy top 50%, of which QD top 40% weighted ×2 | 0,1 | 66.9 | 9.9% | 68.7 | 3.9% | 29.4% (of 262) | +0.3 | 0.716 |
| Entropy top 50%, of which random 40% weighted ×2 | 0,1 | 66.6 | 8.1% | 67.2 | 3.6% | 22.4% (of 214) | -1.1 | 0.199 |
| Entropy top 50%, of which entropy top 40% weighted ×2 | 0,1 | 66.0 | 8.2% | 67.5 | 3.4% | 26.0% (of 215) | -0.8 | 0.341 |

QD definition used: qd

## Compute (GPU hours)

| Phase | Actual | Estimate (from probe) |
|---|---|---|
| probe | 0.03 | – |
| base | 0.13 | 0.1 |
| sweep | 1.32 | 1.3 |
| main | 23.58 | 5.7 |
| long | 1.41 | – |
| Total | 26.48 | |
