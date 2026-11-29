# Long sequences: LLaDA-8B at 1024 answer tokens (GSM8K-held 512)

Same setting as the 512-token sweep (dense, no cache, no early stop, block 32, temperature 0, same prompts and scorer); only the answer length doubles. Every lock is the one fitted at 512 tokens, unchanged. B0 = the paper decoder, one word per call (1024 calls; 512 on GSM8K). d2c rows run in d2Cache's code, which costs about 2x our engine per call at this length (1.45x at 512), so their speed vs B0 reads low: compare them by calls and words per call, or against d2c:Conf-0.9. PC-Sampler runs on HumanEval and GSM8K only.
Rows use the questions that the arm and its reference both have (n). Net = paired change in correct answers; * = 95% interval excludes 0. Last column = the same arm vs B0 at half the length (512; GSM8K 256) on the same questions, from the earlier sweep.

## HumanEval: vs B0 at 1024 tokens

| Arm | n | correct (arm vs B0) | net vs B0 [95% CI] | speed vs B0 | calls | words per call | ms per call | at 512: net vs B0, speed |
|---|---|---|---|---|---|---|---|---|
| D:Lctx-0.8 | 164 | 65 vs 69 | -4 [-14, +6] | 18.83x | 55.2 | 18.53 | 157 | -1 [-9, +6], 12.52x |
| D:Lctx-F3 | 164 | 71 vs 69 | +2 [-7, +11] | 18.64x | 55.7 | 18.40 | 157 | +1 [-6, +8], 12.12x |
| D:Learn2PD | 164 | 67 vs 69 | -2 [-9, +5] | 17.74x | 59.0 | 17.36 | 156 | -5 [-12, +1], 11.37x |
| D:C-0.9 | 164 | 68 vs 69 | -1 [-5, +3] | 15.39x | 67.9 | 15.09 | 156 | -1 [-5, +2], 9.55x |
| D:TraceLock | 164 | 61 vs 69 | -8 [-18, +2] | 12.17x | 84.2 | 12.17 | 159 | -11 [-21, -1] *, 7.14x |
| d2c:Conf-0.9 | 164 | 65 vs 69 | -4 [-11, +3] | 7.58x | 71.0 | 14.43 | 303 | +1 [-6, +7], 6.49x |
| d2c:WINO | 164 | 70 vs 69 | +1 [-7, +9] | 4.61x | 114.7 | 8.93 | 309 | - |
| d2c:KLASS | 164 | 66 vs 69 | -3 [-9, +2] | 4.25x | 112.4 | 9.11 | 342 | +3 [-3, +9], 3.28x |
| d2c:EB-Sampler | 164 | 66 vs 69 | -3 [-8, +2] | 2.21x | 231.0 | 4.43 | 320 | +3 [-3, +9], 1.74x |
| d2c:PC-Sampler | 164 | 64 vs 69 | -5 [-15, +5] | 0.53x | 1024.0 | 1.00 | 299 | - |

## HumanEval: d2Cache arms vs d2c:Conf-0.9 at 1024 tokens

| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |
|---|---|---|---|---|---|---|
| d2c:KLASS | 164 | 66 vs 65 | +1 [-3, +5] | 0.56x | 112.4 | 9.11 |
| d2c:EB-Sampler | 164 | 66 vs 65 | +1 [-4, +6] | 0.29x | 231.0 | 4.43 |
| d2c:WINO | 164 | 70 vs 65 | +5 [-1, +12] | 0.61x | 114.7 | 8.93 |
| d2c:PC-Sampler | 164 | 64 vs 65 | -1 [-10, +9] | 0.07x | 1024.0 | 1.00 |

## MATH-108 (ours): vs B0 at 1024 tokens

| Arm | n | correct (arm vs B0) | net vs B0 [95% CI] | speed vs B0 | calls | words per call | ms per call | at 512: net vs B0, speed |
|---|---|---|---|---|---|---|---|---|
| D:Lctx-0.8 | 108 | 34 vs 32 | +2 [-6, +10] | 6.47x | 159.9 | 6.40 | 154 | +0 [-8, +8], 4.16x |
| D:Lctx-F3 | 108 | 29 vs 32 | -3 [-11, +4] | 6.31x | 163.8 | 6.25 | 154 | +5 [-3, +13], 4.23x |
| D:Learn2PD | 108 | 30 vs 32 | -2 [-8, +4] | 5.83x | 179.3 | 5.71 | 152 | +1 [-6, +7], 3.62x |
| D:C-0.9 | 108 | 33 vs 32 | +1 [-3, +5] | 4.70x | 222.3 | 4.61 | 152 | -2 [-7, +3], 3.04x |
| D:TraceLock | 108 | 27 vs 32 | -5 [-13, +2] | 3.99x | 257.1 | 3.98 | 155 | +0 [-8, +8], 2.64x |
| d2c:WINO | 108 | 34 vs 32 | +2 [-5, +9] | 2.75x | 196.1 | 5.22 | 295 | - |
| d2c:Conf-0.9 | 108 | 34 vs 32 | +2 [-4, +8] | 2.53x | 220.4 | 4.65 | 286 | +1 [-6, +8], 2.09x |
| d2c:KLASS | 108 | 33 vs 32 | +1 [-4, +6] | 1.37x | 359.6 | 2.85 | 322 | +1 [-6, +8], 1.13x |
| d2c:EB-Sampler | 108 | 34 vs 32 | +2 [-4, +8] | 0.87x | 611.6 | 1.67 | 298 | +1 [-6, +8], 0.85x |

## MATH-108 (ours): d2Cache arms vs d2c:Conf-0.9 at 1024 tokens

| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |
|---|---|---|---|---|---|---|
| d2c:KLASS | 108 | 33 vs 34 | -1 [-4, +2] | 0.54x | 359.6 | 2.85 |
| d2c:EB-Sampler | 108 | 34 vs 34 | +0 [-3, +3] | 0.34x | 611.6 | 1.67 |
| d2c:WINO | 108 | 34 vs 34 | +0 [-7, +8] | 1.09x | 196.1 | 5.22 |

## KodCode-held: vs B0 at 1024 tokens

| Arm | n | correct (arm vs B0) | net vs B0 [95% CI] | speed vs B0 | calls | words per call | ms per call | at 512: net vs B0, speed |
|---|---|---|---|---|---|---|---|---|
| D:Lctx-F3 | 150 | 54 vs 59 | -5 [-13, +4] | 14.48x | 70.5 | 14.52 | 173 | -7 [-14, +0], 9.67x |
| D:Lctx-0.8 | 150 | 49 vs 59 | -10 [-18, -2] * | 14.45x | 71.1 | 14.41 | 172 | -10 [-18, -2] *, 9.66x |
| D:Learn2PD | 150 | 57 vs 59 | -2 [-10, +5] | 13.34x | 77.5 | 13.22 | 171 | -2 [-7, +2], 8.44x |
| D:C-0.9 | 150 | 59 vs 59 | +0 [-3, +3] | 11.74x | 87.7 | 11.68 | 171 | +1 [+0, +3], 7.08x |
| D:TraceLock | 150 | 51 vs 59 | -8 [-16, -1] * | 9.56x | 105.2 | 9.73 | 175 | -6 [-14, +2], 5.30x |
| d2c:Conf-0.9 | 150 | 53 vs 59 | -6 [-12, -1] * | 5.95x | 87.5 | 11.70 | 338 | -4 [-11, +2], 4.59x |
| d2c:WINO | 150 | 47 vs 59 | -12 [-20, -4] * | 4.06x | 126.3 | 8.11 | 344 | - |
| d2c:KLASS | 150 | 54 vs 59 | -5 [-11, +1] | 3.25x | 142.9 | 7.16 | 379 | -5 [-10, -1] *, 2.37x |
| d2c:EB-Sampler | 150 | 57 vs 59 | -2 [-7, +3] | 1.69x | 289.6 | 3.54 | 361 | -3 [-8, +2], 1.36x |

## KodCode-held: d2Cache arms vs d2c:Conf-0.9 at 1024 tokens

| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |
|---|---|---|---|---|---|---|
| d2c:KLASS | 150 | 54 vs 53 | +1 [-2, +4] | 0.55x | 142.9 | 7.16 |
| d2c:EB-Sampler | 150 | 57 vs 53 | +4 [+1, +8] * | 0.28x | 289.6 | 3.54 |
| d2c:WINO | 150 | 47 vs 53 | -6 [-14, +2] | 0.68x | 126.3 | 8.11 |

## GSM8K-held: vs B0 at 512 tokens

| Arm | n | correct (arm vs B0) | net vs B0 [95% CI] | speed vs B0 | calls | words per call | ms per call | at 256: net vs B0, speed |
|---|---|---|---|---|---|---|---|---|
| D:Lctx-F3 | 100 | 42 vs 62 | -20 [-31, -8] * | 6.91x | 72.9 | 7.02 | 83 | -2 [-12, +7], 4.33x |
| D:Lctx-0.8 | 100 | 45 vs 62 | -17 [-28, -5] * | 6.69x | 75.5 | 6.78 | 83 | -1 [-12, +11], 4.35x |
| D:Learn2PD | 100 | 59 vs 62 | -3 [-10, +4] | 5.98x | 85.3 | 6.00 | 82 | +2 [-6, +9], 3.78x |
| D:C-0.9 | 100 | 55 vs 62 | -7 [-12, -3] * | 4.80x | 106.4 | 4.81 | 82 | -3 [-9, +2], 3.09x |
| D:TraceLock | 100 | 52 vs 62 | -10 [-21, +1] | 4.33x | 115.9 | 4.42 | 84 | +0 [-13, +13], 2.63x |
| d2c:WINO | 100 | 51 vs 62 | -11 [-23, +2] | 3.79x | 92.4 | 5.54 | 120 | - |
| d2c:Conf-0.9 | 100 | 61 vs 62 | -1 [-10, +8] | 3.57x | 104.5 | 4.90 | 113 | +0 [-10, +9], 2.69x |
| d2c:KLASS | 100 | 63 vs 62 | +1 [-8, +10] | 1.83x | 175.0 | 2.93 | 131 | -2 [-11, +6], 1.38x |
| d2c:EB-Sampler | 100 | 62 vs 62 | +0 [-8, +9] | 1.41x | 249.8 | 2.05 | 120 | +2 [-6, +10], 1.10x |
| d2c:PC-Sampler | 100 | 59 vs 62 | -3 [-14, +8] | 0.74x | 512.0 | 1.00 | 112 | - |

## GSM8K-held: d2Cache arms vs d2c:Conf-0.9 at 512 tokens

| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |
|---|---|---|---|---|---|---|
| d2c:KLASS | 100 | 63 vs 61 | +2 [+0, +5] | 0.51x | 175.0 | 2.93 |
| d2c:EB-Sampler | 100 | 62 vs 61 | +1 [-4, +6] | 0.39x | 249.8 | 2.05 |
| d2c:WINO | 100 | 51 vs 61 | -10 [-21, +1] | 1.06x | 92.4 | 5.54 |
| d2c:PC-Sampler | 100 | 59 vs 61 | -2 [-13, +9] | 0.21x | 512.0 | 1.00 |

