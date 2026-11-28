# Long sequences: LLaDA-8B at 1024 answer tokens (GSM8K-held 512), PARTIAL

Same setting as the 512-token sweep (dense, no cache, no early stop, block 32, temperature 0, same prompts and scorer); only the answer length doubles. Every lock is the one fitted at 512 tokens, unchanged. B0 = the paper decoder, one word per call (1024 calls; 512 on GSM8K). d2c rows run in d2Cache's code, which costs about 2x our engine per call at this length (1.45x at 512), so their speed vs B0 reads low: compare them by calls and words per call, or against d2c:Conf-0.9. PC-Sampler runs on HumanEval and GSM8K only.
Rows use the questions that the arm and its reference both have so far (n). Net = paired change in correct answers; * = 95% interval excludes 0. Last column = the same arm vs B0 at half the length (512; GSM8K 256) on the same questions, from the earlier sweep.

## HumanEval: vs B0 at 1024 tokens

| Arm | n | correct (arm vs B0) | net vs B0 [95% CI] | speed vs B0 | calls | words per call | ms per call | at 512: net vs B0, speed |
|---|---|---|---|---|---|---|---|---|
| D:Lctx-0.8 | 164 | 65 vs 69 | -4 [-14, +6] | 18.83x | 55.2 | 18.53 | 157 | -1 [-9, +6], 12.52x |
| D:Lctx-F3 | 164 | 71 vs 69 | +2 [-7, +11] | 18.64x | 55.7 | 18.40 | 157 | +1 [-6, +8], 12.12x |
| D:Learn2PD | 164 | 67 vs 69 | -2 [-9, +5] | 17.74x | 59.0 | 17.36 | 156 | -5 [-12, +1], 11.37x |
| D:C-0.9 | 164 | 68 vs 69 | -1 [-5, +3] | 15.39x | 67.9 | 15.09 | 156 | -1 [-5, +2], 9.55x |
| D:TraceLock | 164 | 61 vs 69 | -8 [-18, +2] | 12.17x | 84.2 | 12.17 | 159 | -11 [-21, -1] *, 7.14x |
| d2c:Conf-0.9 | 104 | 45 vs 48 | -3 [-8, +2] | 8.18x | 66.7 | 15.35 | 297 | +1 [-4, +6], 7.12x |
| d2c:WINO | 104 | 47 vs 48 | -1 [-7, +5] | 4.75x | 112.2 | 9.13 | 304 | - |
| d2c:KLASS | 104 | 47 vs 48 | -1 [-6, +3] | 4.61x | 104.8 | 9.77 | 335 | +2 [-3, +7], 3.56x |
| d2c:EB-Sampler | 103 | 46 vs 47 | -1 [-6, +3] | 2.38x | 217.4 | 4.71 | 313 | +2 [-3, +7], 1.87x |
| d2c:PC-Sampler | 124 | 49 vs 52 | -3 [-12, +6] | 0.53x | 1024.0 | 1.00 | 298 | - |

## HumanEval: d2Cache arms vs d2c:Conf-0.9 at 1024 tokens

| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |
|---|---|---|---|---|---|---|
| d2c:KLASS | 104 | 47 vs 45 | +2 [+0, +5] | 0.56x | 104.8 | 9.77 |
| d2c:EB-Sampler | 103 | 46 vs 44 | +2 [+0, +5] | 0.29x | 217.4 | 4.71 |
| d2c:WINO | 104 | 47 vs 45 | +2 [-3, +8] | 0.58x | 112.2 | 9.13 |
| d2c:PC-Sampler | 64 | 29 vs 32 | -3 [-9, +3] | 0.06x | 1024.0 | 1.00 |

## MATH-108 (ours): vs B0 at 1024 tokens

| Arm | n | correct (arm vs B0) | net vs B0 [95% CI] | speed vs B0 | calls | words per call | ms per call | at 512: net vs B0, speed |
|---|---|---|---|---|---|---|---|---|
| D:Lctx-0.8 | 32 | 9 vs 11 | -2 [-5, +0] | 6.59x | 156.9 | 6.53 | 158 | +0 [-5, +5], 4.08x |
| D:Lctx-F3 | 32 | 8 vs 11 | -3 [-7, +0] | 6.26x | 165.5 | 6.19 | 157 | +1 [-2, +4], 3.98x |
| D:Learn2PD | 33 | 10 vs 12 | -2 [-5, +0] | 5.83x | 179.5 | 5.71 | 156 | +1 [-2, +5], 3.54x |
| D:C-0.9 | 33 | 11 vs 12 | -1 [-3, +0] | 4.68x | 223.4 | 4.58 | 156 | -1 [-3, +0], 2.98x |
| D:TraceLock | 33 | 7 vs 12 | -5 [-10, -1] * | 3.77x | 271.5 | 3.77 | 159 | +1 [-2, +5], 2.71x |
| d2c:WINO | 33 | 12 vs 12 | +0 [-3, +3] | 2.57x | 204.0 | 5.02 | 310 | - |
| d2c:Conf-0.9 | 33 | 12 vs 12 | +0 [-3, +3] | 2.40x | 227.0 | 4.51 | 299 | +0 [-3, +3], 1.88x |
| d2c:KLASS | 33 | 12 vs 12 | +0 [-3, +3] | 1.34x | 361.6 | 2.83 | 336 | +0 [-3, +3], 1.07x |
| d2c:EB-Sampler | 33 | 12 vs 12 | +0 [-3, +3] | 0.89x | 589.5 | 1.74 | 311 | +0 [-3, +3], 0.82x |

## MATH-108 (ours): d2Cache arms vs d2c:Conf-0.9 at 1024 tokens

| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |
|---|---|---|---|---|---|---|
| d2c:KLASS | 108 | 33 vs 34 | -1 [-4, +2] | 0.54x | 359.6 | 2.85 |
| d2c:EB-Sampler | 108 | 34 vs 34 | +0 [-3, +3] | 0.34x | 611.6 | 1.67 |
| d2c:WINO | 108 | 34 vs 34 | +0 [-7, +8] | 1.09x | 196.1 | 5.22 |

## KodCode-held: d2Cache arms vs d2c:Conf-0.9 at 1024 tokens

| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |
|---|---|---|---|---|---|---|
| d2c:KLASS | 150 | 54 vs 53 | +1 [-2, +4] | 0.55x | 142.9 | 7.16 |
| d2c:EB-Sampler | 150 | 57 vs 53 | +4 [+1, +8] * | 0.28x | 289.6 | 3.54 |
| d2c:WINO | 150 | 47 vs 53 | -6 [-14, +2] | 0.68x | 126.3 | 8.11 |

## GSM8K-held: d2Cache arms vs d2c:Conf-0.9 at 512 tokens

| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |
|---|---|---|---|---|---|---|
| d2c:KLASS | 100 | 63 vs 61 | +2 [+0, +5] | 0.51x | 175.0 | 2.93 |
| d2c:EB-Sampler | 100 | 62 vs 61 | +1 [-4, +6] | 0.39x | 249.8 | 2.05 |
| d2c:WINO | 100 | 51 vs 61 | -10 [-21, +1] | 1.06x | 92.4 | 5.54 |

