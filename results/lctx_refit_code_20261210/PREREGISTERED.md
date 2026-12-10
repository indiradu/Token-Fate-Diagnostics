# Lctx-F3code: Lctx-F3 refit with code in the training data — pre-registration

Fixed on 2026-12-10, before any trace for this refit is recorded and before any result on a test set is seen.
After the GPU job starts, only the dated amendments at the end may change this file.

## Purpose

Lctx-F3 was fit on MATH only (60 fit + 20 threshold MATH-500 level-5 questions).
This refit, **Lctx-F3code**, changes one thing: the training data now include code.
The inputs, learner, λ rule and trace recording stay exactly as they were.
Any difference between Lctx-F3 and Lctx-F3code can therefore be put down to the training data.

## Training questions (the split)

There are 160 questions: 120 fit (60 math + 60 code) and 40 threshold (20 math + 20 code).
`orchestration/build_split.py` builds the split deterministically from the collaborator's `message_excluded_ids.txt`.
For a given list, it always returns the same split.

- **Math (60 fit / 20 threshold).**
  - The 80 questions of Lctx-F3 (`lctx_features2_20261111/manifests/split.json`) are kept, except any on the excluded list.
  - Each removed question is replaced, in the same role (fit or threshold), by a level-5 question from the **MATH train split** (EleutherAI/hendrycks_math, revision `21a56338`).
  - Replacements are taken in the order of sha256("23:math_replacement:<id>").
  - MATH-500 has no other level-5 questions: its 134 are our 80 plus the 54 in MATH-108.
  - MATH train is disjoint from MATH test, of which MATH-500 is a subset. The script also checks every replacement's text against all 500 MATH-500 problems.
- **Code (60 fit / 20 threshold).**
  - Questions come from the KodCode-HumanEval-like **train** split (BOB12311/kodcode-humaneval-like, revision `45d9e3b7`, 217,840 rows).
  - They are taken in the order of sha256("23:code:<id>"): the first 60 that pass every filter are fit, the next 20 threshold.
  - The `use_with_caution` split is not used.
- **Filters.** A candidate is skipped at the first filter that applies, and the skip counts are recorded in `split.json`.
  1. Its ID is on the excluded list. IDs are compared in the collaborator's form, with every character outside `[A-Za-z0-9_.-]` replaced by `_`; for example, `KodCodeHumanEvalLike/Docs: Python310_12323_I` becomes `KodCodeHumanEvalLike_Docs__Python310_12323_I`.
  2. The same KodCode problem in its other variant (`_I` / `_C`) is on the list.
  3. Its ID, other variant or question text appears in any test manifest of the collaborator on our cluster account (`results/wordlock_sweep_*/manifests`).
  4. It is a near-duplicate of a HumanEval problem, by the repository's check (`paper_manifests.HumanEvalDecontaminator`): normalised prompt, docstring, solution AST, test fingerprint, or prompt 5-gram Jaccard ≥ 0.55.
  5. It has no tests, entry point or solution (code), or no `\boxed{}` answer (math).
  6. Its chat-template prompt is longer than 1024 tokens.
     - This is a cost bound only. The collaborator's KodCode test prompts reach 939 tokens, and 42% are over 256, so a tighter cap would skew the draw toward short problems.
     - In a dry run on a simulated list, the drawn code prompts had a median of 212 tokens and 42% were over 256; KodCode-held-400 has a median of 216 and 42% over 256.
  7. Its normalised text duplicates a question already chosen.
- **Fail closed.**
  - Every entry of the excluded list must resolve to a known MATH-500, GSM8K, HumanEval or KodCode ID, or the build stops.
  - After the build, no chosen ID, variant or MATH-500 alias may be on the list.
- **No test set is read for anything else.** The fit reads only traces of these 160 questions.

## Traces

Traces are recorded exactly as for Lctx-F3 (the G1 traces; hand-off correction 5):
- LLaDA-8B-Instruct (snapshot `08b83a6f`), 512 answer tokens, 32-token blocks.
- **One word per call** (`lock="topk", topk=1`), no first-EOS truncation, a dense call at every block start.
- **P4 cache:** blank-row partial refresh every 4th call from layer 11.
- Label y = (proposal == final token).

The recording uses lctx_features2_20261111's own frozen decoder source and `collect_cfg`, imported unchanged (`orchestration/collect_traces.py`).
- The math questions kept from Lctx-F3 reuse their existing traces.
- Only the new questions are decoded: 80 code plus the math replacements.

## Fit (`orchestration/fit_refit.py`)

| | Lctx-F3 | Lctx-F3code |
|---|---|---|
| Inputs | 23: six + groups h, i, k, j | same |
| Rows | not EOS/EOT, not written on their own call | same |
| Learner | HistGradientBoosting, 200 rounds, lr 0.1, early stopping off, seed 23 | same |
| λ | lowest score whose pooled precision on the threshold rows reaches C-0.8's pooled precision on the same rows | same, pooled over the 40 math + code threshold questions |
| Fit / threshold questions | 60 / 20 math | 120 / 40 (60 / 20 math + 60 / 20 code) |

## Checks (each must pass, or nothing is delivered)

- **R0 (GPU, before any new question):**
  - Re-decode 2 of the kept math questions. Their calls, positions, tokens and labels must equal their Lctx-F3 traces.
  - The six inputs' largest difference is logged. Bit-equality is expected, but not required.
- **R1 (CPU, before the refit):** the same fit code on Lctx-F3's own split must reproduce Lctx-F3's λ (0.9729116277668666), threshold AUROC and admitted share to 1e-9.
- **Run checks:**
  - The logged inputs must match their derivation (V2) and lie within their ranges (V4), as in the Lctx-F3 collection.
  - Each trace's prompt length must equal its first response position.

## What will be reported with the rule (descriptive only, no decision depends on it)

These are computed on the threshold rows, for all rows, for math and for code:
- AUROC, admitted share and precision for Lctx-F3code
- the same for Lctx-F3 at its own λ
- C-0.8's share and precision

**No test-set evaluation is run on our side.** The collaborator decodes the new lock on their sets.

## Deliverables

- `rules/Lctx-F3code/Lctx-F3code.pkl` and `rules/rules.json` (sha256, λ, target, inputs, row counts)
- `manifests/split.json` and `manifests/new_questions.jsonl`
- the traces: the new ones plus the 80 Lctx-F3 G1 traces
- all scripts in `orchestration/`
- `validation/fit_refit.json` and `records/repro_R0.json`

## Amendments

(none)
