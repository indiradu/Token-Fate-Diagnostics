"""Login node (CPU, tokenizer only). Builds the fit/threshold split of the code-augmented F3 refit exactly as PREREGISTERED.md (Split) fixes it. Deterministic: the same inputs give the same
split; exit code 1 (nothing written) if any check fails.

  Math (fit 60 / threshold 20): the 80 MATH-500 level-5 questions of lctx_features2_20261111/manifests/split.json, minus every one on the excluded list. Each removed question is replaced,
        in the same role, by a MATH train-split level-5 question (fetch_math_train.py), taken in the order sha256("23:math_replacement:<id>").
  Code (fit 60 / threshold 20): KodCode-HumanEval-like train split (BOB12311/kodcode-humaneval-like, revision 45d9e3b7, 217,840 rows), taken in the order sha256("23:code:<id>"); the
        first 60 that pass every filter are fit, the next 20 threshold.
  Filters (a candidate is skipped at the first that applies; counts recorded):
        excluded_id            its id (task_id with each character outside [A-Za-z0-9_.-] -> "_", the collaborator's form) is on the excluded list
        excluded_sibling       the same KodCode problem in its other variant (id without the trailing _I / _C) is on the list
        teammate_manifest      its id, sibling or normalised question text is in any of the collaborator's manifests: inputs/collab_manifests/ (their branch share/collab-checkpoints,
                               05133f6: MATH-500 l5/l1-4, MATH train tune200, KodCode held400/tune400, HumanEval, GSM8K) and results/wordlock_sweep_*/manifests on this account
        humaneval_*            the repository's HumanEval near-duplicate check (paper_manifests.HumanEvalDecontaminator: prompt, docstring, solution AST, tests, 5-gram Jaccard >= 0.55)
        math500_text           (math) its normalised problem text equals a MATH-500 problem
        no_tests / no_answer   (code) missing test, entry point or solution;  (math) no \\boxed{} answer in the solution
        prompt_tokens_gt_1024  the chat-template prompt (what the decoder sees) is longer than 1024 tokens
        duplicate_text         its normalised question text equals one already chosen
  The excluded list must resolve: every entry has to match a known MATH-500, GSM8K, HumanEval or KodCode id (aliases below); an unmatched entry stops the build, so a format we do not
  recognise can never let a test question through.
Writes manifests/new_questions.jsonl (to decode), manifests/split.json (ids by role and family, the 80 reused traces, filter counts, sha256 of every input and output),
       assets/prompt_ids.npz (chat-template prompt ids of all 160 questions) + assets/assets.json.
Usage: <venv python> build_split.py <path to message_excluded_ids.txt>"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ROOT = OUT.parents[1]
F2 = ROOT / "results/lctx_features2_20261111"
F3 = ROOT / "results/lctx_features3_20261115"
sys.path.insert(0, str(F2 / "source/src"))                       # the frozen decoder source of the collection (same prompt template as the F2 traces)
from regret_remasking.data import Example  # noqa: E402
from regret_remasking.locking_policy import _prepare_prompt  # noqa: E402
from regret_remasking.paper_experiment import _resolve_prompt  # noqa: E402
from regret_remasking.paper_manifests import Candidate, build_humaneval_decontaminator  # noqa: E402

SEED, N_FIT, N_THR, TOKEN_CAP = 23, 60, 20, 1024     # cap: a cost bound only; the collaborator's KodCode test prompts reach 939 tokens (42% > 256), so a tighter cap would skew the draw
SNAPSHOT = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
CHECKPOINT = Path(os.environ.get("TFD_CHECKPOINT", Path.home() / f".cache/huggingface/hub/models--GSAI-ML--LLaDA-8B-Instruct/snapshots/{SNAPSHOT}"))
KOD_REV = "45d9e3b725e585462fee2bb026e5e32a2eb0a8d7"
KOD_ARROW = Path.home() / f".cache/huggingface/datasets/BOB12311___kodcode-humaneval-like/default/0.0.0/{KOD_REV}/kodcode-humaneval-like-train.arrow"
M500_GLOB = str(Path.home() / ".cache/huggingface/datasets/HuggingFaceH4___math-500/default/0.0.0/*/math-500-test.arrow")
HE_PROMPT = "Complete the Python function below. Return only executable Python code, without Markdown fences or explanation.\n\n"

sha_b = lambda b: hashlib.sha256(b).hexdigest()
sha_f = lambda p: sha_b(Path(p).read_bytes())
rows = lambda p: [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
norm_id = lambda s: re.sub(r"[^A-Za-z0-9_.-]", "_", s.strip())     # the collaborator's example-id form: each character outside [A-Za-z0-9_.-] -> "_" ("KodCodeHumanEvalLike/Docs: X" -> "..._Docs__X")
norm_text = lambda s: " ".join(str(s).lower().split())
sibling = lambda i: re.sub(r"_[IC]$", "", i)
order_key = lambda kind, i: sha_b(f"{SEED}:{kind}:{i}".encode())


def read_arrow(p):
    import pyarrow as pa
    with open(p, "rb") as h:
        try:
            return pa.ipc.open_stream(h).read_all()
        except Exception:
            return pa.ipc.open_file(p).read_all()


def last_boxed(s: str) -> str | None:
    i = max(s.rfind("\\boxed{"), s.rfind("\\fbox{"))
    if i < 0:
        return None
    j = s.index("{", i) + 1
    depth = 1
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j:k]
    return None


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__.rsplit("Usage: ", 1)[1])
    excl_path = Path(sys.argv[1])
    excl_raw = [x.strip() for x in excl_path.read_text().splitlines() if x.strip() and not x.lstrip().startswith("#")]
    excl = {norm_id(x) for x in excl_raw}
    excl_sib = {sibling(x) for x in excl}
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(CHECKPOINT), trust_remote_code=True)
    prompt_ids = lambda e: _prepare_prompt(tok, _resolve_prompt(e), "cpu")[0][0].numpy().astype(np.int64)

    # ---- known id universes (to resolve the excluded list) ----
    m5 = rows(ROOT / "data/math500_level5.jsonl")
    m500 = read_arrow(sorted(glob.glob(M500_GLOB))[0]).to_pylist()
    for r in m5:                                                 # our ids are math500-l5-<row of HuggingFaceH4/MATH-500 test>; check that before using it as an alias
        assert norm_text(m500[r["source_index"]]["problem"]) == norm_text(r["question"]), r["id"]
    alias = {}
    for i, r in enumerate(m500):
        tag = "l5" if int(r["level"]) == 5 else "lt5"
        for a in (f"math500-{tag}-{i}", r["unique_id"], norm_id(r["unique_id"]), r["unique_id"].removesuffix(".json"), norm_id(r["unique_id"].removesuffix(".json"))):
            alias[a] = f"math500-{tag}-{i}"
    he = rows(ROOT / "data/humaneval.jsonl")
    for h in he:
        alias[h["task_id"]] = alias[norm_id(h["task_id"])] = norm_id(h["task_id"])
    kod = read_arrow(KOD_ARROW)
    kod_ids = [norm_id(t) for t in kod.column("task_id").to_pylist()]
    kod_set = set(kod_ids)
    tm_paths = sorted(glob.glob(str(OUT / "inputs/collab_manifests/*.jsonl"))) + sorted(glob.glob(str(ROOT / "results/wordlock_sweep_*/manifests/*.jsonl")))
    tm = [r for p in tm_paths for r in rows(p)]
    tm_ids = {norm_id(r["example_id"]) for r in tm}
    tm_sib = {sibling(i) for i in tm_ids}
    tm_text = {norm_text(r["question"]) for r in tm}
    gsm_ids = {norm_id(r["example_id"]) for r in tm if r["dataset"] == "gsm8k"}
    tm_dataset = {norm_id(r["example_id"]): r["dataset"] for r in tm}
    resolved = {}
    for x in excl:
        if x in alias:
            resolved[x] = "math500" if alias[x].startswith("math500") else "humaneval"
        elif x in kod_set:
            resolved[x] = "kodcode"
        elif x in tm_dataset:                                    # any id in the collaborator's own manifests (e.g. their MATH-train ids math-train-<n>); excluded by id and text
            resolved[x] = tm_dataset[x]
        elif x in gsm_ids or re.fullmatch(r"(gsm8k|GSM8K)[-_:].*", x):
            resolved[x] = "gsm8k"
    unmatched = sorted(excl - set(resolved))
    if unmatched:
        print(f"[build_split] STOP: {len(unmatched)} excluded entries match no known id, e.g. {unmatched[:8]}; extend the aliases before building", flush=True)
        return 1
    excl_math = {alias[x] for x in resolved if x in alias and alias[x].startswith("math500")}      # MATH-500 questions on the list (in our canonical id form)

    # ---- math ----
    split2 = json.loads((F2 / "manifests/split.json").read_text())
    f2rows = {r["example_id"]: r for r in rows(F2 / "manifests/fit_thr.jsonl")}
    keep = {role: [q for q in split2[f"{role}_questions"] if q not in excl_math] for role in ("fit", "thr")}
    need = {role: len(split2[f"{role}_questions"]) - len(keep[role]) for role in ("fit", "thr")}
    m500_text = {norm_text(r["problem"]) for r in m500}
    pool, mt_meta = [], json.loads((OUT / "data_cache/math_train.json").read_text())
    import pandas as pd
    for s, info in mt_meta["files"].items():
        p = OUT / f"data_cache/math_train/{s}.parquet"
        assert sha_f(p) == info["sha256"], p
        df = pd.read_parquet(p)
        for i, r in df.iterrows():
            if str(r["level"]).strip() == "Level 5":
                pool.append({"id": f"mathtrain-{s}-{i}", "subject": s, "row": int(i), "problem": r["problem"], "solution": r["solution"], "type": r["type"]})
    pool.sort(key=lambda r: order_key("math_replacement", r["id"]))
    counts = {"math": {}, "code": {}}
    bump = lambda fam, k: counts[fam].__setitem__(k, counts[fam].get(k, 0) + 1)
    chosen_text = {norm_text(f2rows[q]["question"]) for role in keep for q in keep[role]}
    new_math = {"fit": [], "thr": []}
    for r in pool:
        role = "fit" if len(new_math["fit"]) < need["fit"] else "thr" if len(new_math["thr"]) < need["thr"] else None
        if role is None:
            break
        t = norm_text(r["problem"])
        ans = last_boxed(r["solution"])
        e = {"dataset": "math", "example_id": r["id"], "question": r["problem"], "gold_answer": ans, "split": role, "family": "math",
             "metadata": {"level": 5, "subject": r["type"], "source": f"{mt_meta['repo']}@{mt_meta['revision']}:{r['subject']}/train", "source_index": r["row"], "collect_split": role}}
        reason = ("excluded_id" if r["id"] in excl else "teammate_manifest" if (r["id"] in tm_ids or t in tm_text) else "math500_text" if t in m500_text
                  else "no_answer" if not ans else "prompt_tokens_gt_1024" if len(prompt_ids(e)) > TOKEN_CAP else "duplicate_text" if t in chosen_text else None)
        if reason:
            bump("math", reason)
            continue
        chosen_text.add(t)
        new_math[role].append(e)
    if any(len(new_math[k]) != need[k] for k in need):
        print("[build_split] STOP: not enough math replacements", {k: len(v) for k, v in new_math.items()}, need, flush=True)
        return 1

    # ---- code ----
    dec = build_humaneval_decontaminator(he)
    cols = {c: kod.column(c).to_pylist() for c in ("task_id", "prompt", "canonical_solution", "test", "entry_point")}
    order = sorted(range(len(kod_ids)), key=lambda i: order_key("code", kod_ids[i]))
    new_code = {"fit": [], "thr": []}
    for i in order:
        role = "fit" if len(new_code["fit"]) < N_FIT else "thr" if len(new_code["thr"]) < N_THR else None
        if role is None:
            break
        qid, q, sol, test, ep = kod_ids[i], str(cols["prompt"][i]).strip(), str(cols["canonical_solution"][i]).rstrip("\n"), cols["test"][i], cols["entry_point"][i]
        t = norm_text(q)
        meta = {"canonical_solution": sol, "entry_point": ep, "source_index": i, "test": test, "collect_split": role}
        e = {"dataset": "kodcode", "example_id": qid, "question": q, "gold_answer": sol, "prompt_text": HE_PROMPT + q, "split": role, "family": "code", "metadata": meta}
        if qid in excl:
            reason = "excluded_id"
        elif sibling(qid) in excl_sib:
            reason = "excluded_sibling"
        elif qid in tm_ids or sibling(qid) in tm_sib or t in tm_text:
            reason = "teammate_manifest"
        elif not (q and sol and test and ep):
            reason = "no_tests"
        else:
            cand = Candidate(Example(qid, q, sol, "kodcode", meta), "code", "kodcode", KOD_ARROW, KOD_REV, "", e["prompt_text"], {})
            reason = dec.reason(cand)
            if reason is None:
                reason = "prompt_tokens_gt_1024" if len(prompt_ids(e)) > TOKEN_CAP else "duplicate_text" if t in chosen_text else None
        if reason:
            bump("code", reason)
            continue
        chosen_text.add(t)
        new_code[role].append(e)
    if len(new_code["fit"]) != N_FIT or len(new_code["thr"]) != N_THR:
        print("[build_split] STOP: not enough code questions", flush=True)
        return 1

    # ---- checks + outputs ----
    reused = keep["fit"] + keep["thr"]
    new = new_math["fit"] + new_math["thr"] + new_code["fit"] + new_code["thr"]
    fit_ids = keep["fit"] + [e["example_id"] for e in new_math["fit"] + new_code["fit"]]
    thr_ids = keep["thr"] + [e["example_id"] for e in new_math["thr"] + new_code["thr"]]
    all_ids = fit_ids + thr_ids
    bad = [q for q in all_ids if norm_id(q) in excl or q in excl_math or sibling(norm_id(q)) in excl_sib or norm_id(q) in tm_ids]
    assert len(set(all_ids)) == 160 and not bad, ("overlap", bad)
    M, A = OUT / "manifests", OUT / "assets"
    M.mkdir(exist_ok=True)
    A.mkdir(exist_ok=True)
    (M / "new_questions.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in new))
    prompts = {q: prompt_ids(f2rows[q]) for q in reused} | {e["example_id"]: prompt_ids(e) for e in new}
    f3p = dict(np.load(F3 / "assets/prompt_ids.npz"))
    assert all(np.array_equal(prompts[q], f3p[q]) for q in reused), "reused prompts differ from F3's assets"
    np.savez(A / "prompt_ids.npz", **prompts)
    (A / "assets.json").write_text(json.dumps({"prompt_ids_sha256": sha_f(A / "prompt_ids.npz"), "token_info": "results/lctx_features3_20261115/assets/token_info.npz (unchanged)",
                                               "token_info_sha256": sha_f(F3 / "assets/token_info.npz"), "n_questions": len(prompts),
                                               "prompt_lengths": {k: int(len(v)) for k, v in prompts.items()}}, indent=1) + "\n")
    fam = {q: "math" for q in reused} | {e["example_id"]: e["family"] for e in new}
    split = {"seed": SEED, "fit_questions": fit_ids, "thr_questions": thr_ids, "family": fam,
             "reused_from_features2": {"ids": reused, "traces": "results/lctx_features2_20261111/records/traces_G1"},
             "removed_from_features2": {role: [q for q in split2[f"{role}_questions"] if q in excl_math] for role in ("fit", "thr")},
             "counts": {"fit": {"math": N_FIT, "code": N_FIT}, "thr": {"math": N_THR, "code": N_THR}, "reused_math": len(reused), "new_math": sum(need.values()), "new_code": N_FIT + N_THR},
             "filter_counts": counts, "excluded_list": {"path": str(excl_path), "sha256": sha_f(excl_path), "entries": len(excl_raw), "by_dataset": {k: sum(v == k for v in resolved.values()) for k in set(resolved.values())}},
             "inputs_sha256": {"kodcode_train_arrow": sha_f(KOD_ARROW), "math500_level5": sha_f(ROOT / "data/math500_level5.jsonl"), "humaneval": sha_f(ROOT / "data/humaneval.jsonl"),
                               "features2_split": sha_f(F2 / "manifests/split.json"), "math_train": {s: v["sha256"] for s, v in mt_meta["files"].items()},
                               "teammate_manifests": {str(Path(p).relative_to(ROOT)): sha_f(p) for p in tm_paths}},
             "manifest_sha256": {"new_questions.jsonl": sha_f(M / "new_questions.jsonl")}}
    (M / "split.json").write_text(json.dumps(split, indent=1) + "\n")
    print(json.dumps({"removed_math": split["removed_from_features2"], "counts": split["counts"], "filters": counts, "excluded": split["excluded_list"]}, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
