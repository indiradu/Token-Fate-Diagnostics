"""CPU. Length grid, LLaDA-8B: every arm at 128, 256, 512 and 1024 answer tokens on the four sets, vs B0 at the same length.
Sources (first one holding a (length, set, arm, question) wins):
  engine: wordlock_sweep_20261130_lengths (128, 256; GSM8K 1024), wordlock_sweep_20261120 (HumanEval, MATH 512),
          wordlock_sweep_20261122_kodgsm (KodCode 512, GSM8K 256), wordlock_sweep_20261127_long (1024; GSM8K 512)
  d2Cache: wordlock_sweep_20261130_lengths_d2c (128, 256; WINO at 512 and GSM8K 256; GSM8K 1024),
          wordlock_sweep_20261122_d2c (512; GSM8K 256), wordlock_sweep_20261127_long_d2c (1024; GSM8K 512)
Works on partial records (each cell uses the questions its arm and B0 both have, n shown when short). Paired bootstrap over questions
(2000 draws, seed 23); * = 95% interval excludes 0. Speed = B0 wall-clock / arm wall-clock on the same questions (d2Cache's code costs
more per call than our engine, so its speeds read low).
Usage: <python> analyze_lengths.py <results dir> -> <results dir>/wordlock_sweep_20261130_lengths/{results.md,lengths.json}"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1]).resolve()
FOLDERS = ["wordlock_sweep_20261130_lengths", "wordlock_sweep_20261120", "wordlock_sweep_20261122_kodgsm", "wordlock_sweep_20261127_long",
           "wordlock_sweep_20261130_lengths_d2c", "wordlock_sweep_20261122_d2c", "wordlock_sweep_20261127_long_d2c"]
ARMS = ["D:Lctx-F3", "D:Lctx-0.8", "D:Learn2PD", "D:C-0.9", "D:TraceLock", "d2c:Conf-0.9", "d2c:WINO", "d2c:KLASS", "d2c:EB-Sampler"]
LENS = [128, 256, 512, 1024]
SETS = [("he164", "HumanEval", 164), ("math108", "MATH-108 (ours)", 108), ("kod_held", "KodCode-held", 150), ("gsm_held", "GSM8K-held", 100)]

by = {}
for f in FOLDERS:
    for p in sorted((R / f / "records").glob("*.jsonl")):
        if p.name.startswith(("smoke_", "valid_", "timing")):
            continue
        for x in p.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                if r.get("status") == "ok" and r.get("correct") is not None and r.get("repeat", 0) == 0 and r["arm"] in ARMS + ["B0"]:
                    by.setdefault((r["gen_length"], r["set"], r["arm"]), {}).setdefault(r["example_id"], r)


def cell(g, s, a):
    A, B = by.get((g, s, a), {}), by.get((g, s, "B0"), {})
    ids = sorted(set(A) & set(B))
    if len(ids) < 10:
        return None
    d = np.array([int(bool(A[q]["correct"])) - int(bool(B[q]["correct"])) for q in ids])
    bs = d[np.random.default_rng(23).integers(0, len(ids), size=(2000, len(ids)))].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=len(ids), net=int(d.sum()), lo=float(lo), hi=float(hi), sig=bool(hi < 0 or lo > 0),
                sp=sum(B[q]["latency_s"] for q in ids) / sum(A[q]["latency_s"] for q in ids),
                wpc=sum(A[q]["gen_length"] for q in ids) / sum(A[q]["nfe"] for q in ids),
                acc=sum(int(bool(A[q]["correct"])) for q in ids) / len(ids))


out = {"lens": LENS, "arms": ARMS, "sets": [], "complete": True}
L = ["# Length grid: LLaDA-8B at 128, 256, 512 and 1024 answer tokens", "",
     "Same setting as the sweep (dense, no cache, no early stop, block 32, temperature 0, same prompts and scorer); only the answer length changes. "
     "Every lock is the one fitted at 512 tokens, unchanged. Each cell: net change in correct answers vs B0 at the same length [95% CI], * = interval excludes 0, "
     "then speed vs B0. d2Cache arms run in d2Cache's code, which costs more per call, so their speeds read low.", ""]
for s, name, full in SETS:
    b0 = {g: by.get((g, s, "B0"), {}) for g in LENS}
    srow = {"set": s, "name": name, "full": full, "b0": {}, "cells": {}}
    L += [f"## {name}", "", "| Arm | " + " | ".join(f"{g} tokens" for g in LENS) + " |", "|---" * (len(LENS) + 1) + "|"]
    accs = []
    for g in LENS:
        n = len(b0[g])
        if n:
            k = sum(int(bool(r["correct"])) for r in b0[g].values())
            srow["b0"][g] = dict(n=n, correct=k)
            accs.append(f"{k}/{n} ({100 * k / n:.0f}%)")
        else:
            accs.append("-")
        if n < full:
            out["complete"] = False
    L.append("| B0 correct | " + " | ".join(accs) + " |")
    for a in ARMS:
        row = []
        for g in LENS:
            c = cell(g, s, a)
            srow["cells"].setdefault(a, {})[g] = c
            if c is None:
                row.append("-")
            else:
                if c["n"] < full:
                    out["complete"] = False
                row.append(f"{c['net']:+d} [{c['lo']:+.0f}, {c['hi']:+.0f}]{' *' if c['sig'] else ''}, {c['sp']:.1f}x" + (f" (n={c['n']})" if c["n"] < full else ""))
        L.append(f"| {a} | " + " | ".join(row) + " |")
    L.append("")
    out["sets"].append(srow)

o = R / "wordlock_sweep_20261130_lengths"
(o / "results.md").write_text("\n".join(L) + "\n")
(o / "lengths.json").write_text(json.dumps(out))
print("\n".join(L))
