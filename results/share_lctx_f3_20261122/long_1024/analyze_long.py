"""CPU. Long-sequence sweep, LLaDA-8B, 1024 answer tokens (GSM8K-held 512): engine arms (wordlock_sweep_20261127_long) and d2Cache arms (wordlock_sweep_20261127_long_d2c),
with the same arms at 512 tokens (wordlock_sweep_20261120 + _20261122_kodgsm + _20261122_d2c) for the length comparison. Works on partial records: every row uses the
questions that row's arm and its reference both have, and prints n. Paired bootstrap over questions (2000 draws, seed 23); * = 95% interval excludes 0.
Usage: <python> analyze_long.py <results dir> -> <results dir>/wordlock_sweep_20261127_long/results.md"""
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1]).resolve()
LONG = ["wordlock_sweep_20261127_long", "wordlock_sweep_20261127_long_d2c"]
SHORT = ["wordlock_sweep_20261120", "wordlock_sweep_20261122_kodgsm", "wordlock_sweep_20261122_d2c"]
ENG = ["D:C-0.9", "D:TraceLock", "D:Lctx-0.8", "D:Lctx-F3", "D:Learn2PD"]
D2C = ["d2c:Conf-0.9", "d2c:KLASS", "d2c:EB-Sampler", "d2c:WINO", "d2c:PC-Sampler"]
LEN = {"he164": (1024, 512), "math108": (1024, 512), "kod_held": (1024, 512), "gsm_held": (512, 256)}
SETS = [("he164", "HumanEval"), ("math108", "MATH-108 (ours)"), ("kod_held", "KodCode-held"), ("gsm_held", "GSM8K-held")]


def load(folders):
    by = {}
    for f in folders:
        for p in sorted((R / f / "records").glob("*.jsonl")):
            if p.name.startswith(("smoke_", "valid_", "timing")):
                continue
            for x in p.read_text().splitlines():
                if x.strip():
                    r = json.loads(x)
                    if r.get("status") == "ok" and r.get("correct") is not None and r.get("repeat", 0) == 0:
                        by.setdefault(r["set"], {}).setdefault(r["arm"], {}).setdefault(r["example_id"], r)
    return by


LB, SB = load(LONG), load(SHORT)


def cmp(by, s, a, ref, only=None):
    A, B = by.get(s, {}).get(a, {}), by.get(s, {}).get(ref, {})
    ids = sorted(set(A) & set(B) & (set(only) if only is not None else set(A)))
    if len(ids) < 10:
        return None
    d = np.array([int(bool(A[q]["correct"])) - int(bool(B[q]["correct"])) for q in ids])
    bs = d[np.random.default_rng(23).integers(0, len(ids), size=(2000, len(ids)))].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    sp = sum(B[q]["latency_s"] for q in ids) / sum(A[q]["latency_s"] for q in ids)
    calls = np.mean([A[q]["nfe"] for q in ids])
    wpc = sum(A[q]["gen_length"] for q in ids) / sum(A[q]["nfe"] for q in ids)
    return dict(ids=ids, n=len(ids), corr=sum(int(bool(A[q]["correct"])) for q in ids), ref=sum(int(bool(B[q]["correct"])) for q in ids), net=int(d.sum()), lo=lo, hi=hi,
                sig=hi < 0 or lo > 0, sp=sp, calls=calls, wpc=wpc, mspc=1000 * sum(A[q]["latency_s"] for q in ids) / sum(A[q]["nfe"] for q in ids))


def f(c):
    return f"{c['net']:+d} [{c['lo']:+.0f}, {c['hi']:+.0f}]" + (" *" if c["sig"] else "")


L = ["# Long sequences: LLaDA-8B at 1024 answer tokens (GSM8K-held 512), PARTIAL", "",
     "Same setting as the 512-token sweep (dense, no cache, no early stop, block 32, temperature 0, same prompts and scorer); only the answer length doubles. Every lock is the one fitted at "
     "512 tokens, unchanged. B0 = the paper decoder, one word per call (1024 calls; 512 on GSM8K). d2c rows run in d2Cache's code, which costs about 2x our engine per call at this length "
     "(1.45x at 512), so their speed vs B0 reads low: compare them by calls and words per call, or against d2c:Conf-0.9. PC-Sampler runs on HumanEval and GSM8K only.",
     "Rows use the questions that the arm and its reference both have so far (n). Net = paired change in correct answers; * = 95% interval excludes 0. "
     "Last column = the same arm vs B0 at half the length (512; GSM8K 256) on the same questions, from the earlier sweep.", ""]
for s, sn in SETS:
    rows = []
    for a in ENG + D2C:
        c = cmp(LB, s, a, "B0")
        if c is None:
            continue
        c5 = cmp(SB, s, a, "B0", only=c["ids"])
        rows.append((c["sp"], f"| {a} | {c['n']} | {c['corr']} vs {c['ref']} | {f(c)} | {c['sp']:.2f}x | {c['calls']:.1f} | {c['wpc']:.2f} | {c['mspc']:.0f} | "
                              + (f"{f(c5)}, {c5['sp']:.2f}x" + (f" (n {c5['n']})" if c5["n"] != c["n"] else "") if c5 else "-") + " |"))
    if rows:
        L += [f"## {sn}: vs B0 at {LEN[s][0]} tokens", "", f"| Arm | n | correct (arm vs B0) | net vs B0 [95% CI] | speed vs B0 | calls | words per call | ms per call | at {LEN[s][1]}: net vs B0, speed |",
              "|---|" + "---|" * 8] + [r for _, r in sorted(rows, key=lambda t: -t[0])] + [""]
    rows = []
    for a in D2C[1:]:
        c = cmp(LB, s, a, "d2c:Conf-0.9")
        if c is None:
            continue
        rows.append(f"| {a} | {c['n']} | {c['corr']} vs {c['ref']} | {f(c)} | {c['sp']:.2f}x | {c['calls']:.1f} | {c['wpc']:.2f} |")
    if rows:
        L += [f"## {sn}: d2Cache arms vs d2c:Conf-0.9 at {LEN[s][0]} tokens", "", "| Arm | n | correct (arm vs Conf-0.9) | net vs Conf-0.9 [95% CI] | speed vs Conf-0.9 | calls | words per call |",
              "|---|" + "---|" * 6] + rows + [""]
out = R / LONG[0] / "results.md"
out.write_text("\n".join(L) + "\n")
print("\n".join(L))
