"""CPU. Fits Lctx-F3code: Lctx-F3's recipe unchanged, on the code-augmented split (PREREGISTERED.md, Fit). Only the training questions differ from Lctx-F3.
  inputs   the 23 of Lctx-F3: six + groups h, i, k, j (features3_lib.compute; token table and prompt ids from assets/)
  rows     not EOS/EOT and not written on their own call (features2_lib.select_rows 'not_written')
  learner  HistGradientBoosting, 200 rounds, lr 0.1, early stopping off, seed 23 (features2_lib.default_template / fit_gbm)
  lambda   the lowest score whose pooled precision on the threshold rows (math + code, 40 questions) reaches C-0.8's pooled precision on the same rows (features2_lib.pooled_lambda)
R1 (first): the same code on the original 60/20 MATH split must reproduce Lctx-F3 (results/compare_grid_20261117/rules/rules.json): lambda, AUROC and admitted share to 1e-9; else exit 1,
nothing written. Then the refit. Descriptive only (no decision depends on them): AUROC, admitted share and precision on the threshold rows per family, and the same for Lctx-F3 scored on
these rows. No test-set question is read.
Writes rules/Lctx-F3code/Lctx-F3code.pkl, rules/rules.json, validation/fit_refit.json.
Usage: <venv python> fit_refit.py"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
ROOT = OUT.parents[1]
F2DIR, F3DIR, GRID = ROOT / "results/lctx_features2_20261111", ROOT / "results/lctx_features3_20261115", ROOT / "results/compare_grid_20261117"
sys.path.insert(0, str(ROOT / "src"))
from regret_remasking.context_rules import ContextRule  # noqa: E402
_spec = importlib.util.spec_from_file_location("fit_ablation3_refit", F3DIR / "orchestration/fit_ablation3.py")
A = importlib.util.module_from_spec(_spec)
sys.path.insert(0, str(F3DIR / "orchestration"))
_spec.loader.exec_module(A)
FL = A.FL
import pandas as pd  # noqa: E402

SEED, NAME = 23, "Lctx-F3code"
FEATS = A.SIX + A.HIKJ
assert len(FEATS) == 23


def fit_one(fit, thr):
    fit, thr = FL.select_rows(fit, "not_written"), FL.select_rows(thr, "not_written")
    y, conf = thr["y"].to_numpy(), thr["confidence"].to_numpy()
    target = float(y[conf >= 0.8].mean())
    model = FL.fit_gbm(fit, FL.default_template(), SEED, FEATS)
    s = model.predict_proba(thr[FEATS].to_numpy("float32"))[:, 1]
    lam = FL.pooled_lambda(s, y, target)
    return model, fit, thr, s, target, lam


def describe(thr, s, lam):
    y, conf = thr["y"].to_numpy(), thr["confidence"].to_numpy()
    out = {}
    for fam in ["all"] + sorted(thr["family"].unique()):
        m = np.ones(len(thr), bool) if fam == "all" else (thr["family"] == fam).to_numpy()
        a = s[m] >= lam
        out[fam] = {"questions": int(thr.loc[m, "example_id"].nunique()), "rows": int(m.sum()), "auroc": FL.auroc(y[m], s[m]), "share": float(a.mean()),
                    "precision": float(y[m][a].mean()) if a.any() else None, "c08_share": float((conf[m] >= 0.8).mean()), "c08_precision": float(y[m][conf[m] >= 0.8].mean())}
    return out


def main() -> int:
    info, f3_prompts, _ = A.load_assets()
    meta = json.loads((OUT / "assets/assets.json").read_text())
    assert hashlib.sha256((OUT / "assets/prompt_ids.npz").read_bytes()).hexdigest() == meta["prompt_ids_sha256"]
    assert hashlib.sha256((F3DIR / "assets/token_info.npz").read_bytes()).hexdigest() == meta["token_info_sha256"]
    prompts = dict(np.load(OUT / "assets/prompt_ids.npz"))

    # R1: reproduce Lctx-F3 on its own split
    s2 = json.loads((F2DIR / "manifests/split.json").read_text())
    ref = json.loads((GRID / "rules/rules.json").read_text())["rules"]["Lctx-F3"]
    f, _ = A.load_with_features(F2DIR / "records/traces_G1", s2["fit_questions"], info, f3_prompts)
    t, _ = A.load_with_features(F2DIR / "records/traces_G1", s2["thr_questions"], info, f3_prompts)
    f3model, _, t3, s3, _, lam3 = fit_one(f, t)
    r1 = {"lambda": lam3, "ref_lambda": ref["lambda"], "auroc": FL.auroc(t3["y"].to_numpy(), s3), "ref_auroc": ref["auroc_thr"], "share": float((s3 >= lam3).mean()), "ref_share": ref["share_thr"]}
    r1["ok"] = all(abs(r1[k] - r1["ref_" + k]) < 1e-9 for k in ("lambda", "auroc", "share"))
    print("[R1]", r1, flush=True)
    if not r1["ok"]:
        print("[R1] FAILED: Lctx-F3 is not reproduced; no rule written", flush=True)
        return 1

    # the refit
    split = json.loads((OUT / "manifests/split.json").read_text())
    reused = set(split["reused_from_features2"]["ids"])
    fam = split["family"]

    def load(ids):
        parts = []
        for tdir, group in ((F2DIR / "records/traces_G1", [q for q in ids if q in reused]), (OUT / "records/traces_G1", [q for q in ids if q not in reused])):
            if group:
                df, metas = A.load_with_features(tdir, group, info, prompts)
                assert all(m["prompt_len_equals_min_position"] for m in metas.values()), "prompt length does not match a trace"
                parts.append(df)
        df = pd.concat(parts, ignore_index=True)
        df["family"] = df["example_id"].map(fam)
        assert df["family"].notna().all() and df["example_id"].nunique() == len(ids)
        return df

    fit_all, thr_all = load(split["fit_questions"]), load(split["thr_questions"])
    model, fit, thr, s, target, lam = fit_one(fit_all, thr_all)
    if lam is None:
        print("[fit] no lambda reaches the target", flush=True)
        return 1
    d = OUT / "rules" / NAME
    d.mkdir(parents=True, exist_ok=True)
    rule = ContextRule("gbm", lam, features=list(FEATS), payload=model, name=NAME)
    path = d / f"{NAME}.pkl"
    rule.save(path)
    back = ContextRule.load(path)
    assert np.allclose(back.scores({k: thr[k].to_numpy() for k in FEATS}), s)
    desc = describe(thr, s, lam)
    s_old = f3model.predict_proba(thr[FEATS].to_numpy("float32"))[:, 1]
    desc_old = describe(thr, s_old, lam3)
    rules = {"rules": {NAME: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "lambda": lam, "target_precision": target, "row_filter": "not_written", "features": list(FEATS),
                              "fit_rows": int(len(fit)), "thr_rows": int(len(thr)), "fit_rows_by_family": fit["family"].value_counts().to_dict(),
                              "thr_rows_by_family": thr["family"].value_counts().to_dict(), "auroc_thr": desc["all"]["auroc"], "share_thr": desc["all"]["share"],
                              "precision_thr": desc["all"]["precision"]}},
             "seed": SEED, "split": "results/lctx_refit_code_20261210/manifests/split.json",
             "traces": {"reused_math": "results/lctx_features2_20261111/records/traces_G1", "new": "results/lctx_refit_code_20261210/records/traces_G1"}}
    (OUT / "rules/rules.json").write_text(json.dumps(rules, indent=1) + "\n")
    (OUT / "validation").mkdir(exist_ok=True)
    (OUT / "validation/fit_refit.json").write_text(json.dumps({"R1": r1, "Lctx-F3code_on_thr": desc, "Lctx-F3_on_thr": desc_old}, indent=1) + "\n")
    print(f"[{NAME}] lambda {lam:.10f} target {target:.5f} sha256 {rules['rules'][NAME]['sha256'][:16]}", flush=True)
    for k in desc:
        print(f"  thr {k:5s} new: AUROC {desc[k]['auroc']:.4f} share {desc[k]['share']:.4f} prec {desc[k]['precision']}  |  Lctx-F3: AUROC {desc_old[k]['auroc']:.4f} "
              f"share {desc_old[k]['share']:.4f} prec {desc_old[k]['precision']}  |  C-0.8 share {desc[k]['c08_share']:.4f} prec {desc[k]['c08_precision']:.5f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
