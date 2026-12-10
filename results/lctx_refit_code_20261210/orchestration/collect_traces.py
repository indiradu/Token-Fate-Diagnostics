"""GPU. Records the G1 traces of the new questions (manifests/new_questions.jsonl) with lctx_features2_20261111's own runner settings: its frozen decoder source, its collect_cfg
(ONE WORD PER CALL: lock topk 1, no first-EOS truncation, 32-blocks with a dense call at each block start, P4 = blank-row partial refresh every 4th call from layer 11, 512 answer tokens)
and its row labelling (features2_lib.labelled_rows: y = proposal == final token). Nothing here changes a decode setting.
R0 (first, before any new question): re-decodes the first 2 reused MATH questions and compares with their F2 traces. Required: the same calls, positions, tokens and labels (else exit 1,
nothing recorded). The max abs difference of the six inputs is logged (bit equality is expected on the same GPU type but is not required).
Writes records/traces_G1/<id>.npz, records/collect_G1.jsonl, records/repro_R0.json. Resumable (skips existing npz).
Usage: <venv python> collect_traces.py"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
F2 = OUT.parent / "lctx_features2_20261111"
sys.path.insert(0, str(F2 / "orchestration"))
import common as C  # noqa: E402  (F2's: frozen source on sys.path, collect_cfg, model loading, GPU guard)
import features2_lib as FL  # noqa: E402
import numpy as np  # noqa: E402

assert C.OUT == F2 and str(C.SRC) == str(F2 / "source/src"), "must run on F2's frozen decoder source"


def decode(ctx, e, cfg):
    ids = C.prompt_ids(ctx, e)
    res = C.decode_selective(ctx["model"], ids, cfg)
    return ids, res, FL.labelled_rows(res.collected, res.tokens, int(ids.shape[1]), res.refresh_kind, e["example_id"])


def main() -> int:
    tdir = OUT / "records/traces_G1"
    tdir.mkdir(parents=True, exist_ok=True)
    log = OUT / "records/collect_G1.jsonl"
    split = json.loads((OUT / "manifests/split.json").read_text())
    new = C.rows(OUT / "manifests/new_questions.jsonl")
    fit = [e for e in new if e["split"] == "fit"]
    thr = [e for e in new if e["split"] == "thr"]
    order = []
    for i in range(max(len(fit), len(thr))):                     # as F2: 3 fit, 1 threshold, repeating
        order += fit[3 * i:3 * i + 3] + thr[i:i + 1]
    order = list(dict((e["example_id"], e) for e in order).values())
    assert len(order) == len(new)
    cfg = C.collect_cfg()
    C.gpu_guard()
    model, tok = C.load_model()
    ctx = {"model": model, "tok": tok}

    f2rows = {r["example_id"]: r for r in C.rows(F2 / "manifests/fit_thr.jsonl")}
    r0 = {}
    for qid in split["reused_from_features2"]["ids"][:2]:
        _, _, rows = decode(ctx, f2rows[qid], cfg)
        z = np.load(FL.trace_path(F2 / "records/traces_G1", qid), allow_pickle=False)
        same = len(z["position"]) == len(rows["position"]) and all(np.array_equal(z[k], rows[k]) for k in ("call", "position", "token", "y"))
        r0[qid] = {"same_trajectory_and_labels": bool(same),
                   "six_max_abs_diff": float(max(np.abs(z[f].astype(np.float64) - rows[f].astype(np.float64)).max() for f in FL.FEATURES)) if same else None,
                   "all_columns_bit_equal": bool(same and all(np.array_equal(z[k], rows[k]) for k in z.files if k in rows))}
        print(f"[R0] {qid} {r0[qid]}", flush=True)
    (OUT / "records/repro_R0.json").write_text(json.dumps({"ok": all(v["same_trajectory_and_labels"] for v in r0.values()), "questions": r0}, indent=1) + "\n")
    if not all(v["same_trajectory_and_labels"] for v in r0.values()):
        print("[R0] FAILED: the F2 traces are not reproduced; nothing recorded", flush=True)
        return 1

    done = {p.stem for p in tdir.glob("*.npz")}
    started = time.time()
    for i, e in enumerate(order):
        qid = e["example_id"]
        if FL.trace_path(tdir, qid).stem in done:
            continue
        C.gpu_guard()
        ids, res, rows = decode(ctx, e, cfg)
        dchk, rchk = FL.derive_check(rows), FL.range_check(rows)
        if dchk["ok"] is False:
            print(f"[collect] WARNING V2 mismatch on {qid}: {dchk['mismatches']}", flush=True)
        if not rchk["ok"]:
            print(f"[collect] WARNING V4 range violation on {qid}: {rchk['violations']}", flush=True)
        np.savez_compressed(FL.trace_path(tdir, qid), **{k: v for k, v in rows.items()})
        keep = ~np.isin(rows["token"], [FL.EOS_ID, FL.EOT_ID])
        C.append(log, {"example_id": qid, "split": e["split"], "family": e["family"], "geometry": "G1", "nfe": res.nfe, "latency_s": res.latency_s, "prompt_len": int(ids.shape[1]),
                       "rows": int(len(rows["y"])), "rows_non_eos": int(keep.sum()), "rows_written_now": int(rows["written_now"].sum()),
                       "y_mean_non_eos": float(rows["y"][keep].mean()) if keep.any() else None, "first_eos": C.first_eos(res.tokens),
                       "dense_calls": sum(1 for k in res.refresh_kind if k in ("first", "dense")), "partial_calls": sum(1 for k in res.refresh_kind if k == "partial"),
                       "v2_derive_ok": dchk["ok"], "v4_ranges_ok": rchk["ok"]})
        print(f"[collect] {i + 1}/{len(order)} {qid} calls={res.nfe} rows={len(rows['y'])} V2={dchk['ok']} V4={rchk['ok']} {(time.time() - started) / 60:.1f} min", flush=True)
    print("[collect] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
