"""Login node (network, no GPU). Downloads the MATH train split (EleutherAI/hendrycks_math, pinned revision, 7 subjects) used ONLY as the pool of replacement math questions
(PREREGISTERED.md, Split). The MATH train split is disjoint from MATH test, of which MATH-500 is a subset, so no replacement can be a MATH-500 question; build_split.py still checks the
problem text against all 500.
Writes data_cache/math_train/<subject>.parquet and data_cache/math_train.json (revision, url and sha256 per file). Re-running verifies the recorded sha256 instead of re-downloading.
Usage: python3 fetch_math_train.py"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

OUT = Path(__file__).resolve().parents[1]
REPO, REV = "EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3"
SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]


def main() -> None:
    d = OUT / "data_cache/math_train"
    d.mkdir(parents=True, exist_ok=True)
    meta_p = OUT / "data_cache/math_train.json"
    old = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    files = {}
    for s in SUBJECTS:
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{s}/train-00000-of-00001.parquet"
        p = d / f"{s}.parquet"
        if not p.exists():
            with urllib.request.urlopen(url, timeout=120) as r:
                p.write_bytes(r.read())
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        if s in old.get("files", {}) and old["files"][s]["sha256"] != sha:
            raise SystemExit(f"{p} does not match the recorded sha256")
        files[s] = {"url": url, "sha256": sha, "bytes": p.stat().st_size}
        print(s, sha[:16], files[s]["bytes"], flush=True)
    meta_p.write_text(json.dumps({"repo": REPO, "revision": REV, "split": "train", "files": files}, indent=1) + "\n")


if __name__ == "__main__":
    main()
