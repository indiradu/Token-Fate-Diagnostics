"""CPU. GSM8K-held, LLaDA-8B: how many answers per arm and length contain the prompt's template copied literally ("#### <answer>"),
which the strict scorer cannot read as a number. Same sources and first-wins rule as analyze_lengths.py.
Usage: <python> gsm_template_rate.py <results dir>"""
import collections
import json
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
FOLDERS = ["wordlock_sweep_20261130_lengths", "wordlock_sweep_20261122_kodgsm", "wordlock_sweep_20261127_long",
           "wordlock_sweep_20261130_lengths_d2c", "wordlock_sweep_20261122_d2c", "wordlock_sweep_20261127_long_d2c"]
seen = {}
for f in FOLDERS:
    for p in sorted((R / f / "records").glob("*.jsonl")):
        if "gsm" not in p.name or p.name.startswith(("smoke_", "valid_")):
            continue
        for x in p.read_text().splitlines():
            if x.strip():
                r = json.loads(x)
                if r.get("status") == "ok" and r.get("repeat", 0) == 0 and r["set"] == "gsm_held":
                    seen.setdefault((r["gen_length"], r["arm"], r["example_id"]), r)
t = collections.defaultdict(lambda: [0, 0])
for (g, a, _), r in seen.items():
    t[(a, g)][0] += 1
    t[(a, g)][1] += "<answer>" in (r.get("text") or "")
print("answers containing the literal template, per arm and length")
for a in sorted({a for a, _ in t}):
    print(f"{a:16s}", " ".join(f"{g}:{t[(a, g)][1]:3d}/{t[(a, g)][0]}" for g in [128, 256, 512, 1024] if (a, g) in t))
