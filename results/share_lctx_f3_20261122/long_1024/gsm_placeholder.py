import sys, json, collections, re, glob
R = collections.defaultdict(dict)
for f in glob.glob("records/gsm_held*.jsonl"):
    for l in open(f):
        if l.strip():
            r = json.loads(l); R[r["arm"]][r["example_id"]] = r
num = lambda s: float(s.replace(",", "").rstrip("."))
def gold(t):
    m = re.findall(r"####\s*\$?(-?\d[\d,]*\.?\d*)", t); return num(m[-1]) if m else None
for a in R:
    if a == "B0": continue
    lost = [q for q in R["B0"] if R["B0"][q]["correct"] and not R[a][q]["correct"]]
    ph = rec = 0
    for q in lost:
        t = R[a][q]["text"]
        if "<answer>" not in t: continue
        ph += 1
        nums = re.findall(r"-?\d[\d,]*\.?\d*", t[:t.rfind("<answer>")])
        g = gold(R["B0"][q]["text"])
        rec += bool(nums) and g is not None and num(nums[-1]) == g
    print(f"{a}: lost {len(lost)}, ended '#### <answer>' {ph}, of those last number right {rec}")
