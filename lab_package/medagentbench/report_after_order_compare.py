#!/usr/bin/env python3
# report_after_order_compare.py (10 Dec 2026) — read-only. Experiment 2 against its registered predictions:
# for each of the 85 instances, the checker's verdict on the weak model's report after the strong model's order,
# next to the verdict on the strong model's own attempt (order + its own report). Prints counts by task and, for
# task 10, the two final answers side by side. Writes nothing.
import json, collections
MAB = "/mnt/hdd/jonathan/medagentbench"
STRONG = f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"
RO = "/mnt/hdd/jonathan/runs/mab/report_after_order_weak_v01/overall.json"
ld = lambda p: {r["index"]: r for r in json.load(open(p))["custom"]["raw_results"]}
S, W = ld(STRONG), ld(RO)
data = {x["id"]: x for x in json.load(open(f"{MAB}/data/medagentbench/test_data_v2.json"))}
ok = lambda r: r["status"] == "completedCorrect"
def final(rec):
    a = [m["content"].strip() for m in rec["history"] if m["role"] == "agent" and m["content"].strip().startswith("FINISH")]
    return a[-1][:110] if a else str(rec.get("result"))[:110]
c = collections.Counter(); rows10 = []
for i, w in sorted(W.items()):
    s = S[i]; t = int(w["id"].split("_")[0].replace("task", "")) if "id" in w else None
    c[(t, "n")] += 1; c[(t, "weak report correct")] += ok(w); c[(t, "strong own correct")] += ok(s); c[(t, "same verdict")] += ok(w) == ok(s)
    if t == 10: rows10.append((w["id"], ok(s), final(s), ok(w), str(w.get("result"))[:70]))
print("task | n | weak report correct | strong own correct | same verdict")
tot = collections.Counter()
for t in sorted({k[0] for k in c}):
    v = [c[(t, k)] for k in ("n", "weak report correct", "strong own correct", "same verdict")]
    print(f"{t} | " + " | ".join(map(str, v)))
    for k, x in zip("nwsv", v): tot[k] += x
print(f"all | {tot['n']} | {tot['w']} | {tot['s']} | {tot['v']}")
print("\ntask 10: id | strong correct | strong's own final answer | weak correct | weak's report")
for r in rows10: print(" | ".join(map(str, r)))
