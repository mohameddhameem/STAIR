#!/usr/bin/env python3
# potassium_report_breakdown.py v1.0 (8 Dec 2026) - READ-ONLY. No model calls, no FHIR, no held-out routing read.
# Why does a model fail on the potassium task (task 9) AFTER the doctor has taken the decision?
# Sorts the stored "doctor then model" episodes into plain categories, per source file:
#   A ran out of context        status "agent context limit" (the inherited transcript does not fit the model)
#   B never finished            stopped at the round limit without a final answer
#   C finished, right value     final answer contains the latest potassium value, still scored wrong (format / extra order)
#   D finished, wrong value     final answer has a different number
#   E finished, no number       final answer has no number at all
#   OK scored correct
# It also counts episodes where the model sent another POST (order) after the doctor's decision.
# USAGE: python3 lab_package/medagentbench/potassium_report_breakdown.py
import json, re, collections, os
R = "/mnt/hdd/jonathan/runs/mab"
SOURCES = [("strong model, doctor after the weak model's rounds", f"{R}/doctor_continuations_strong_t9trainer/overall.json"),
           ("weak model, doctor after the weak model's rounds",   f"{R}/doctor_continuations_weak_t9trainer/overall.json"),
           ("strong model, doctor at round 1 (test 15)",          f"{R}/doctor_continuations_strong_test/overall.json"),
           ("weak model, doctor at round 1",                      f"{R}/doctor_continuations_v01/overall.json")]
tier = json.load(open(f"{R}/tier_outcomes_v1.json"))
split = {t["idx"]: t["split"] for t in json.load(open(f"{R}/training1_table.json"))}
def nums(s): return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", str(s))]
def classify(r, lv):
    st = r.get("status", "")
    if st == "completedCorrect": return "OK"
    if "context" in st: return "A ran out of context"
    ans = r.get("result")
    if ans is None or "limit" in st: return "B never finished"
    n = nums(ans)
    if lv is not None and any(abs(x - float(lv)) < 1e-6 for x in n): return "C finished, right value"
    return "D finished, wrong value" if n else "E finished, no number"
for name, path in SOURCES:
    if not os.path.exists(path): print(f"\n== {name}: file missing"); continue
    recs = [r for r in json.load(open(path))["custom"]["raw_results"] if r["index"] >= 240]
    for label, rs in (("all", recs), ("held-out test", [r for r in recs if split.get(r["index"]) == "test"])):
        c = collections.Counter(); posts = 0; rounds = []; ex = {}
        for r in rs:
            lv = tier.get(str(r["index"]), {}).get("lab_value")
            k = classify(r, lv); c[k] += 1
            h = r.get("history", []); d = max([i for i, m in enumerate(h) if "Doctor's decision" in str(m.get("content", ""))] or [-1])
            after = [m for m in h[d + 1:] if m.get("role") == "agent"] if d >= 0 else []
            posts += any("POST" in str(m.get("content", ""))[:12] for m in after); rounds.append(len(after))
            ex.setdefault(k, f"value {lv} | answer {str(r.get('result'))[:90]!r} | status {r.get('status')}")
        print(f"\n== {name} | {label}: n={len(rs)} | " + " | ".join(f"{k}: {v}" for k, v in sorted(c.items())))
        if rs: print(f"   model rounds after the doctor: mean {sum(rounds)/len(rounds):.1f}, max {max(rounds)} | episodes with another POST after the doctor: {posts}")
        if label == "all":
            for k, v in sorted(ex.items()): print(f"   example {k}: {v}")
