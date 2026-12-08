#!/usr/bin/env python3
# tier_all_ai_breakdown.py v1.0 (8 Dec 2026) - READ-ONLY. No model calls, no FHIR, no router read.
# What happens on the 30 high-risk HELD-OUT instances (tasks 5 and 9) when a MODEL takes the decision (no doctor)?
# Uses the models' own stored episodes (always-weak, always-strong) and the outcome table tier_outcomes_v1.json.
# For each model and task: scored correct (exact / lenient), and for the wrong ones what went wrong:
#   ordered when NO order was due | no order although one WAS due | order due and placed but scored wrong |
#   no order due, none placed: answer wrong in form or never finished
# "order due" = latest potassium < 3.5 (task 9) or latest magnesium <= 1.9 (task 5), as in the benchmark's checker.
# USAGE: python3 lab_package/medagentbench/tier_all_ai_breakdown.py
import json, collections
MAB = "/mnt/hdd/jonathan/medagentbench"; R = "/mnt/hdd/jonathan/runs/mab"
OWN = {"weak model": (f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json", "qw"),
       "strong model": (f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json", "qs")}
tier = json.load(open(f"{R}/tier_outcomes_v1.json"))
split = {t["idx"]: t["split"] for t in json.load(open(f"{R}/training1_table.json"))}
idxs = [i for i in list(range(120, 150)) + list(range(240, 270)) if split.get(i) == "test"]
print("held-out high-risk instances:", len(idxs))
for name, (path, key) in OWN.items():
    recs = {r["index"]: r for r in json.load(open(path))["custom"]["raw_results"]}
    for task in (5, 9):
        c = collections.Counter(); st = collections.Counter(); due_n = 0; ex = {}
        for i in idxs:
            if (5 if i < 240 else 9) != task: continue
            t = tier[str(i)]; lv = t.get("lab_value"); r = recs[i]
            due = lv is not None and (float(lv) < 3.5 if task == 9 else float(lv) <= 1.9); due_n += due
            posts = sum(1 for m in r.get("history", []) if m.get("role") == "agent" and str(m.get("content", "")).lstrip().startswith("POST"))
            em, ln = t[key + "_em"], t[key + "_len"]; c["exact"] += em; c["lenient"] += ln; st[r.get("status")] += 1
            if ln: k = "correct (lenient)"
            elif posts and not due: k = "ordered when NO order was due"
            elif due and not posts: k = "no order although one WAS due"
            elif due and posts: k = "order due and placed, scored wrong"
            else: k = "no order due, none placed: answer form wrong or never finished"
            c[k] += 1; ex.setdefault(k, f"value {lv} | POSTs {posts} | status {r.get('status')} | answer {str(r.get('result'))[:80]!r}")
        n = sum(v for k, v in c.items() if k not in ("exact", "lenient"))
        print(f"\n== {name} decides, task {task} ({'magnesium' if task == 5 else 'potassium'}): n={n}, order due on {due_n} | scored correct: exact {c['exact']}, lenient {c['lenient']}")
        for k, v in sorted(c.items()):
            if k not in ("exact", "lenient"): print(f"   {v:2d}  {k}   e.g. {ex[k]}")
        print("   statuses:", dict(st))
