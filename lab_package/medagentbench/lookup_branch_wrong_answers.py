#!/usr/bin/env python3
# lookup_branch_wrong_answers.py v1.0 (9 Dec 2026) - READ-ONLY. No model calls, writes nothing.
# Question: after the strong model's first lookup, the weak model finishes but is scored wrong on 91 of 120
# train+validation instances. Are those answers wrong in substance or only in their form?
# Per task (train+validation, variant WITHOUT the weak attempt, first lookup escalated) it prints: instances, scored
# correct, always-weak and always-strong correct on the same instances, how many answers are a well-formed list,
# and up to 3 wrong answers next to the benchmark's reference answer where the data file has one ("sol").
# USAGE: python3 lab_package/medagentbench/lookup_branch_wrong_answers.py
import json, os, collections
R = os.environ.get("LB_RUNS", "/mnt/hdd/jonathan/runs/mab")
DATA = os.environ.get("LB_DATA", "/mnt/hdd/jonathan/medagentbench/data/medagentbench/test_data_v2.json")
T = {t["idx"]: t for t in json.load(open(os.environ.get("LB_TABLE", f"{R}/training1_table.json")))}
data = json.load(open(DATA))
W = [json.loads(l) for l in open(f"{R}/lookup_branches_v01/weak.jsonl")]
W = [r for r in W if r["round"] == 1 and T[r["index"]]["split"] != "test"]
def wellformed(x):
    try: return isinstance(json.loads(x), list)
    except Exception: return False
by = collections.defaultdict(list)
for r in W: by[r["id"].split("_")[0]].append(r)
print(f"lookup_branch_wrong_answers v1.0 | first lookup by the strong model, then the weak model | train+validation | {len(W)} instances")
for task in sorted(by, key=lambda s: int(s[4:])):
    v = by[task]; n = len(v); ok = [r for r in v if r["status"] == "completedCorrect"]; bad = [r for r in v if r["status"] != "completedCorrect"]
    print(f"\n=== {task}: {n} instances | correct {len(ok)} | always-weak {sum(T[r['index']]['qw'] for r in v)} | always-strong {sum(T[r['index']]['qs'] for r in v)} "
          f"| answer is a well-formed list {sum(wellformed(r['result']) for r in v if r['result'] is not None)} of {n} | ends {dict(collections.Counter(r['status'] for r in v))}")
    print("   question:", " ".join(str(data[v[0]["index"]].get("instruction", "")).split())[:230])
    for r in bad[:3]:
        c = data[r["index"]]
        print(f"   wrong: {r['id']} | weak model's answer: {str(r['result'])[:150]!r} | reference: {str(c.get('sol', 'not in the data file'))[:80]}")
    for r in ok[:1]:
        print(f"   right: {r['id']} | weak model's answer: {str(r['result'])[:150]!r}")
