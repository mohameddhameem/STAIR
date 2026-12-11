#!/usr/bin/env python3
# tworouter_decision_handover_inventory.py (11 Dec 2026) — READ-ONLY. No model, writes nothing, no outcome is read.
# Jonathan, 15:30: "We should use our routing method for router 2 training" — at the decision stage an escalation must
# hand the upstream result (the lookups and the record system's replies so far) to the strong model, which takes the
# decision from there; until now the strong model's own attempt from the start was used.
# This script only counts, from the stored weak attempts (all 300 instances), what such a hand-over would contain:
#   - at which round the weak model's first decision (an order or a final answer) comes,
#   - how many lookups come before it, and how many of them the record system answered or rejected,
#   - how many of the benchmark's 8 rounds are left at that point.
# USAGE: <slr-env python> tworouter_decision_handover_inventory.py
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_lookup_branches_DRAFT as LB
from tworouter_doctor_stage import walk, decision_kind

W = LB.load_eps(LB.WEAK); data = json.load(open(LB.DATA))
by = collections.defaultdict(collections.Counter)
for i in sorted(W):
    task = data[i]["id"].split("_")[0]; c = by[task]; c["n"] += 1
    steps = walk(W[i]); first = next((k for k, a, _ in steps if decision_kind(a)), None)
    if first is None: c["no decision in 8 rounds"] += 1; continue
    before = [(a, r) for k, a, r in steps if k < first]
    ans = sum(1 for a, r in before if r and r.startswith("Here is the response")); rej = len(before) - ans
    c["decision round sum"] += first; c["with decision"] += 1; c["rounds left sum"] += LB.ROUND_CAP - first + 1
    c["lookups answered sum"] += ans; c["lookups rejected sum"] += rej
    c["no lookup before the decision"] += len(before) == 0
    c["at least one answered lookup before the decision"] += ans > 0
    c["only rejected lookups before the decision"] += (len(before) > 0 and ans == 0)
    c["decision at round 7 or 8"] += first >= 7
print("task | n | first decision reached | mean round of it | mean rounds left (of 8) | no lookup before | >=1 answered lookup before | only rejected lookups before | decision at round 7-8 | no decision in 8 rounds")
T = collections.Counter()
for task in sorted(by, key=lambda x: int(x[4:])):
    c = by[task]; d = max(c["with decision"], 1)
    print(f"{task} | {c['n']} | {c['with decision']} | {c['decision round sum']/d:.1f} | {c['rounds left sum']/d:.1f} | {c['no lookup before the decision']} | "
          f"{c['at least one answered lookup before the decision']} | {c['only rejected lookups before the decision']} | {c['decision at round 7 or 8']} | {c['no decision in 8 rounds']}")
    T.update(c)
print(f"all | {T['n']} | {T['with decision']} | - | - | {T['no lookup before the decision']} | {T['at least one answered lookup before the decision']} | "
      f"{T['only rejected lookups before the decision']} | {T['decision at round 7 or 8']} | {T['no decision in 8 rounds']}")
