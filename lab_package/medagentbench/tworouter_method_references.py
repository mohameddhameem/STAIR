#!/usr/bin/env python3
# tworouter_method_references.py (11 Dec 2026) — READ-ONLY reference rows for the summary table UNDER STAGE-LEVEL ROUTING
# (Jonathan, 22:03: "for oracle, we select weak or strong per stage"). No router, no model on the GPU, writes nothing.
# On the held-out test (150 instances), from the path tree of tworouter_method_trainer_v21_DRAFT.py (the routing method:
# weak model first at every stage, at most two executions per stage):
#   always weak            the weak model's result is kept at every stage
#   always strong step     every stage that offers the strong model is escalated to it
#   best choice per stage  for each instance the route with a correct answer at the lowest AI cost (if no route is
#                          correct: the cheapest route) — the oracle of stage-level routing
# AI cost is given in units and as % of always-escalate at task level (weak attempt + strong attempt), the denominator
# used on the slides.
# USAGE: <slr-env python> tworouter_method_references.py            all AI (exact match)
#        <slr-env python> tworouter_method_references.py --human    with the doctor at high-risk decision stages (AI -> Human -> AI)
import os, sys, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_method_trainer_v21_DRAFT as D
T = D.T
ap = argparse.ArgumentParser(); ap.add_argument("--human", action="store_true"); a = ap.parse_args()
T.RULER = "lenient" if a.human else "em"; T.HANDOVER_B = True; T.UNPRICED = False
rho, C_H, C_F = T.load_prices("operating")
rows = T.build_rows(rho, C_H, C_F, True, splits=("test",), router2_only=True, report_stage=True, ruler=T.RULER, no_human=not a.human)
D.extend_rows(rows, need_report_after_order=True)
test = rows["test"]; assert len(test) == 150
esc = sum(r["cw"] + r["cs"] for r in test) / 150
def line(name, leaves):
    n = sum(lf["q_em"] for lf in leaves); c = sum(lf["cost"] for lf in leaves) / 150
    doc = [(r, lf) for r, lf in zip(test, leaves) if lf["doctor"]]
    failed = sum(1 for r, lf in zip(test, leaves) if r["high"] and not lf["doctor"] and not lf["q_len"])
    extra = (f" | doctor on {len(doc)} of {sum(r['high'] for r in test)}, doctor SGD {sum(r['C_H'] for r, _ in doc):.2f}, failed high-risk AI decisions {failed}" if a.human else "")
    print(f"{name}: exact {100 * n / 150:.2f} % ({n:g} of 150) | AI cost {c:.1f} units = {100 * c / esc:.1f} % of always-escalate{extra}")
print(f"HELD-OUT REFERENCES UNDER STAGE-LEVEL ROUTING ({'with the doctor' if a.human else 'all AI'}); always-escalate at task level = {esc:.1f} units")
line("always weak", [D.fixed_policy_leaf(r, "W", "W", "W", "W") for r in test])
line("always strong step", [D.fixed_policy_leaf(r, "S", "S", "S", "S") for r in test])
best = [min(D.tree(r), key=lambda pl: (-pl[1]["q_em"], pl[1]["cost"]))[1] for r in test]
line("best choice per stage (oracle)", best)
by = collections.defaultdict(lambda: [0, 0.0])
for r, lf in zip(test, best): by[r["task"]][0] += lf["q_em"]; by[r["task"]][1] += lf["cost"] / 15
print("best choice per stage, by task (correct of 15; mean cost): " + " | ".join(f"{t}: {v[0]:g} ({v[1]:.0f})" for t, v in sorted(by.items(), key=lambda kv: int(str(kv[0]).replace('task', '')))))
