#!/usr/bin/env python3
# tworouter_design_by_task.py (11 Dec 2026) — read-only. By-task table of an experiment 3 held-out read, from the
# files the read already wrote (test_scores.jsonl, test_read_manifest.json) and the run's manifest (validation).
# No model, no new read, writes nothing.   USAGE: python3 tworouter_design_by_task.py <run folder>
import json, sys, collections
rd = sys.argv[1]
rows = [json.loads(l) for l in open(f"{rd}/test_scores.jsonl")]
res = json.load(open(f"{rd}/test_read_manifest.json"))["results"]; man = json.load(open(f"{rd}/manifest.json"))
v = man["final_fullval"]
print("VALIDATION (60): reward", v["val_meanR_delivered"], "| exact", v["val_acc_em"], "| lenient", v["val_acc_lenient"], "| AI cost %", v["val_cost_pct_always_escalate"],
      "| first lookup", v["first_lookup"], "| low", v["decision_low"], "| high", v["decision_high"], "| high tier", v["high_tier"])
print("HELD-OUT (150):", {k: res[k] for k in ("acc_pct_em", "acc_pct_lenient", "cost_pct_always_escalate", "mean_ai_cost", "meanR")}, "| high tier", res["high_tier"],
      "| best fixed policy on held-out", res["best_fixed_policy_on_held_out"])
c = collections.defaultdict(collections.Counter)
for r in rows:
    t = r["task"]; c[t]["n"] += 1; c[t]["em"] += r["q_em"]; c[t]["len"] += r["q_len"]; c[t]["cost"] += r["ai_cost"]
    c[t]["lk_" + str(r["first_lookup"])] += 1; c[t]["dec_" + r["decision"]] += 1; c[t]["rep_" + str(r["report"])] += 1
print("\ntask | n | first lookup W/S/none | decision W/S/doctor | report W/S/none | correct exact | lenient | mean AI cost")
for t in sorted(c, key=lambda x: int(str(x).replace("task", ""))):
    k = c[t]
    print(f"{t} | {k['n']} | {k['lk_W']}/{k['lk_S']}/{k['lk_None']} | {k['dec_W']}/{k['dec_S']}/{k['dec_H']} | {k['rep_W']}/{k['rep_S']}/{k['rep_None']} | {k['em']} | {k['len']} | {k['cost'] / k['n']:.0f}")
print("\nhigh-risk instances decided by an AI model and wrong under the training ruler:")
for r in rows:
    if r["high"] and not r["doctor"] and not r["q_len"]:
        print("  ", r["tid"], "| first lookup", r["first_lookup"], "| decision", r["decision"], "| probabilities", r["probs"])
