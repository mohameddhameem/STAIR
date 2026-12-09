#!/usr/bin/env python3
# by_task_stage_table.py v1.0 (9 Dec 2026) - READ-ONLY. Per-task, per-STAGE view of a held-out read that has already
# been taken (<run>/test_read_scores.jsonl). No model calls, no router read, writes nothing.
# For each task type it prints: instances; stages per instance (lookup stages + decision stage + report stage);
# the router's decision at the lookup stages, at the decision stage and at the report stage; correct (exact); and
# the strong model alone on the same instances.
# USAGE: python3 lab_package/medagentbench/by_task_stage_table.py [run folder]     (default aida_hoB_cf50_s17)
import json, os, sys, collections
R = os.environ.get("LB_RUNS", "/mnt/hdd/jonathan/runs/mab"); n = sys.argv[1] if len(sys.argv) > 1 else "aida_hoB_cf50_s17"
rows = [json.loads(l) for l in open(f"{R}/{n}/test_read_scores.jsonl")]
def rng(v): return f"{min(v)}" if min(v) == max(v) else f"{min(v)}-{max(v)} (mean {sum(v)/len(v):.1f})"
print(f"{n}: held-out {len(rows)} instances | correct exact {sum(r['q_em'] for r in rows)}")
print("task | n | lookup stages | decision stages | report stages | lookup-stage decisions | decision-stage decision | report-stage decision | correct | strong alone")
for task in sorted({r["task"] for r in rows}, key=lambda s: int(s[4:])):
    v = [r for r in rows if r["task"] == task]
    look = [r["stop_stage"] - (1 if r["stop_router"] == 2 else 0) for r in v]         # lookup stages passed before the stop
    lookup_choice = collections.Counter()
    for r in v:
        p = r["path"]; k = r["stop_stage"] - (1 if r["stop_router"] == 2 else 0)
        for c in p[:k]: lookup_choice[c] += 1
    dec = collections.Counter("H" if r["terminal"] in ("HW", "HS", "H") else r["terminal"] for r in v if r["stop_router"] == 2)
    nodec = sum(1 for r in v if r["stop_router"] != 2)
    rep = collections.Counter(r["terminal"][1] for r in v if r["terminal"] in ("HW", "HS"))
    kinds = collections.Counter(r["stop_stype"] for r in v)
    print(f"{task} | {len(v)} | {rng(look)} | {len(v) - nodec} of {len(v)} ({dict(kinds)}) | {sum(rep.values())} | {dict(lookup_choice)} | {dict(dec)}"
          f"{' ; ended at a lookup: ' + str(nodec) if nodec else ''} | {dict(rep) if rep else '-'} | {sum(r['q_em'] for r in v)} | {sum(r['qs'] for r in v)}{' (lenient)' if v[0]['high'] else ''}")
print("\nlookup-stage decisions: W = the weak model's lookup is kept (the lookup router is held at the weak model in this run).")
print("decision stage: W = weak model's answer goes through, S = strong model, H = doctor. report stage: W / S = model that writes the report.")
