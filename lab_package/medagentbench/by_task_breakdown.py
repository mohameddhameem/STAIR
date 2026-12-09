#!/usr/bin/env python3
# by_task_breakdown.py v1.0 (9 Dec 2026) - READ-ONLY. Per-task view of a held-out read that has ALREADY been taken
# (<run>/test_read_scores.jsonl written by the test read). No model calls, no router read, writes nothing.
# For each run and task type: instances, where the router ended (W = weak model's answer, S = strong model,
# HW / HS = doctor then weak / strong report, H = doctor completes), correct (exact), the weak and strong model
# alone on the same instances, and the instances the routing lost: router kept W although only the strong model
# was right, or escalated to S although only the weak model was right.
# USAGE: python3 lab_package/medagentbench/by_task_breakdown.py [run folder names ...]
import json, os, sys, collections
R = os.environ.get("LB_RUNS", "/mnt/hdd/jonathan/runs/mab")
runs = sys.argv[1:] or ["aida_hoB_cf50_s17", "aida_cf50"]
for n in runs:
    p = f"{R}/{n}/test_read_scores.jsonl"
    if not os.path.exists(p): print(f"\n##### {n}: no held-out read"); continue
    rows = [json.loads(l) for l in open(p)]
    print(f"\n##### {n}: held-out {len(rows)} instances | correct exact {sum(r['q_em'] for r in rows)} | lenient {sum(r['q_lenient'] for r in rows)}")
    print("task   | n  | ended at                         | correct | weak alone | strong alone | kept W, only strong right | sent to S, only weak right")
    tot = collections.Counter()
    for task in sorted({r["task"] for r in rows}, key=lambda s: int(s[4:])):
        v = [r for r in rows if r["task"] == task]
        ends = dict(sorted(collections.Counter(r["terminal"] for r in v).items()))
        ok = sum(r["q_em"] for r in v); qw = sum(r["qw"] for r in v); qs = sum(r["qs"] for r in v)
        lw = sum(1 for r in v if r["terminal"] == "W" and r["qw"] == 0 and r["qs"] == 1)
        ls = sum(1 for r in v if r["terminal"] == "S" and r["qs"] == 0 and r["qw"] == 1)
        tot.update(ok=ok, qw=qw, qs=qs, lw=lw, ls=ls)
        print(f"{task:6s} | {len(v):2d} | {str(ends):32s} | {ok:7d} | {qw:10d} | {qs:12d} | {lw:25d} | {ls}{'   (high-risk)' if v[0]['high'] else ''}")
    print(f"total  | {len(rows)} | {'':32s} | {tot['ok']:7d} | {tot['qw']:10d} | {tot['qs']:12d} | {tot['lw']:25d} | {tot['ls']}")
print("\nNote: on the high-risk tasks 'weak alone' / 'strong alone' use the run's training ruler (lenient), 'correct' is exact.")
