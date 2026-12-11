#!/usr/bin/env python3
# tworouter_strong_steps_inventory.py (11 Dec 2026) — READ-ONLY. No model, writes nothing, no correctness is read.
# Jonathan, 15:37: weak model first at every stage, then the router keeps it or escalates; at most TWO executions per
# stage (weak + strong, or weak + human at a high-risk decision stage). To build the paths of that method from stored
# runs, this script lists the ORDER OF STEPS in the strong model's own stored attempts and in the weak model's stored
# attempts, by task type: G = lookup (GET), P = order (POST), F = final answer (FINISH), x = anything else.
# Example "G>P>F": one lookup, then an order, then the final answer.
# USAGE: python3 tworouter_strong_steps_inventory.py
import json, collections
MAB = "/mnt/hdd/jonathan/medagentbench"
PATHS = {"strong model": f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json",
         "weak model": f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json"}
def kind(a):
    a = a.strip()
    return "F" if a.startswith("FINISH") else "P" if a.startswith("POST") else "G" if a.startswith("GET") else "x"
for name, p in PATHS.items():
    try: recs = json.load(open(p))["custom"]["raw_results"]
    except FileNotFoundError: print(f"{name}: file not found at {p}"); continue
    by = collections.defaultdict(collections.Counter)
    for r in recs:
        seq = [kind(m["content"]) for m in r["history"] if m["role"] == "agent"]
        s = ">".join(seq) if len(seq) <= 4 else ">".join(seq[:3]) + f">...({len(seq)} steps, last {seq[-1]})"
        by[r["index"] // 30 + 1][s] += 1
    print(f"===== {name}: order of steps in its own stored attempts ({len(recs)} instances) =====")
    for t in sorted(by):
        print(f"task {t}: " + " | ".join(f"{s}: {n}" for s, n in by[t].most_common()))
