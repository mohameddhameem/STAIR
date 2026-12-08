#!/usr/bin/env python3
# lookup_stage_census.py v1.0 (8 Dec 2026) - READ-ONLY. No model calls, no FHIR, no router read, writes nothing.
# Sizing for the both-routers training (lookup router + decision-stage router, per-stage rule: the strong model
# does ONE lookup, its result is the input to the next stage, the weak model goes first again).
# From the weak model's stored attempts (the same file the trainer replays) it prints, per split:
#   instances; lookup stages (total, per instance min / median / max); lookups that repeat an earlier identical
#   request in the same attempt; the first words of the record system's replies to lookups (to see failed lookups);
#   the number of lookup-router choice combinations per instance (2 to the power of its lookup stages).
# USAGE: python3 lab_package/medagentbench/lookup_stage_census.py
import json, collections, statistics, sys
MAB = "/mnt/hdd/jonathan/medagentbench"; R = "/mnt/hdd/jonathan/runs/mab"
WEAK = f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json"
TABLE = f"{R}/training1_table.json"
def main(weak=WEAK, table=TABLE):
    recs = {r["index"]: r for r in json.load(open(weak))["custom"]["raw_results"]}
    split = {t["idx"]: t["split"] for t in json.load(open(table))}
    per = collections.defaultdict(list); rep = collections.Counter(); heads = collections.defaultdict(collections.Counter)
    tier = collections.defaultdict(list)
    for i in sorted(recs):
        h = recs[i]["history"]; seen = set(); n = 0
        for j, m in enumerate(h):
            a = str(m.get("content", "")).strip()
            if m.get("role") != "agent" or not a.startswith("GET"): continue
            n += 1; sp = split.get(i, "?")
            if a in seen: rep[sp] += 1
            seen.add(a)
            reply = str(h[j + 1].get("content", "")) if j + 1 < len(h) and h[j + 1].get("role") == "user" else "(no reply)"
            heads[sp][" ".join(reply.split()[:6])[:60]] += 1
        per[split.get(i, "?")].append(n)
        if 120 <= i < 150 or 240 <= i < 270: tier[split.get(i, "?")].append(n)
    print("lookup_stage_census v1.0 | weak attempts:", len(recs))
    for sp in sorted(per):
        v = per[sp]; t = tier[sp]
        print(f"\n=== split {sp}: {len(v)} instances ===")
        print(f"lookup stages: total {sum(v)} | per instance min {min(v)} / median {statistics.median(v)} / max {max(v)}")
        print("instances by number of lookup stages:", dict(sorted(collections.Counter(v).items())))
        print(f"lookups repeating an earlier identical request: {rep[sp]} of {sum(v)}")
        print(f"lookup-router choice combinations (sum over instances of 2^lookups): {sum(2 ** n for n in v)}")
        if t: print(f"high-risk instances (tasks 5, 9): {len(t)} | lookup stages {sum(t)} | combinations {sum(2 ** n for n in t)}")
        print("record system's replies to lookups, first words (top 8):")
        for k, c in heads[sp].most_common(8): print(f"   {c:5d}  {k}")
if __name__ == "__main__":
    main(*sys.argv[1:3])
