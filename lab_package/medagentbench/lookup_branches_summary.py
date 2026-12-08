#!/usr/bin/env python3
# lookup_branches_summary.py v1.0 (8 Dec 2026) - READ-ONLY summary of the strong-lookup branches
# (tworouter_lookup_branches_DRAFT.py). Train and validation only, unless --test is given.
# Prints, per split: what the strong model's one turn was (all lookup rounds, and round 1 only), and for the fixed
# policy "strong model does the FIRST lookup, weak model continues": how the attempts end and how many are scored
# correct, next to the always-weak and always-strong results on the same instances (training1_table.json).
# USAGE: python3 lab_package/medagentbench/lookup_branches_summary.py [--test]
import json, sys, os, collections
R = os.environ.get("LB_RUNS", "/mnt/hdd/jonathan/runs/mab"); O = f"{R}/lookup_branches_v01"
T = {t["idx"]: t for t in json.load(open(os.environ.get("LB_TABLE", f"{R}/training1_table.json")))}
rd = lambda p: [json.loads(l) for l in open(p)] if os.path.exists(p) else []
for VAR, O in (("strong model does NOT receive the weak attempt at the escalated lookup", O), ("strong model DOES receive the weak attempt and the record system's reply", O + "_withweak")):
  S = rd(f"{O}/strong.jsonl"); Wk = rd(f"{O}/weak.jsonl")
  print(f"\n########## {VAR} ##########\nlookup_branches_summary v1.1 | strong turns {len(S)} | weak continuations {len(Wk)}")
  for sp in ["train", "val"] + (["test"] if "--test" in sys.argv else []):
      s = [r for r in S if T[r["index"]]["split"] == sp]; w = [r for r in Wk if T[r["index"]]["split"] == sp]
      if not s: print(f"\n=== {sp}: no branches yet ==="); continue
      high = lambda i: 120 <= i < 150 or 240 <= i < 270
      print(f"\n=== split {sp}: {len({r['index'] for r in s})} instances with a lookup, {len(s)} lookup rounds ===")
      print("strong model's one turn, all lookup rounds:", dict(collections.Counter(r["kind"] for r in s)))
      print("strong model's one turn, round 1 only     :", dict(collections.Counter(r["kind"] for r in s if r["round"] == 1)))
      w1 = [r for r in w if r["round"] == 1]
      for name, sel in (("all tasks", w1), ("high-risk tasks 5 and 9", [r for r in w1 if high(r["index"])]), ("other tasks", [r for r in w1 if not high(r["index"])])):
          if not sel: continue
          n = len(sel); ok = sum(r["status"] == "completedCorrect" for r in sel)
          qw = sum(T[r["index"]]["qw"] for r in sel); qs = sum(T[r["index"]]["qs"] for r in sel)
          print(f"strong first lookup, then weak model - {name}: correct {ok} of {n} | always-weak {qw} of {n} | always-strong {qs} of {n} (exact scoring)")
          print("   how the attempts end:", dict(collections.Counter(r["status"] for r in sel)), "| mean rounds after the lookup %.1f" % (sum(r["continuation_rounds"] for r in sel) / n))
      later = [r for r in w if r["round"] > 1]
      if later: print(f"escalating a LATER lookup (rounds 2-8): correct {sum(r['status']=='completedCorrect' for r in later)} of {len(later)} branches")
