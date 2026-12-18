#!/usr/bin/env python3
# fixed_routes_heldout_18Dec.py — v1.1 2026-12-19 (v1.0 + Featherless Llama-3.1-70B price 0.72, the most recent page copy, 3 Dec; was 2.88) (for Jonathan's line-by-line validation)
# READ-ONLY. Accuracy and cost of the four FIXED routes on the HotpotQA HELD-OUT TEST (1,481 questions), for the baseline
# table Prof. Pan asked for on 18 Dec (always weak, always strong, and the two mixed fixed routes).
# It reads ONE file: the stored outcomes of the four routes (router_data_standard.jsonl). No model, no GPU, no router.
# Scoring: lenient match (field em_standard), as in every HotpotQA readout.
# Cost of a fixed route = ONLY the two models it runs (a fixed route has no weak attempt before a strong one and no router),
#   as % of always strong alone:
#   FLOP        stored cost of one execution (AgentTTS Table 5): retrieval weak 77, strong 814; answering weak 3, strong 115
#   Fireworks   the same stored costs, each weighted by (price / parameters) relative to the strong retrieval model
#   Featherless tokens per call (AgentTTS Table 4: retrieval 2,048 in + 128 out; answering 256 in + 64 out) x its input / output prices
# USAGE: python3 fixed_routes_heldout_18Dec.py   (optional argument: path of router_data_standard.jsonl)
import sys, json

GRID = sys.argv[1] if len(sys.argv) > 1 else "/mnt/hdd/jonathan/runs/config_b/router_data_standard.jsonl"
UNITS = {"rw": 77, "rs": 814, "qw": 3, "qs": 115}
PARAMS_B = {"rw": 7.0, "rs": 72.0, "qw": 3.0, "qs": 70.0}
FIREWORKS = {"rw": 0.20, "rs": 0.90, "qw": 0.10, "qs": 0.90}                      # USD per million tokens, input = output
FEATHERLESS = {"rw": (0.17, 0.20), "rs": (0.37, 0.40), "qw": (0.0509, 0.335), "qs": (0.72, 0.72)}   # USD per million, input / output
TOKENS = {"r": (2048, 128), "q": (256, 64)}                                       # input, output tokens of one call
ref = FIREWORKS["rs"] / PARAMS_B["rs"]
flop = dict(UNITS)
fw = {k: UNITS[k] * (FIREWORKS[k] / PARAMS_B[k]) / ref for k in UNITS}
fl = {k: TOKENS[k[0]][0] * FEATHERLESS[k][0] + TOKENS[k[0]][1] * FEATHERLESS[k][1] for k in UNITS}
# route index in em_standard: 0 weak retrieval + weak answer, 1 weak + strong, 2 strong + weak, 3 strong + strong
ROUTES = [("Always weak (weak retrieval, weak answer)", "rw", "qw"), ("Weak retrieval, strong answer", "rw", "qs"),
          ("Strong retrieval, weak answer", "rs", "qw"), ("Always strong (strong retrieval, strong answer)", "rs", "qs")]

test = [g for g in map(json.loads, open(GRID)) if g["split"] == "test"]
assert len(test) == 1481, len(test)
acc = [100 * sum(g["em_standard"][k] for g in test) / len(test) for k in range(4)]
assert abs(acc[3] - 76.77) < 0.01, f"always strong {acc[3]:.2f} is not the registered 76.77"
print(f"held-out test n={len(test)} | lenient match | cost of a fixed route = its two models only, % of always strong, no router")
print("TABLE | fixed route | accuracy @ FLOP cost / Fireworks price / Featherless price")
for k, (name, r, q) in enumerate(ROUTES):
    pct = [100 * (t[r] + t[q]) / (t["rs"] + t["qs"]) for t in (flop, fw, fl)]
    print(f"TABLE | {name} | {acc[k]:.2f} @ {pct[0]:.1f} / {pct[1]:.1f} / {pct[2]:.1f}")
best = sum(max(g["em_standard"]) for g in test) / len(test) * 100
print(f"for reference: questions that at least one of the four routes answers correctly: {best:.2f} %")
