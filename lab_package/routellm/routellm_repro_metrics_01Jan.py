#!/usr/bin/env python3
# routellm_repro_metrics_01Jan.py -- v1.0 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# Reproduction of RouteLLM on THEIR data, level A (their released routers on their benchmarks): the measures.
# READ-ONLY on their package: it imports their benchmark classes unchanged (clone commit 0b64fda), reads the router
# scores their own evaluation stored (cache.npy inside their package folder), and computes the measures with THEIR
# formulas, copied from routellm/evals/evaluate.py (functions auc_metric, apgr_metric, pct_call_metric).
# Why this file exists: by reading, the last step of their evaluate.py at this commit passes the strong model's NAME
# where the model PAIR is expected, so it stops with an error before it prints APGR. Nothing of theirs is changed.
# No model is run, no GPU, no OpenAI call (it refuses if a router's scores are not stored). It writes ONE small file:
# <output folder>/<benchmark>_metrics.json (refuses to overwrite).
# Measures (paper, page 4): PGR = (router - weak) / (strong - weak); APGR = average PGR over the cost levels
# (area under the curve, ten thresholds); CPT(x %) = share of calls to the strong model needed for a PGR of x %.
# The paper's APGR values (Tables 1-3, training data augmented with the GPT-4 judge) are printed next to ours.
# A difference above 0.02 is FLAGGED for Jonathan; nothing is tuned (decision 1 Jan 20:45).
# USAGE (routellm-env python):  routellm_repro_metrics_01Jan.py mt-bench|mmlu|gsm8k <output folder>
#        routellm_repro_metrics_01Jan.py --selftest      (invented data, no package needed)
import os, sys, json
import numpy as np

PAPER_APGR = {"mt-bench": {"mf": 0.802, "sw_ranking": 0.759}, "mmlu": {"mf": 0.597, "sw_ranking": 0.603}, "gsm8k": {"mf": 0.565, "sw_ranking": 0.568}}
NAME = {"mf": "matrix factorization", "sw_ranking": "SW ranking"}
STRONG, WEAK = "gpt-4-1106-preview", "mistralai/Mixtral-8x7B-Instruct-v0.1"
MARGIN = 0.02
trapz = getattr(np, "trapz", None) or np.trapezoid


def measures(points, weak_acc, strong_acc):
    """points: list of (share of strong calls in %, accuracy). Their formulas, in their order of operations."""
    pts = sorted(points, key=lambda p: p[0])
    x = np.array([p[0] for p in pts], dtype=float); y = np.array([p[1] for p in pts], dtype=float)
    auc = trapz(y, x / 100)
    weak_auc = trapz(np.full(len(x), weak_acc, dtype=float), x / 100)
    strong_auc = trapz(np.full(len(x), strong_acc, dtype=float), x / 100)
    apgr = (auc - weak_auc) / (strong_auc - weak_auc)
    cpt = {p: float(np.interp(p * (strong_acc - weak_acc) + weak_acc, y, x)) for p in (0.2, 0.5, 0.8)}
    return {"AUC": float(auc), "APGR": float(apgr), "CPT20": cpt[0.2], "CPT50": cpt[0.5], "CPT80": cpt[0.8]}


if len(sys.argv) > 1 and sys.argv[1] == "--selftest":
    m = measures([(p, 50 + 0.3 * p) for p in range(0, 101, 10)], 50.0, 80.0)          # random routing: the straight line
    assert abs(m["APGR"] - 0.5) < 1e-9 and abs(m["CPT50"] - 50) < 1e-9 and abs(m["CPT80"] - 80) < 1e-9, m
    m = measures([(0, 50.0), (50, 80.0), (100, 80.0)], 50.0, 80.0)                    # reaches strong accuracy at half the calls
    assert abs(m["APGR"] - 0.75) < 1e-9 and abs(m["CPT50"] - 25) < 1e-9, m
    print("SELFTEST ok: the straight line gives APGR 0.5, CPT(50%) 50, CPT(80%) 80; the second curve gives APGR 0.75, CPT(50%) 25"); sys.exit(0)

assert len(sys.argv) == 3 and sys.argv[1] in PAPER_APGR, "say mt-bench, mmlu or gsm8k, then the output folder"
BENCH, OUT = sys.argv[1], sys.argv[2]
dst = os.path.join(OUT, BENCH.replace("-", "_") + "_metrics.json")
if os.path.exists(dst): sys.exit(f"REFUSING: {dst} exists already")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from routellm.controller import ModelPair
from routellm.evals.benchmarks import GSM8K, MMLU, MTBench
from routellm.evals.mmlu.domains import ALL_MMLU_DOMAINS

pair = ModelPair(strong=STRONG, weak=WEAK)
bench = MMLU(ALL_MMLU_DOMAINS, pair, []) if BENCH == "mmlu" else MTBench(pair, []) if BENCH == "mt-bench" else GSM8K(pair, [])
weak_acc, strong_acc = float(bench.get_model_accuracy(WEAK)), float(bench.get_model_accuracy(STRONG))
print(f"\n===== {BENCH}: their released routers on their benchmark (their stored answers of GPT-4 and Mixtral)")
print(f"MODELS | weak (Mixtral) {weak_acc:.3f} | strong (GPT-4) {strong_acc:.3f}")
res = {"benchmark": BENCH, "weak": weak_acc, "strong": strong_acc, "routers": {}}
for r in ("mf", "sw_ranking"):
    if r not in bench.cache:
        print(f"ROUTER | {NAME[r]} | no stored scores -- their evaluation has not run for it"); continue
    n = len(bench.cache[r])
    pts = []
    for thr, acc, counts, total in bench.evaluate(None, r, 10, False):               # controller None: only the stored scores are used
        pts.append((counts[STRONG] / total * 100, float(acc)))
        print(f"   {NAME[r]} | threshold {float(thr):.5f} | strong calls {pts[-1][0]:6.2f} % | score {pts[-1][1]:.3f}")
    m = measures(pts, weak_acc, strong_acc); paper = PAPER_APGR[BENCH][r]; d = m["APGR"] - paper
    verdict = "within the margin" if abs(d) <= MARGIN else "FLAG: outside the margin of 0.02"
    print(f"ROUTER | {NAME[r]} | {n} prompts scored | APGR {m['APGR']:.3f} (paper {paper:.3f}, difference {d:+.3f}: {verdict}) | CPT(50%) {m['CPT50']:.2f} % | CPT(80%) {m['CPT80']:.2f} %")
    res["routers"][r] = {"prompts": n, "points": pts, **m, "paper_APGR": paper, "difference": d}
json.dump(res, open(dst, "w"), indent=1)
print(f"written: {dst}")
