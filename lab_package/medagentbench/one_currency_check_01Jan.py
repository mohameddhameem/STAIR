#!/usr/bin/env python3
# one_currency_check_01Jan.py -- v1.0 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# READ-ONLY. No model is loaded, no GPU is used, nothing is written. TRAIN + VALIDATION instances only (150); the held-out
# test is not touched.
# Purpose (Jonathan, 1 Jan 2027 10:37-10:39: "Since we have token price, we should check failure cost again"; "I think we
# may consider B because we may have different result"; currency: "SGD"): put the three costs of the MedAgentBench reward in
# ONE currency, before any change of the reward.
#   AI cost       the tokens of each route x the Together AI token prices (weak 0.30, strong 1.20 USD per million tokens,
#                 input = output), converted to SGD with the exchange rate of the price file tier_prices_v1.json;
#   doctor cost   SGD per decision, from the computed price file the trainer uses (4 and 6.5 minutes at SGD 70 per hour);
#   failure cost  SGD per failed AI decision on a high-risk instance, the OPERATING setting of the same file.
# For every task type it prints what the weak attempt and the strong model alone cost in SGD, and for every kind of route
# (first lookup | decision | report): how often it is correct (exact match), its AI cost, the doctor's cost, the expected
# failure cost (share of failed instances x failure cost; high-risk routes decided by a model only), their sum, and next to
# it the mean reward today's trainer gives that kind of route.
# How: the rows and the routes are built by the trainer's own functions, as its main() does for the runs of 25-26 Dec
# (AI -> Human -> AI, exact-match scoring, cost by token price): tworouter_method_trainer_v26_DRAFT.py (hash checked).
# Units -> money: one unit = 2 x 3B x 192 tokens of FLOPs (stair_common.cost); after the trainer's price scaling every cost
# is in units of the strong model, so SGD = units x (576 / 72) x strong price per token x exchange rate (checked below).
# USAGE (lab):  PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common python one_currency_check_01Jan.py
import os, sys, json, hashlib, collections

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
WANT = "5b0c9a500297"
got = hashlib.sha256(open(os.path.join(HERE, "tworouter_method_trainer_v26_DRAFT.py"), "rb").read()).hexdigest()[:12]
print(f"trainer tworouter_method_trainer_v26_DRAFT.py sha {got} (registered {WANT})")
if got != WANT: sys.exit("REFUSING: the trainer is not the registered file")
import tworouter_method_trainer_v26_DRAFT as M
from stair_common import cost as C
T = M.T

PW, PS = 0.30, 1.20                                   # Together AI, USD per million tokens: Qwen2.5-7B, Qwen2.5-72B
FX = json.load(open(os.path.join(HERE, "tier_prices_v1.json")))["fx_usd_to_sgd"]
SGD_PER_UNIT = (576.0 / 72.0) * PS / 1e6 * FX          # a cost in strong-model units -> SGD
assert abs(C.units(72.0, 1_000_000, 0) * SGD_PER_UNIT - PS * FX) < 1e-9, "units -> money: one million strong tokens must cost the strong price"
print(f"prices: weak {PW}, strong {PS} USD per million tokens | exchange rate {FX} SGD per USD (price file) | 1,000 strong tokens = SGD {1000 * PS / 1e6 * FX:.5f}, 1,000 weak tokens = SGD {1000 * PW / 1e6 * FX:.5f}")

# ---- the settings of the trainer's main() for the rows AI -> Human -> AI, exact match, cost by token price (runs of 25-26 Dec)
T.RULER = "em"; T.HANDOVER_B = True; T.UNPRICED = False
M.PENALTY_REF = "strong"; M.LOOKUP_OUT = f"{M.RUNS}/lookup_outcomes_v1.json"
rho, C_H, C_F = T.load_prices("operating")
rows = T.build_rows(rho, C_H, C_F, True, router2_only=True, report_stage=True, ruler="em", no_human=False)
M.extend_rows(rows, need_report_after_order=True, fix_router1=False, fix_router2=False, doctor_completes=False)
M.apply_weak_cost_factor(rows, (PW / 7.0) / (PS / 72.0), M.LOOKUP_OUT)
ALL = rows["train"] + rows["val"]
print(f"instances: train {len(rows['train'])} + validation {len(rows['val'])} = {len(ALL)} (expect 90 + 60) | cost weight of the reward {T.LAMBDA} | one hand-over to the doctor = {T.LAMBDA_T} reward unit")
assert len(rows["train"]) == 90 and len(rows["val"]) == 60

WHO = {"W": "weak", "S": "strong", "H": "doctor", None: "-"}
num = lambda t: int(str(t).replace("task", ""))
for task in sorted({r["task"] for r in ALL}, key=num):
    rs = [r for r in ALL if r["task"] == task]; high = rs[0]["high"]; n = len(rs)
    cw = sum(r["cw"] for r in rs) / n * SGD_PER_UNIT; cs = sum(r["cs"] for r in rs) / n * SGD_PER_UNIT
    print(f"\n===== {task} | {n} instances | {'HIGH-RISK' if high else 'low-risk'}")
    print(f"AI cost in SGD per instance, mean: the weak attempt {cw:.5f} | the strong model alone {cs:.5f} | weak then strong {cw + cs:.5f}")
    ch = cf = None
    if high:
        ch, cf = C_H[task], C_F[task]
        print(f"doctor: SGD {ch:.2f} per decision | failed AI decision (operating): SGD {cf:.2f} | ratio failure / doctor {cf / ch:.1f} (the reward's rho: {rs[0]['rho']:.1f})")
        print(f"today's reward counts: the strong model alone as {T.LAMBDA:.2f} unit | one hand-over to the doctor as {T.LAMBDA_T:.2f} unit | one failed AI decision as {rs[0]['rho']:.1f} units (capped at 15 in training)")
        print(f"IN ONE CURRENCY the doctor costs {ch / cs:,.0f} times the strong model alone; today's reward counts the doctor as {T.LAMBDA_T / T.LAMBDA:.0f} times the strong model alone")
    agg = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0, False])      # route kind -> instances, correct, AI cost units, reward, doctor
    for r in rs:
        for _, lf in M.tree(r):
            g = agg[(lf["lookup"], lf["dec"], lf["rep"])]
            g[0] += 1; g[1] += lf["q_em"]; g[2] += lf["cost"]; g[3] += M.R_of(r, lf); g[4] = bool(lf["doctor"])
    print("ROUTE | first lookup | decision | report | instances | correct (exact) % | AI cost SGD | doctor SGD | expected failure SGD | TOTAL SGD | today's mean reward")
    for (lk, dec, rep), (k, q, c, R, doc) in sorted(agg.items(), key=str):
        ai = c / k * SGD_PER_UNIT; d = ch if (doc and high) else 0.0
        fail = (1 - q / k) * cf if (high and not doc) else 0.0
        print(f"ROUTE | {WHO[lk]} | {WHO[dec]} | {WHO[rep]} | {k} | {100 * q / k:.1f} | {ai:.5f} | {d:.2f} | {fail:.2f} | {ai + d + fail:.2f} | {R / k:+.3f}")
print("\ndone: read-only, nothing written")
