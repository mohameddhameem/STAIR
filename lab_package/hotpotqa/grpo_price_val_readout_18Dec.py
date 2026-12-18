#!/usr/bin/env python3
# grpo_price_val_readout_18Dec.py — v1.2 DRAFT 2026-12-18 (for Jonathan's line-by-line validation)
# READ-ONLY readout of finished HotpotQA router trainings on the VALIDATION questions. No model, no GPU, no held-out data.
# For each run folder it reads the two files the trainer saved (ret_val_scores.jsonl, qa_val_scores.jsonl) and the manifest,
# takes the route of every validation question at the usual 0.5 threshold, and prints the share of each route and the mean
# route cost by model size (FLOP) and by price, as % of always strong. The router's own cost is NOT included.
# Check: the mean route cost, in the run's own training currency, must equal the manifest's val_mean_cost.
# USAGE: python3 grpo_price_val_readout_18Dec.py <run folder> [<run folder> ...]
import sys, json, os

COSTS = "/mnt/hdd/jonathan/runs/config_b/token_costs/token_costs.json"
PARAMS_B = {"ret_weak": 7.0, "ret_strong": 72.0, "qa_weak": 3.0, "qa_strong": 70.0}
PRICE = {"ret_weak": 0.20, "ret_strong": 0.90, "qa_weak": 0.10, "qa_strong": 0.90}   # USD per million tokens (Fireworks, by model size)


def route_costs(tc, f):
    """Cost of the four routes; f = factor on each model's stored cost (1 for model size)."""
    rw, rs = tc["COST_RET_W"] * f["ret_weak"], tc["COST_RET_S"] * f["ret_strong"]
    css = rs + tc["COST_QA_S_GIVEN_S"] * f["qa_strong"]
    return {"WW": rw + tc["COST_QA_W_GIVEN_W"] * f["qa_weak"],
            "WS": rw + tc["COST_QA_W_GIVEN_W"] * f["qa_weak"] + tc["COST_QA_S_GIVEN_W"] * f["qa_strong"],
            "SW": rw + rs + tc["COST_QA_W_GIVEN_S"] * f["qa_weak"],
            "SS": css}, css


tc = json.load(open(COSTS))["gate_eval_constants"]
ref = PRICE["ret_strong"] / PARAMS_B["ret_strong"]
SIZE, CSS_SIZE = route_costs(tc, {k: 1.0 for k in PRICE})
PRICED, CSS_PRICE = route_costs(tc, {k: (PRICE[k] / PARAMS_B[k]) / ref for k in PRICE})
print("route cost, % of always strong | by FLOP:", {k: round(100 * v / CSS_SIZE, 2) for k, v in SIZE.items()},
      "| by price:", {k: round(100 * v / CSS_PRICE, 2) for k, v in PRICED.items()})

for d in sys.argv[1:]:
    man = json.load(open(os.path.join(d, "manifest.json"))); fin = man["final_fullval"]
    ret = {}
    for line in open(os.path.join(d, "ret_val_scores.jsonl")):
        r = json.loads(line); ret[r["idx"]] = "W" if r["pW"] > 0.5 else "S"
    qa = {}
    for line in open(os.path.join(d, "qa_val_scores.jsonl")):
        r = json.loads(line); qa[(r["idx"], r["ret_choice"])] = "W" if r["pW"] > 0.5 else "S"
    routes = [ret[i] + qa[(i, ret[i])] for i in ret]; n = len(routes)
    share = {k: routes.count(k) / n for k in ("WW", "WS", "SW", "SS")}
    flop = sum(share[k] * SIZE[k] for k in share); price = sum(share[k] * PRICED[k] for k in share)
    by_price = man.get("cost_by_price") is not None
    own = price if by_price else flop
    # v1.2: in every trainer version the final evaluation ends by putting the routers back in training mode, and the scores
    # are saved after it, so they are written with dropout active (found 12 Nov for v1.5; confirmed in v1.8 on 18 Dec).
    # A few questions near the 0.5 threshold can therefore have a different route in the saved scores than in the final
    # evaluation. One question changing its retrieval choice moves the mean by 814 / 1110 = 0.73 units. The check allows
    # 3.0 units (0.32 % of always strong) and prints the difference; costs from this readout are good to about 0.3 points.
    diff = own - fin["val_mean_cost"]
    assert abs(diff) < 3.0, f"{d}: rebuilt mean cost {own:.2f} != manifest {fin['val_mean_cost']}"
    print(f"CHECK {os.path.basename(d.rstrip('/'))}: rebuilt mean cost {own:.2f}, manifest {fin['val_mean_cost']}, difference {diff:+.2f} units = {100 * diff / (CSS_PRICE if by_price else CSS_SIZE):+.2f} % of always strong")
    print(f"RUN {os.path.basename(d.rstrip('/'))} | trained with the cost by {'price' if by_price else 'FLOP'} | validation questions {n}"
          f" | lenient accuracy {100 * fin['val_lenient_acc']:.2f} %"
          f" | routes %: " + ", ".join(f"{k} {100 * share[k]:.1f}" for k in share)
          + f" | retrieval escalated {100 * (share['SW'] + share['SS']):.1f} %"
          f" | cost without router: FLOP {100 * flop / CSS_SIZE:.1f} % / price {100 * price / CSS_PRICE:.1f} % of always strong")
