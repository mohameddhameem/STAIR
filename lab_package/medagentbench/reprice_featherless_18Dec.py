#!/usr/bin/env python3
# reprice_featherless_18Dec.py — v1.0 DRAFT 2026-12-18 (for Jonathan's line-by-line validation)
# READ-ONLY. Re-prices the MedAgentBench results that are already in a cost table file (cost_tables.json written by
# cost_tables_price_v2_DRAFT.py) with the FEATHERLESS prices, as Prof. Pan asked on 18 Dec ("Recalculate the inference costs
# using the Featherless prices based on the existing experimental results ... including the router cost. There is no need to
# retrain"). No model, no GPU, no run folder is read: only the token totals stored in the cost table.
# Prices, USD per million tokens, input / output (featherless.ai model pages, read 18 Dec 2026):
#   Qwen2.5-7B (weak) 0.17 / 0.20 | Qwen2.5-72B (strong) 0.37 / 0.40 | Qwen2.5-1.5B (router) 0.04 / 0.08
# LIMIT: the cost table stores the tokens of the weak and of the strong model as ONE total (input + output together), so the
#   input / output split of those two models is not available here. The cost is therefore given as a RANGE:
#   low  = every weak and strong token at the INPUT price, high = every token at the OUTPUT price (same rule above and below
#   the line, i.e. for the run and for always strong). The router is exact: its output is one token per call.
# Cost = % of always strong alone, WITH router, router charged at the stages where it has a choice.
# USAGE: python3 reprice_featherless_18Dec.py <cost_tables.json> [<cost_tables.json> ...]
import sys, json, re

P_IN = {"weak": 0.17, "strong": 0.37, "router": 0.04}
P_OUT = {"weak": 0.20, "strong": 0.40, "router": 0.08}
KNOWN_ACC = {"always weak": 12.00, "always strong": 54.00}        # held-out test (150), exact match, measured earlier


def cost(x, price_ws):
    """USD x 1e6 of one result line: weak and strong tokens at the given prices, router exact (input and output)."""
    r_out = x["router_calls"]; r_in = x["router_tokens"] - r_out
    return x["tokens_weak"] * price_ws["weak"] + x["tokens_strong"] * price_ws["strong"] + r_in * P_IN["router"] + r_out * P_OUT["router"]


for path in sys.argv[1:]:
    d = json.load(open(path)); res = d["results"]
    print(f"FILE {path} | written with prices {d['prices_usd_per_million']} | {len(res)} result lines")
    strong = [x for x in res if x["policy"] == "always strong"]; assert len(strong) == 1, "no single 'always strong' line in the file"
    lo_ref, hi_ref = cost(strong[0], P_IN), cost(strong[0], P_OUT)
    print(f"always strong: {strong[0]['tokens_strong']} tokens on the strong model over 150 instances = 100 % (reference)")
    print("TABLE | accuracy @ FLOP cost / Featherless price low to high, all with router, % of always strong | (Fireworks price for comparison)")
    groups = {}
    for x in res:
        fixed = "run" not in x
        if not fixed and x.get("router_charged") != "router at stages with a choice": continue
        lo, hi = 100 * cost(x, P_IN) / lo_ref, 100 * cost(x, P_OUT) / hi_ref
        name = x["policy"] if fixed else x["run"]
        acc = KNOWN_ACC.get(x["policy"].split(" (")[0]) if fixed else x["exact_pct"]
        print(f"TABLE | {name} | {'' if acc is None else '%.2f' % acc} @ {x['size_pct_always_strong_with_router']:.1f} / {lo:.1f} to {hi:.1f} | Fireworks {x['price_pct_always_strong_with_router']:.1f}"
              f" | tokens weak {x['tokens_weak']}, strong {x['tokens_strong']}, router {x['router_tokens']}")
        if not fixed:
            groups.setdefault(re.sub(r"_s\d+$", "", name), []).append((x["exact_pct"], x["size_pct_always_strong_with_router"], lo, hi, x["price_pct_always_strong_with_router"]))
    for g, v in groups.items():
        m = [sum(t[i] for t in v) / len(v) for i in range(5)]
        print(f"TABLE MEAN of {len(v)} | {g} | {m[0]:.2f} @ {m[1]:.1f} / {m[2]:.1f} to {m[3]:.1f} | Fireworks {m[4]:.1f}")
