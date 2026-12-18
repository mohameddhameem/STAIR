#!/usr/bin/env python3
# reprice_featherless_hotpotqa_18Dec.py — v1.0 2026-12-18. Re-prices the HotpotQA held-out results of 18 Dec with the
# FEATHERLESS prices (Prof. Pan, 18 Dec). Pure arithmetic on figures already measured; reads no run, no model, no data.
# Inputs, all from the held-out readout of 18 Dec (recipes_heldout_cost_18Dec.py v1.1, 1,481 questions, 0.5 threshold):
#   accuracy, share of the four routes, router tokens per question.
# Tokens per call: AgentTTS Table 4 — retrieval 2,048 input + 128 output; answering 256 input + 64 output.
# Featherless prices, USD per million tokens, input / output (model pages read 18 Dec 2026).
P = {"rw": (0.17, 0.20), "rs": (0.37, 0.40), "qw": (0.0509, 0.335), "qs": (0.72, 0.72), "router": (0.04, 0.08)}
TOK = {"r": (2048, 128), "q": (256, 64)}
FW = {"rw": 0.20, "rs": 0.90, "qw": 0.10, "qs": 0.90, "router": 0.10}          # Fireworks size rates, for comparison
def call(m, table):                                                             # cost of one call of model m
    i, o = TOK[m[0]]
    return i * table[m][0] + o * table[m][1] if isinstance(table[m], tuple) else (i + o) * table[m]
def routes(table):                                                              # everything that ran is counted (weak first)
    c = {m: call(m, table) for m in ("rw", "rs", "qw", "qs")}
    return {"WW": c["rw"] + c["qw"], "WS": c["rw"] + c["qw"] + c["qs"], "SW": c["rw"] + c["rs"] + c["qw"],
            "SS": c["rw"] + c["rs"] + c["qw"] + c["qs"]}, c["rs"] + c["qs"]
R, STRONG = routes(P); RF, STRONGF = routes(FW)
print("always strong, cost per question (USD x 1e-6): retrieval %.1f + answering %.1f = %.1f" % (call("rs", P), call("qs", P), STRONG))
print("route cost, % of always strong, Featherless:", {k: round(100 * v / STRONG, 1) for k, v in R.items()}, "| Fireworks:", {k: round(100 * v / STRONGF, 1) for k, v in RF.items()})
# recipe: accuracy, FLOP cost with router, Fireworks price with router, route shares % (WW, WS, SW, SS), router tokens per question
ROWS = [("Always weak (weak retrieval, weak answer)", None, 8.6, None, (100, 0, 0, 0), 0),
        ("SFT (label)", 69.89, 48.2, 62.1, (45.7, 13.2, 31.3, 9.9), 784),
        ("SFT (label) + Reward, trained on FLOP", 74.34, 50.6, 64.6, (22.3, 39.7, 13.1, 24.9), 784),
        ("SFT (label) + Reward, trained on price", 74.54, 52.2, 66.3, (17.6, 43.6, 10.3, 28.5), 784),
        ("SFT(Label) + GRPO(Reward), trained on FLOP", 74.27, 50.7, 64.8, (21.8, 40.2, 11.7, 26.2), 781),
        ("SFT(Label) + GRPO(Reward), trained on price", 74.88, 53.4, 67.5, (6.3, 56.4, 1.1, 36.2), 781),
        ("GRPO (Reward), trained on FLOP", 74.21, 54.8, 68.9, (0.0, 62.1, 0.0, 37.9), 771),
        ("GRPO (Reward), trained on price", 75.89, 68.0, 82.1, (0.0, 47.1, 0.0, 52.9), 771),
        ("Always strong", 76.77, 100.0, 100.0, None, 0)]
print("TABLE | accuracy @ FLOP cost / Featherless price, with router, % of always strong | Fireworks price | check: Fireworks recomputed here")
for name, acc, flop, fw, sh, rtok in ROWS:
    if sh is None: print(f"TABLE | {name} | {acc:.2f} @ 100.0 / 100.0 | 100.0 |"); continue
    base = sum(s / 100 * R[k] for s, k in zip(sh, ("WW", "WS", "SW", "SS")))
    router = (rtok - 2) * P["router"][0] + 2 * P["router"][1] if rtok else 0.0     # two calls, one output token each
    basef = sum(s / 100 * RF[k] for s, k in zip(sh, ("WW", "WS", "SW", "SS"))) + rtok * FW["router"]
    print(f"TABLE | {name} | {'' if acc is None else '%.2f' % acc} @ {flop:.1f} / {100 * (base + router) / STRONG:.1f} | {'' if fw is None else '%.1f' % fw} | {100 * basef / STRONGF:.1f}"
          f" | of which router {100 * router / STRONG:.1f}")
