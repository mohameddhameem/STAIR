#!/usr/bin/env python3
# reprice_median_19Dec.py — v1.2 2026-12-19 (v1.1 + high-end price lists for the sensitivity analysis: SiliconFlow, MedAgentBench only, and DeepInfra; router 0.10 assumed for both). v1.1: v1.0 + Together AI prices as printed in AgentTTS Table 10; router 0.10 assumed). Re-prices the existing held-out results with the MEDIAN price of the six
# providers on the provider slide (Featherless, DeepInfra, SiliconFlow, Novita, Fireworks, Together AI), as Jonathan asked on
# 19 Dec 18:39. Pure arithmetic on figures already measured on the lab; reads no run, no model, no data. No retraining.
# Median prices, USD per million tokens, input / output, as shown on the slide:
MED = {"router": (0.10, 0.10), "q7": (0.12, 0.15), "q72": (0.49, 0.50), "l3": (0.05, 0.06), "l70": (0.89, 0.89)}
TOG = {"router": (0.10, 0.10), "q7": (0.30, 0.30), "q72": (1.20, 1.20), "l3": (0.06, 0.06), "l70": (0.88, 0.88)}   # Together AI (AgentTTS Table 10); router: smallest size bracket
FEA = {"router": (0.04, 0.08), "q7": (0.17, 0.20), "q72": (0.37, 0.40), "l3": (0.0509, 0.335), "l70": (2.88, 2.88)}   # check only
# High end of the strong / weak ratio for the Qwen pair (sensitivity, asked 19 Dec 20:47). Neither provider lists the router: 0.10 assumed, as in TOG and MED.
SIL = {"router": (0.10, 0.10), "q7": (0.05, 0.05), "q72": (0.59, 0.59)}                                                  # SiliconFlow: Qwen pair only (ratio 11.8), so MedAgentBench only
DPI = {"router": (0.10, 0.10), "q7": (0.04, 0.10), "q72": (0.36, 0.40), "l3": (0.012, 0.024), "l70": (0.23, 0.40)}      # DeepInfra (ratio 9.0 and 19.2); its 7B price is on the model page only, not confirmed as sold

# ---------------- MedAgentBench: token totals printed by reprice_featherless_18Dec.py on the lab, 18 Dec 23:55 ----------------
STRONG = 1528002                                   # always strong: tokens on the strong model, 150 instances
MAB = {  # setting: [(weak tokens, strong tokens, router tokens) for seeds 17, 18, 19]
 "Always weak": [(3619662, 0, 0)],
 "RightRoute, all AI | FLOP": [(1640391, 544067, 161346), (1593218, 544301, 160182), (1522831, 555046, 160182)],
 "RightRoute, all AI | price": [(1188481, 577408, 168940), (1188481, 591853, 168940), (1522830, 526122, 160182)],
 "RightRoute, AI -> Human -> AI | FLOP": [(2862910, 409972, 273449), (2447999, 465124, 274987), (3179569, 341721, 253665)],
 "RightRoute, AI -> Human -> AI | price": [(2874060, 381750, 272785), (3811292, 170044, 244294), (3179569, 332500, 253665)],
 "RightRoute, AI -> Human -> Human | FLOP": [(1955539, 502302, 250900), (2678992, 419341, 261216), (2992642, 324250, 249448)],
 "RightRoute, AI -> Human -> Human | price": [(1442377, 529172, 205571), (1718388, 508151, 227754), (2058016, 445599, 220079)],
}
def mab(P, io):                                    # io = 0: every weak / strong token at the input price; 1: at the output price
    out = {}
    for k, runs in MAB.items():
        v = [100 * (w * P["q7"][io] + s * P["q72"][io] + r * P["router"][0]) / (STRONG * P["q72"][io]) for w, s, r in runs]
        out[k] = sum(v) / len(v)
    return out
print("MedAgentBench, AI cost with router, % of always strong, low (input price) to high (output price)")
for name, P in (("Featherless (check against the lab output)", FEA), ("MEDIAN", MED), ("TOGETHER AI", TOG), ("SILICONFLOW (high end)", SIL), ("DEEPINFRA (high end)", DPI)):
    lo, hi = mab(P, 0), mab(P, 1)
    for k in MAB: print(f"TABLE | {name} | {k} | {lo[k]:.1f} to {hi[k]:.1f}")

# ---------------- HotpotQA: route shares and router tokens measured on the held-out test, 18 Dec ----------------
TOK = {"r": (2048, 128), "q": (256, 64)}           # AgentTTS Table 4: input, output tokens of one call
def call(P, m, stage): return TOK[stage][0] * P[m][0] + TOK[stage][1] * P[m][1]
ROWS = [("SFT (label)", (45.7, 13.2, 31.3, 9.9), 784), ("SFT (label) + Reward | FLOP", (22.3, 39.7, 13.1, 24.9), 784),
        ("SFT (label) + Reward | price", (17.6, 43.6, 10.3, 28.5), 784), ("SFT(Label) + GRPO(Reward) | FLOP", (21.8, 40.2, 11.7, 26.2), 781),
        ("SFT(Label) + GRPO(Reward) | price", (6.3, 56.4, 1.1, 36.2), 781), ("GRPO (Reward) | FLOP", (0.0, 62.1, 0.0, 37.9), 771),
        ("GRPO (Reward) | price", (0.0, 47.1, 0.0, 52.9), 771)]
print("HotpotQA, cost % of always strong (fixed routes: their two models only; RightRoute rows: everything that ran + router)")
for name, P in (("Featherless (check)", FEA), ("MEDIAN", MED), ("TOGETHER AI", TOG), ("DEEPINFRA (high end)", DPI)):
    rw, rs, qw, qs = call(P, "q7", "r"), call(P, "q72", "r"), call(P, "l3", "q"), call(P, "l70", "q"); S = rs + qs
    for n, c in (("Always weak", rw + qw), ("Weak retrieval, strong answer", rw + qs), ("Strong retrieval, weak answer", rs + qw)):
        print(f"TABLE | {name} | {n} | {100 * c / S:.1f}")
    R = {"WW": rw + qw, "WS": rw + qw + qs, "SW": rw + rs + qw, "SS": rw + rs + qw + qs}
    for n, sh, rt in ROWS:
        base = sum(x / 100 * R[k] for x, k in zip(sh, ("WW", "WS", "SW", "SS"))); router = (rt - 2) * P["router"][0] + 2 * P["router"][1]
        print(f"TABLE | {name} | RightRoute, {n} | {100 * (base + router) / S:.1f} (router {100 * router / S:.1f})")
