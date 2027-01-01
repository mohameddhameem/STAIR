#!/usr/bin/env python3
# ablation_selection_01Jan.py -- v1.0 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# READ-ONLY. No model is loaded, no GPU is used, nothing is written, the held-out test is not touched. VALIDATION questions only.
# Purpose: the selection table of the cost-weight ablation (decisions of Jonathan, 1 Jan 2027 15:53-15:55): for every
# trained setting (recipe x cost weight, seed 17) and for SFT (label), on the validation questions:
#   accuracy (lenient), cost as reported by Together AI token price (% of always strong, without the router's own cost),
#   and the ACCURACY GAIN OVER MIXING = accuracy - the accuracy of the straight line between always weak (weak retrieval ->
#   weak answer) and always strong (the strong model at both stages, no weak attempt, 100 %) at the setting's cost.
# The setting with the highest gain is the selected one (tie: the higher accuracy). A setting that is not trained yet is
# printed as such and the script says that the selection is not final.
# It is routing_concept_check_01Jan.py (sha 24e991d4d38d, run 1 Jan 09:13) with three changes and nothing else: the table
# of routers (the ablation's folders), the gain in the printed line, and the selection at the end. Same loading of the
# trainer (hash checked), same price lines, same stored results, same routing rule (weak if the saved probability is above
# 0.5), same kinds A / B / C (C = every route wrong: the share staying on the weak route shows the routing concept).
# USAGE (slr-env python, no GPU):  ablation_selection_01Jan.py hotpotqa   |   ablation_selection_01Jan.py twowiki
import os, sys, json, hashlib, importlib.util

os.environ["CUDA_VISIBLE_DEVICES"] = ""
H = "/mnt/hdd/jonathan/slr/stage-level-routing/lab_package"
DS = sys.argv[1] if len(sys.argv) > 1 else ""
WEIGHTS = ("010", "030", "050")
def _pairs(sft_ret, sft_qa):
    p = [("SFT (label), no cost in training", "sft", sft_ret, sft_qa)]
    for w in WEIGHTS:
        p.append((f"SFT (label) + Reward, cost weight 0.{w[1:]}", "sft", f"ablation_w{w}_reward_ret_s17", f"ablation_w{w}_reward_qa_s17"))
        p.append((f"SFT(Label) + GRPO(Reward), cost weight 0.{w[1:]}", "grpo", f"ablation_w{w}_sftgrpo_s17", None))
        p.append((f"GRPO (Reward), cost weight 0.{w[1:]}", "grpo", f"ablation_w{w}_grpo_s17", None))
    return p
CFG = {"hotpotqa": {"trainer": "grpo_trainer_v18_price.py", "sha": "d048e94661d8", "runs": "/mnt/hdd/jonathan/runs/config_b", "nval": 1110,
                    "pairs": _pairs("sft_router5_ret", "sft_router5_qa")},
       "twowiki": {"trainer": "grpo_trainer_v18_2w_price.py", "sha": "e6828ac8b139", "runs": "/mnt/hdd/jonathan/runs/twowiki", "nval": 400,
                   "pairs": _pairs("sft_2w_router5_ret", "sft_2w_router5_qa")}}
assert DS in CFG, "say hotpotqa or twowiki"
C = CFG[DS]; src = os.path.join(H, C["trainer"])
got = hashlib.sha256(open(src, "rb").read()).hexdigest()[:12]
print(f"{DS} | trainer {src} sha {got} (registered {C['sha']})")
if got != C["sha"]: sys.exit("REFUSING: the trainer in the helper folder is not the registered file")
sys.path.insert(0, H)
spec = importlib.util.spec_from_file_location("T", src); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)

# ---- route costs by token price: the lines of the trainer's main(), with the four Together AI prices (as in validation_reward_27Dec.py) ----
prices = {"ret_weak": 0.30, "ret_strong": 1.20, "qa_weak": 0.06, "qa_strong": 0.88}
ref = prices["ret_strong"] / T.PARAMS_B["ret_strong"]
f = {k: (prices[k] / T.PARAMS_B[k]) / ref for k in prices}
tc = T.COST_CONSTANTS
c = {"RET_W": tc["COST_RET_W"] * f["ret_weak"], "RET_S": tc["COST_RET_S"] * f["ret_strong"],
     "QA_W_GIVEN_W": tc["COST_QA_W_GIVEN_W"] * f["qa_weak"], "QA_S_GIVEN_W": tc["COST_QA_S_GIVEN_W"] * f["qa_strong"],
     "QA_W_GIVEN_S": tc["COST_QA_W_GIVEN_S"] * f["qa_weak"], "QA_S_GIVEN_S": tc["COST_QA_S_GIVEN_S"] * f["qa_strong"]}
T.C_SS = c["RET_S"] + c["QA_S_GIVEN_S"]
T.PATH[("W", "W")] = c["RET_W"] + c["QA_W_GIVEN_W"]
T.PATH[("W", "S")] = c["RET_W"] + c["QA_W_GIVEN_W"] + c["QA_S_GIVEN_W"]
T.PATH[("S", "W")] = c["RET_W"] + c["RET_S"] + c["QA_W_GIVEN_S"]
T.PATH[("S", "S")] = T.C_SS
T.LAM = 0.10
ROUTES = ("WW", "WS", "SW", "SS")          # first letter = retrieval, second = answer; listed from the cheapest to the dearest
NAME = {"WW": "weak retrieval, weak answer", "WS": "weak retrieval, strong answer", "SW": "strong retrieval, weak answer", "SS": "strong retrieval, strong answer"}
OLD = {k: T.PATH[(k[0], k[1])] / T.C_SS for k in ROUTES}                    # route cost / always strong, as the trainer v1.8 charges it
NEW = dict(OLD); NEW["SS"] = (c["RET_W"] + c["RET_S"] + c["QA_W_GIVEN_S"] + c["QA_S_GIVEN_S"]) / T.C_SS   # the one corrected route
print("route costs, % of always strong | old price list:", [round(100 * OLD[k], 2) for k in ROUTES], "| corrected:", [round(100 * NEW[k], 2) for k in ROUTES])
assert [round(100 * OLD[k], 2) for k in ROUTES] == [22.38, 32.01, 112.75, 100.0] and round(100 * NEW["SS"], 2) == 122.38

rows = T.build_rows(json.load(open(T.DATA)))["val"]
assert len(rows) == C["nval"], len(rows)
RP = {r["idx"]: r["rp"] for r in rows}; N = len(RP)
OK = {i: {k: bool(RP[i][k + "_len"]) for k in ROUTES} for i in RP}          # is the delivered answer of each route correct
F1 = {i: {k: RP[i][k] + max(0.0, OLD[k] - 1.0) + T.LAM * OLD[k] for k in ROUTES} for i in RP}   # token F1 of each route, recovered from the trainer's reward
assert all(-1e-9 <= F1[i][k] <= 1 + 1e-9 for i in RP for k in ROUTES)


def kind(i):
    if OK[i]["WW"]: return "A"
    return "B" if any(OK[i][k] for k in ROUTES) else "C"


KIND = {i: kind(i) for i in RP}
TXT = {"A": "A  weak route correct", "B": "B  weak route wrong, a strong model helps", "C": "C  weak route wrong, every route wrong"}

# ---- PART 1 ----
print(f"\n===== PART 1: the {N} validation questions by kind")
for k in "ABC":
    n = sum(KIND[i] == k for i in RP); print(f"KIND | {TXT[k]} | {n} questions | {100 * n / N:.1f} % of all")
nw = sum(KIND[i] != "A" for i in RP); ncc = sum(KIND[i] == "C" for i in RP)
print(f"KIND | of the {nw} questions the weak route gets wrong, {ncc} ({100 * ncc / nw:.1f} %) are wrong on every route")
print("for reference, every question on one fixed route:")
for k in ROUTES:
    print(f"FIXED | {NAME[k]} | accuracy {100 * sum(OK[i][k] for i in RP) / N:.2f} % | cost {100 * NEW[k]:.1f} %")


def report(tag, route):
    """route: dict question -> one of ROUTES. Prints accuracy, cost as reported, and the behaviour on each kind."""
    ids = list(route); n = len(ids)
    acc = 100 * sum(OK[i][route[i]] for i in ids) / n; cost = 100 * sum(NEW[route[i]] for i in ids) / n
    mix = ACC_W + (cost - COST_W) / (100.0 - COST_W) * (ACC_S - ACC_W)        # the straight line between always weak and always strong at this cost
    line = f"{tag} | accuracy {acc:.2f} % | cost {cost:.2f} % | line {mix:.2f} % | GAIN OVER MIXING {acc - mix:+.2f} points | routes taken %: " + ", ".join(f"{k} {100 * sum(route[i] == k for i in ids) / n:.1f}" for k in ROUTES)
    for k in "ABC":
        sub = [i for i in ids if KIND[i] == k]
        if not sub: continue
        stay = 100 * sum(route[i] == "WW" for i in sub) / len(sub)
        right = 100 * sum(OK[i][route[i]] for i in sub) / len(sub)
        line += f"\n      kind {k} ({len(sub)} questions): stays on the weak route {stay:.1f} % | uses a strong model {100 - stay:.1f} % | correct {right:.1f} % | cost {100 * sum(NEW[route[i]] for i in sub) / len(sub):.1f} %"
    print(line)
    return acc, cost, acc - mix


ACC_W = 100 * sum(OK[i]["WW"] for i in RP) / N; COST_W = 100 * NEW["WW"]        # always weak: weak retrieval -> weak answer
ACC_S = 100 * sum(OK[i]["SS"] for i in RP) / N                                    # always strong: the strong model at both stages, cost 100 %
print(f"ends of the line | always weak {ACC_W:.2f} % @ {COST_W:.2f} % | always strong {ACC_S:.2f} % @ 100.00 %")

# ---- PART 3 ----
def scores(path):
    return [json.loads(l) for l in open(path)]


print("\n===== SELECTION TABLE (validation; route from the saved validation scores, weak if the probability is above 0.5)")
RES, MISSING = [], []
for name, kd, d1, d2 in C["pairs"]:
    R = C["runs"]
    fr, fq = (os.path.join(R, d1, "ret_val_scores.jsonl"), os.path.join(R, d1, "qa_val_scores.jsonl")) if kd == "grpo" else \
             (os.path.join(R, d1, "val_scores.jsonl"), os.path.join(R, d2, "val_scores.jsonl"))
    if not (os.path.exists(fr) and os.path.exists(fq)):
        print(f"SETTING | {name} | NOT TRAINED YET"); MISSING.append(name); continue
    ret = {r["idx"]: r["pW"] for r in scores(fr)}; qa = {(r["idx"], r.get("ret_choice")): r["pW"] for r in scores(fq)}
    route = {}
    for i in RP:
        if i not in ret: continue
        rc = "W" if ret[i] > 0.5 else "S"
        if (i, rc) not in qa: continue
        route[i] = rc + ("W" if qa[(i, rc)] > 0.5 else "S")
    if len(route) < N:
        print(f"SETTING | {name} | INCOMPLETE: {N - len(route)} of {N} questions have no saved score; not used for the selection"); MISSING.append(name); continue
    acc, cost, gain = report(f"SETTING | {name}", route); RES.append((gain, acc, cost, name))
print("\n===== RANKING by accuracy gain over mixing (tie: the higher accuracy)")
for gain, acc, cost, name in sorted(RES, reverse=True):
    print(f"RANK | {gain:+.2f} points | {acc:.2f} % @ {cost:.2f} % | {name}")
if RES:
    gain, acc, cost, name = max(RES)
    print(f"\n{'SELECTED' if not MISSING else 'BEST SO FAR (NOT FINAL: ' + str(len(MISSING)) + ' settings missing)'} | {name} | {acc:.2f} % @ {cost:.2f} % | gain {gain:+.2f} points")
print("\ndone: read-only, nothing written")
