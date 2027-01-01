#!/usr/bin/env python3
# routing_concept_check_01Jan.py -- v1.0 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# READ-ONLY. No model is loaded, no GPU is used, nothing is written, the held-out test is not touched. VALIDATION questions only.
# Purpose (Jonathan, 1 Jan 2027 09:05-09:06): before any retraining, validate the concept
#   "if the strong model will fail, the router should not escalate to the strong model".
# It answers three questions from results that are already stored:
#   PART 1  How many questions are of each kind?
#             kind A: the weak route (weak retrieval, weak answer) is correct                      -> no escalation needed
#             kind B: the weak route is wrong and at least one route with a strong model is correct -> escalation helps
#             kind C: the weak route is wrong and every route is wrong                               -> escalation is wasted
#   PART 2  What would a PERFECT router do (one that knows every result in advance and takes, for each question, the
#           route with the highest reward)? Once with the reward of the trainer v1.8 (old price list), once with the
#           corrected reward of the trainer v1.9 (token F1 - 0.10 x route cost, the route strong retrieval -> strong
#           answer charged with its two weak attempts). This is the upper limit of what training can reach.
#   PART 3  What do the routers we already trained do on each kind of question?
# "Correct" = the lenient verdict the trainer stores for reporting. All costs printed are the cost AS REPORTED
# (everything that ran is charged), in % of always strong, without the router's own cost.
# How: as validation_reward_27Dec.py (run 1 Jan): the dataset's GRPO trainer is loaded from the helper folder (hash
# checked), its build_rows() gives the stored result of the four routes of every validation question, and each trained
# router's route follows the trainer's rule (weak if the saved probability is above 0.5).
# Known limit: the HotpotQA validation scores of SFT(Label) + GRPO(Reward) were saved in training mode (trainer v1.8),
# so that router's rows are approximate (found 1 Jan; fixed in v1.9).
# USAGE (slr-env python, no GPU):  routing_concept_check_01Jan.py hotpotqa   |   routing_concept_check_01Jan.py twowiki
import os, sys, json, hashlib, importlib.util

os.environ["CUDA_VISIBLE_DEVICES"] = ""
H = "/mnt/hdd/jonathan/slr/stage-level-routing/lab_package"
DS = sys.argv[1] if len(sys.argv) > 1 else ""
CFG = {"hotpotqa": {"trainer": "grpo_trainer_v18_price.py", "sha": "d048e94661d8", "runs": "/mnt/hdd/jonathan/runs/config_b", "nval": 1110,
                    "pairs": [("SFT (label)", "sft", "sft_router5_ret", "sft_router5_qa"),
                              ("SFT (label) + Reward, Together AI prices, seed 17", "sft", "reward_train_ret_together_s17", "reward_train_qa_together_s17")]
                             + [(f"SFT(Label) + GRPO(Reward), Together AI prices, seed {s} (approximate)", "grpo", f"grpo_ret_qa_a1_together_s{s}", None) for s in (17, 18, 19)]
                             + [(f"GRPO (Reward), Together AI prices, seed {s}", "grpo", f"grpo_ret_qa_fresh_ep6_objective_together_s{s}", None) for s in (17, 18, 19)]},
       "twowiki": {"trainer": "grpo_trainer_v18_2w_price.py", "sha": "e6828ac8b139", "runs": "/mnt/hdd/jonathan/runs/twowiki", "nval": 400,
                   "pairs": [("SFT (label)", "sft", "sft_2w_router5_ret", "sft_2w_router5_qa"),
                             ("SFT (label) + Reward, Together AI prices, seed 17", "sft", "reward_2w_ret_together_s17", "reward_2w_qa_together_s17"),
                             ("SFT(Label) + GRPO(Reward), Together AI prices, seed 17", "grpo", "grpo_2w_warm_sft_ep3_standard_together_s17", None)]
                            + [(f"GRPO (Reward), Together AI prices, seed {s}", "grpo", f"grpo_2w_a1_fresh_ep6_objective_together_s{s}", None) for s in (17, 18, 19)]}}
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
    line = f"{tag} | accuracy {acc:.2f} % | cost {cost:.1f} % | routes taken %: " + ", ".join(f"{k} {100 * sum(route[i] == k for i in ids) / n:.1f}" for k in ROUTES)
    for k in "ABC":
        sub = [i for i in ids if KIND[i] == k]
        if not sub: continue
        stay = 100 * sum(route[i] == "WW" for i in sub) / len(sub)
        right = 100 * sum(OK[i][route[i]] for i in sub) / len(sub)
        line += f"\n      kind {k} ({len(sub)} questions): stays on the weak route {stay:.1f} % | uses a strong model {100 - stay:.1f} % | correct {right:.1f} % | cost {100 * sum(NEW[route[i]] for i in sub) / len(sub):.1f} %"
    print(line)


# ---- PART 2 ----
print("\n===== PART 2: a perfect router (knows every result; takes the route with the highest reward; on equal reward the cheaper route)")


def best(reward):
    out = {}
    for i in RP:
        b = ROUTES[0]
        for k in ROUTES[1:]:
            if reward(i, k) > reward(i, b) + 1e-12: b = k
        out[i] = b
    return out


report("PERFECT | reward of trainer v1.8 (old price list, penalty on each question)", best(lambda i, k: RP[i][k]))
report("PERFECT | corrected reward of trainer v1.9 (token F1 - 0.10 x corrected route cost)", best(lambda i, k: F1[i][k] - T.LAM * NEW[k]))
print("      (the average-budget penalty of v1.9 applies only if the average cost is above 100 %; see the cost on the line above)")


# ---- PART 3 ----
def scores(path):
    return [json.loads(l) for l in open(path)]


print("\n===== PART 3: the routers already trained (route from the saved validation scores, weak if the probability is above 0.5)")
for name, kd, d1, d2 in C["pairs"]:
    R = C["runs"]
    fr, fq = (os.path.join(R, d1, "ret_val_scores.jsonl"), os.path.join(R, d1, "qa_val_scores.jsonl")) if kd == "grpo" else \
             (os.path.join(R, d1, "val_scores.jsonl"), os.path.join(R, d2, "val_scores.jsonl"))
    if not (os.path.exists(fr) and os.path.exists(fq)):
        print(f"TRAINED | {name} | no saved validation scores"); continue
    ret = {r["idx"]: r["pW"] for r in scores(fr)}; qa = {(r["idx"], r.get("ret_choice")): r["pW"] for r in scores(fq)}
    route = {}
    for i in RP:
        if i not in ret: continue
        rc = "W" if ret[i] > 0.5 else "S"
        if (i, rc) not in qa: continue
        route[i] = rc + ("W" if qa[(i, rc)] > 0.5 else "S")
    if len(route) < N: print(f"TRAINED | {name} | INCOMPLETE: {N - len(route)} of {N} questions have no saved score; figures on the other {len(route)}:")
    report(f"TRAINED | {name}", route)
print("\ndone: read-only, nothing written")
