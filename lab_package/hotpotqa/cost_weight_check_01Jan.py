#!/usr/bin/env python3
# cost_weight_check_01Jan.py -- v1.0 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# READ-ONLY. No model is loaded, no GPU is used, nothing is written, the held-out test is not touched. VALIDATION questions only.
# Purpose (Jonathan, 1 Jan 2027 09:16: "let's change the cost cost weight."): choose the new cost weight from evidence,
# before any retraining. The routing concept check of 09:13 showed that with the cost weight 0.10 a wasted strong answer
# costs 0.0096 of reward and a wasted strong retrieval 0.090, against up to 1.0 for a correct answer.
# For each candidate cost weight w the reward of a route is (corrected price list, as trainer v1.9):
#       token F1 of the delivered answer - w x route cost / always-strong cost
# and the script prints, on the validation questions:
#   BREAK-EVEN  how sure the router must be that escalating turns a wrong answer into a right one before escalating pays:
#               w x (extra cost of escalating). Example: 0.45 = escalate only if the chance of success is above 45 %.
#   PERFECT     a router that knows every result and takes the route with the highest reward: the upper limit at this w.
#               Its accuracy shows how much accuracy the weight itself gives up.
#   ANSWER ALWAYS ESCALATED   the best a router can do if, like our GRPO (Reward) routers today, it always takes the
#               strong answer and only chooses the retrieval. PERFECT minus this = what the reward pays for following
#               the concept at the answer stage.
#   RETRIEVAL NEVER ESCALATED the best a router can do with weak retrieval only. PERFECT minus this = what the reward
#               pays for using strong retrieval where it helps.
#   FIXED       every question on one route (a router that makes no choice). If a fixed route is close to PERFECT, the
#               router has little reason to learn to choose.
# Built on routing_concept_check_01Jan.py (sha 24e991d4d38d, run 1 Jan 09:13): same loading of the trainer (hash checked),
# same price lines, same stored results, same kinds A / B / C. Costs printed = cost as reported, % of always strong,
# without the router's own cost. "Correct" = the lenient verdict the trainer stores.
# USAGE (slr-env python, no GPU):  cost_weight_check_01Jan.py hotpotqa   |   cost_weight_check_01Jan.py twowiki
import os, sys, json, hashlib, importlib.util

os.environ["CUDA_VISIBLE_DEVICES"] = ""
H = "/mnt/hdd/jonathan/slr/stage-level-routing/lab_package"
DS = sys.argv[1] if len(sys.argv) > 1 else ""
CFG = {"hotpotqa": {"trainer": "grpo_trainer_v18_price.py", "sha": "d048e94661d8", "nval": 1110},
       "twowiki": {"trainer": "grpo_trainer_v18_2w_price.py", "sha": "e6828ac8b139", "nval": 400}}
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

WEIGHTS = (0.10, 0.20, 0.30, 0.50, 0.75, 1.00)
UP_RET = NEW["SW"] - NEW["WW"]          # extra cost of escalating the retrieval (strong retrieval after the weak one)
UP_ANS = NEW["WS"] - NEW["WW"]          # extra cost of escalating the answer (strong answer after the weak one)
print(f"extra cost of escalating, % of always strong: retrieval {100 * UP_RET:.2f} | answer {100 * UP_ANS:.2f}")
print(f"{N} validation questions | kind A {sum(KIND[i] == 'A' for i in RP)} | kind B {sum(KIND[i] == 'B' for i in RP)} | kind C {sum(KIND[i] == 'C' for i in RP)}")


def best(w, allowed):
    """for each question the route with the highest reward among the allowed routes; on equal reward the cheaper route"""
    out = {}
    for i in RP:
        b = allowed[0]
        for k in allowed[1:]:
            if F1[i][k] - w * NEW[k] > F1[i][b] - w * NEW[b] + 1e-12: b = k
        out[i] = b
    return out


def line(tag, w, route):
    rew = sum(F1[i][route[i]] - w * NEW[route[i]] for i in RP) / N
    acc = 100 * sum(OK[i][route[i]] for i in RP) / N; cost = 100 * sum(NEW[route[i]] for i in RP) / N
    cs = [i for i in RP if KIND[i] == "C"]
    print(f"{tag} | reward {rew:.4f} | accuracy {acc:.2f} % | cost {cost:.1f} % | routes %: " + ", ".join(f"{k} {100 * sum(route[i] == k for i in RP) / N:.1f}" for k in ROUTES)
          + f" | kind C: stays on the weak route {100 * sum(route[i] == 'WW' for i in cs) / len(cs):.1f} %, cost {100 * sum(NEW[route[i]] for i in cs) / len(cs):.1f} %")
    return rew


for w in WEIGHTS:
    print(f"\n===== cost weight {w:.2f}")
    print(f"BREAK-EVEN | escalating pays only if the chance that it turns a wrong answer into a right one is above: retrieval {100 * w * UP_RET:.1f} % | answer {100 * w * UP_ANS:.1f} %")
    p = line("PERFECT", w, best(w, ROUTES))
    q = line("ANSWER ALWAYS ESCALATED (perfect retrieval choice)", w, best(w, ("WS", "SS")))
    r = line("RETRIEVAL NEVER ESCALATED (perfect answer choice)", w, best(w, ("WW", "WS")))
    fx = {k: line(f"FIXED {NAME[k]}", w, {i: k for i in RP}) for k in ROUTES}
    top = max(fx, key=fx.get)
    print(f"PAYS | for the concept at the answer stage {p - q:.4f} | for strong retrieval where it helps {p - r:.4f} | for choosing at all, over the best fixed route ({NAME[top]}) {p - fx[top]:.4f}")
print("\ndone: read-only, nothing written")
