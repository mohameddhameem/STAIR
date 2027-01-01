#!/usr/bin/env python3
# validation_reward_27Dec.py -- v1.1 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# v1.1 = v1.0 of 27 Dec (sha 56bcce99cf8b, never run) with ONE addition: after the table with the cost the trainers used,
#   a second table with the cost AS REPORTED. The only difference between the two: the route strong retrieval -> strong
#   answer is charged as always strong in training (no weak attempt), and with its two weak attempts in the reported
#   results (weak retrieval + strong retrieval + weak answer + strong answer). The other three routes are the same in both.
#   The reward formula is the trainer's in both tables; only that one route cost changes. Why: on 2Wiki (read 27 Dec) the
#   recipe with the highest training reward costs more than always strong as reported.
# READ-ONLY. No model is loaded, no GPU is used, nothing is written, and the held-out test is not touched.
# Purpose (decided 26 Dec): the recipe of the main results is chosen among four recipes on the VALIDATION reward. The two
# GRPO recipes print that reward at the end of training; SFT (label) and SFT (label) + Reward do not. This script computes
# the same quantity for every recipe from the validation scores each trainer saved, so that the four can be compared.
# How: it loads the dataset's GRPO trainer as a module (the copy in the helper folder, hash checked) and uses the
# trainer's own build_rows(): the reward of each of the four routes of every validation question,
#     token F1 of the delivered answer - max(0, route cost / always-strong cost - 1) - 0.10 x route cost / always-strong cost,
# with the route costs by Together AI token price set exactly as in the trainer's main() (the same lines). Then, for each
# pair of routers, the route of each question follows the trainer's rule in evaluate(): weak retrieval if its probability
# is above 0.5, then the weak answer if its probability is above 0.5. The mean over the validation questions is the
# trainer's "val_meanR_delivered".
# Check (the script stops if it fails): for every GRPO run the reward, accuracy and mean cost computed here must equal
# the run's manifest (final evaluation) within 0.0006, 0.06 points and 0.15 units.
# USAGE (slr-env python, no GPU):  validation_reward_27Dec.py hotpotqa   |   validation_reward_27Dec.py twowiki
import os, sys, json, hashlib, importlib.util

os.environ["CUDA_VISIBLE_DEVICES"] = ""
H = "/mnt/hdd/jonathan/slr/stage-level-routing/lab_package"
DS = sys.argv[1] if len(sys.argv) > 1 else ""
CFG = {"hotpotqa": {"trainer": "grpo_trainer_v18_price.py", "sha": "d048e94661d8", "runs": "/mnt/hdd/jonathan/runs/config_b", "nval": 1110,
                    "pairs": [("SFT (label)", "sft", "sft_router5_ret", "sft_router5_qa"),
                              ("SFT (label) + Reward, Together AI prices, seed 17", "sft", "reward_train_ret_together_s17", "reward_train_qa_together_s17")]
                             + [(f"SFT(Label) + GRPO(Reward), Together AI prices, seed {s}", "grpo", f"grpo_ret_qa_a1_together_s{s}", None) for s in (17, 18, 19)]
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

# ---- route costs by token price: the lines of the trainer's main(), with the four Together AI prices ----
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
pct = [round(100 * T.PATH[k] / T.C_SS, 2) for k in (("W", "W"), ("W", "S"), ("S", "W"), ("S", "S"))]
print(f"route costs by token price, % of always strong: {pct} | always strong {T.C_SS:.2f} units | cost weight {T.LAM}")
assert pct == [22.38, 32.01, 112.75, 100.0], pct

DATA = json.load(open(T.DATA))
for ACC in ("training", "reported"):
    if ACC == "reported":      # the one change: charge the two weak attempts on the route strong retrieval -> strong answer
        T.PATH[("S", "S")] = c["RET_W"] + c["RET_S"] + c["QA_W_GIVEN_S"] + c["QA_S_GIVEN_S"]
    print(f"===== cost accounting: {ACC} | route costs, % of always strong: {[round(100 * T.PATH[k] / T.C_SS, 2) for k in (('W', 'W'), ('W', 'S'), ('S', 'W'), ('S', 'S'))]}")
    rows = T.build_rows(DATA)["val"]
    print(f"validation questions: {len(rows)} (expect {C['nval']})"); assert len(rows) == C["nval"]
    RP = {r["idx"]: r["rp"] for r in rows}
    for k, nm in (("WW", "every question on the route weak retrieval, weak answer"), ("WS", "weak retrieval, strong answer"), ("SW", "strong retrieval, weak answer"), ("SS", "strong retrieval, strong answer")):
        print(f"FIXED | {nm} | reward {sum(RP[i][k] for i in RP) / len(RP):.4f} | lenient accuracy {100 * sum(RP[i][k + '_len'] for i in RP) / len(RP):.2f} % | route cost {T.PATH[(k[0], k[1])]:.1f}")


    def scores(path):
        return [json.loads(l) for l in open(path)]


    print("VALIDATION | recipe | reward | lenient accuracy % | mean route cost | weak model chosen for retrieval % | weak answer kept %")
    for name, kind, d1, d2 in C["pairs"]:
        R = C["runs"]
        fr, fq = (os.path.join(R, d1, "ret_val_scores.jsonl"), os.path.join(R, d1, "qa_val_scores.jsonl")) if kind == "grpo" else \
                 (os.path.join(R, d1, "val_scores.jsonl"), os.path.join(R, d2, "val_scores.jsonl"))
        if not (os.path.exists(fr) and os.path.exists(fq)):
            print(f"VALIDATION | {name} | no saved validation scores ({fr if not os.path.exists(fr) else fq})"); continue
        ret = {r["idx"]: r["pW"] for r in scores(fr)}; qa = {(r["idx"], r.get("ret_choice")): r["pW"] for r in scores(fq)}
        tot = acc = cost = wret = wans = 0.0; missing = 0
        for i in RP:
            if i not in ret: missing += 1; continue
            rc = "W" if ret[i] > 0.5 else "S"                       # the trainer's rule in evaluate()
            if (i, rc) not in qa: missing += 1; continue
            qc = "W" if qa[(i, rc)] > 0.5 else "S"
            tot += RP[i][rc + qc]; acc += RP[i][rc + qc + "_len"]; cost += T.PATH[(rc, qc)]; wret += rc == "W"; wans += qc == "W"
        n = len(RP) - missing
        if missing:
            print(f"VALIDATION | {name} | INCOMPLETE: {missing} of {len(RP)} validation questions have no saved score for the route taken; figures on the other {n}:")
        line = f"VALIDATION | {name} | {tot / n:.4f} | {100 * acc / n:.2f} | {cost / n:.1f} | {100 * wret / n:.1f} | {100 * wans / n:.1f}"
        if kind == "grpo":
            fin = json.load(open(os.path.join(R, d1, "manifest.json")))["final_fullval"]
            ok = abs(tot / n - fin["val_meanR_delivered"]) < 0.0006 and abs(acc / n - fin["val_lenient_acc"]) < 0.0006 and abs(cost / n - fin["val_mean_cost"]) < 0.15
            if ACC == "training":      # the check: the trainer's own final evaluation must be reproduced
                line += f" | manifest {fin['val_meanR_delivered']} / {100 * fin['val_lenient_acc']:.2f} / {fin['val_mean_cost']}: {'reproduced' if ok else 'NOT REPRODUCED'}"
                print(line); assert ok and not missing, "the trainer's final evaluation is not reproduced: the figures of this script cannot be used"
            else:
                print(line)
        else:
            print(line)
print("done: read-only, nothing written")
