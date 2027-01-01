#!/usr/bin/env python3
# routellm_label_check_01Jan.py -- v1.0 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# READ-ONLY. No model is loaded, no GPU is used, nothing is written, nothing is sent to any service (no OpenAI call),
# the held-out test is not touched. TRAINING and VALIDATION questions only.
# Purpose (Jonathan, 1 Jan 2027 21:03): before any RouteLLM script is written for our data, check that the stored
# results hold what the RouteLLM training label needs, for every training and validation question:
#   the result of "weak model at every stage"   (weak retrieval, weak answer)      = RouteLLM's weak choice
#   the result of "strong model at every stage" (strong retrieval, strong answer)  = RouteLLM's strong choice
#   and the question text (the only thing RouteLLM's router reads; it is what would be sent for the embedding).
# It prints, per split: the number of questions; how many have both results and a question text; the accuracy of the
# two choices; and how the questions divide into the four label groups (strong only correct / weak only correct /
# both correct / both wrong), once by the lenient verdict (the measure we report) and once by token F1.
# RouteLLM's matrix factorization drops the ties (both correct, both wrong) from training; SW ranking keeps them.
# It also prints the size of the question texts and an ESTIMATE of the embedding cost (characters / 4 as tokens,
# USD 0.02 per million tokens); the real cost is on the OpenAI usage page.
# How: as routing_concept_check_01Jan.py (run 1 Jan 09:13): the dataset's GRPO trainer v1.8 is loaded from the helper
# folder (hash checked) and its build_rows() gives the stored result of the four routes of every question.
# USAGE (slr-env python, no GPU):  routellm_label_check_01Jan.py hotpotqa   |   routellm_label_check_01Jan.py twowiki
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

# ---- route costs by token price: the lines of routing_concept_check_01Jan.py, needed only to recover token F1 from the stored reward ----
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
OLD = {k: T.PATH[(k[0], k[1])] / T.C_SS for k in ("WW", "SS")}              # route cost / always strong, as the trainer v1.8 charges it
print("cost of the two choices, % of always strong:", {k: round(100 * OLD[k], 2) for k in OLD})
assert round(100 * OLD["WW"], 2) == 22.38 and round(100 * OLD["SS"], 2) == 100.0

data = json.load(open(T.DATA))
rows = T.build_rows(data)
assert len(rows["val"]) == C["nval"], len(rows["val"])
EPS = 1e-9
problems = 0
for split in ("train", "val"):
    R = rows[split]; n = len(R)
    name = "TRAINING" if split == "train" else "VALIDATION"
    print(f"\n===== {name}: {n} questions")
    ids = [r["idx"] for r in R]
    assert len(set(ids)) == n, "a question appears twice"
    have = 0; text = 0; chars = 0
    grp = {"strong only correct": 0, "weak only correct": 0, "both correct": 0, "both wrong": 0}
    f1g = {"strong higher": 0, "weak higher": 0, "equal": 0}
    accw = accs = 0
    for r in R:
        rp = r["rp"]; i = r["idx"]
        ok = all(k in rp for k in ("WW", "SS", "WW_len", "SS_len"))
        have += ok
        q = data[i].get("question", "") if isinstance(data[i], dict) else ""
        good = isinstance(q, str) and len(q.strip()) > 0
        text += good; chars += len(q) if good else 0
        if not ok: continue
        w, s = bool(rp["WW_len"]), bool(rp["SS_len"]); accw += w; accs += s
        grp["strong only correct" if (s and not w) else "weak only correct" if (w and not s) else "both correct" if (w and s) else "both wrong"] += 1
        fw = rp["WW"] + max(0.0, OLD["WW"] - 1.0) + T.LAM * OLD["WW"]       # token F1 of the weak choice, recovered from the trainer's reward
        fs = rp["SS"] + max(0.0, OLD["SS"] - 1.0) + T.LAM * OLD["SS"]       # token F1 of the strong choice
        assert -1e-6 <= fw <= 1 + 1e-6 and -1e-6 <= fs <= 1 + 1e-6, (i, fw, fs)
        f1g["strong higher" if fs > fw + EPS else "weak higher" if fw > fs + EPS else "equal"] += 1
    print(f"HAVE | both results stored (weak at every stage, strong at every stage): {have} of {n}")
    print(f"HAVE | question text present: {text} of {n}")
    problems += (n - have) + (n - text)
    print(f"ACCURACY (lenient) | weak at every stage {100 * accw / n:.2f} % | strong at every stage {100 * accs / n:.2f} %")
    print("LABEL GROUPS by the lenient verdict:")
    for k, v in grp.items(): print(f"   {k}: {v} ({100 * v / n:.1f} %)")
    nt = grp["both correct"] + grp["both wrong"]
    print(f"   -> a winner exists on {n - nt} questions ({100 * (n - nt) / n:.1f} %); ties {nt} ({100 * nt / n:.1f} %) -- matrix factorization drops ties, SW ranking keeps them")
    print("LABEL GROUPS by token F1:")
    for k, v in f1g.items(): print(f"   {k}: {v} ({100 * v / n:.1f} %)")
    tok = chars / 4.0
    print(f"QUESTION TEXT | {chars} characters in all | about {tok:,.0f} tokens (estimate: characters / 4) | embedding cost about USD {tok * 0.02 / 1e6:.4f} (estimate)")

print("\nRESULT:", "every training and validation question has both results and a question text" if problems == 0 else f"{problems} missing items -- see the HAVE lines")
print("Nothing was written, nothing was sent, the held-out test was not read.")
