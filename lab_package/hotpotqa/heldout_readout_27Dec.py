#!/usr/bin/env python3
# heldout_readout_27Dec.py — v1.1 DRAFT 2026-12-27 (for Jonathan's line-by-line validation)
# v1.1 = heldout_readout_26Dec.py v1.0 (sha c121a22e12ea, run 26 Dec) with ONE change: the row SFT(Label) + GRPO(Reward) trained
#   with the Together AI prices becomes three rows (seeds 17, 18, 19) with a MEAN line. Everything else is v1.0:
# READ-ONLY readout of the HotpotQA routers on the HELD-OUT TEST (1,481 questions). No model, no GPU, nothing written.
# It reads the router probabilities stored at each router's own held-out read (test_scores/) and the stored outcomes of the
# four routes (router_data_standard.jsonl), and reports every router at ONE fixed rule, the 0.5 threshold at both stages
# (decided 18 Dec), in the reporting format decided 23 Dec:
#   accuracy @ token price cost / FLOP cost, both WITH router, as % of always strong alone.
# This file is recipes_heldout_cost_18Dec.py v1.1 (sha eb20b7c6b42a, run 18 Dec) with FIVE changes and nothing else:
#   1. the prices: Together AI (retrieval 0.30 / 1.20, answering 0.06 / 0.88, router 0.10 USD per million tokens;
#      18 Dec: 0.20 / 0.90 / 0.10 / 0.90 / 0.10), and a check that they give the route costs the trainings printed;
#   2. the rows (table RECIPES): the routers trained with the Together AI prices and the GRPO (Reward) seeds trained with
#      the FLOP cost are added; the two rows trained with the 17 Dec prices are removed (those prices are no longer used);
#   3. the order of the two costs in every printed line: token price first, FLOP second;
#   4. the four fixed routes (always weak ... always strong) are printed with the same prices; a fixed route's cost is its
#      two models only (no weak attempt before a strong one, no router), as in fixed_routes_heldout_18Dec.py;
#   5. a MEAN line for each group of three seeds.
# Cost = EVALUATION ACCOUNTING: everything that ran is counted (weak first at every stage): route costs 80 / 195 / 894 /
#   1,009 units by FLOP; by price each execution is weighted by (price / parameters) relative to the strong retrieval model.
# Router cost: tokens of its two calls per question, counted with the router's tokenizer; 1.5 x tokens / 192 units by FLOP,
#   x (0.10 / 1.5) / (1.20 / 72) = 4.0 by price.
# Checks (the script stops if they are not reproduced): always strong 76.77; GRPO (Reward) seed 17 trained with the FLOP
#   cost at 0.5 = 74.21 @ 54.2 % by FLOP without router; SFT(Label) + GRPO(Reward) at 0.95 / 0.55 / 0.65 = 76.23 @ 80.5 %.
# USAGE (slr-env python): heldout_readout_27Dec.py <helper directory>
import os, sys, json
os.environ.setdefault("SLR_POOL_K", "100"); os.environ.setdefault("SLR_SHUFFLE", "off")
HELP = sys.argv[1]; sys.path.insert(0, HELP)
import run_labels4 as R
import router_prompts as RP
import router_prompts_objective
from transformers import AutoTokenizer

B = "/mnt/hdd/jonathan/runs/config_b"
GRID, TS, DATA, ROWS = f"{B}/router_data_standard.jsonl", f"{B}/test_scores", "/mnt/hdd/jonathan/data/tts_test.json", f"{B}/ret_labels/ret_labels.jsonl"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# row -> (retrieval scores, answering scores, router prompt, group for the MEAN line)
RECIPES = [("GRPO (Reward), trained with the Together AI prices, seed 17", "ret_grpo_fresh_objective_together_s17", "qa_grpo_fresh_objective_together_s17", "reward", "GRPO (Reward), trained with the Together AI prices"),
           ("GRPO (Reward), trained with the Together AI prices, seed 18", "ret_grpo_fresh_objective_together_s18", "qa_grpo_fresh_objective_together_s18", "reward", "GRPO (Reward), trained with the Together AI prices"),
           ("GRPO (Reward), trained with the Together AI prices, seed 19", "ret_grpo_fresh_objective_together_s19", "qa_grpo_fresh_objective_together_s19", "reward", "GRPO (Reward), trained with the Together AI prices"),
           ("GRPO (Reward), trained with the FLOP cost, seed 17", "ret_grpo_fresh_objective", "qa_grpo_fresh_objective", "reward", "GRPO (Reward), trained with the FLOP cost"),
           ("GRPO (Reward), trained with the FLOP cost, seed 18", "ret_grpo_fresh_objective_flop_s18", "qa_grpo_fresh_objective_flop_s18", "reward", "GRPO (Reward), trained with the FLOP cost"),
           ("GRPO (Reward), trained with the FLOP cost, seed 19", "ret_grpo_fresh_objective_flop_s19", "qa_grpo_fresh_objective_flop_s19", "reward", "GRPO (Reward), trained with the FLOP cost"),
           ("SFT (label)", "ret_label", "qa_label", "sft", None),
           ("SFT (label) + Reward, trained with the FLOP cost", "ret_reward", "qa_reward", "sft", None),
           ("SFT (label) + Reward, trained with the Together AI prices", "ret_reward_together_s17", "qa_reward_together_s17", "sft", None),
           ("SFT(Label) + GRPO(Reward), trained with the FLOP cost", "ret_grpo_a1", "qa_grpo_a1", "sft", None),
           ("SFT(Label) + GRPO(Reward), trained with the Together AI prices, seed 17", "ret_grpo_a1_together_s17", "qa_grpo_a1_together_s17", "sft", "SFT(Label) + GRPO(Reward), trained with the Together AI prices"),
           ("SFT(Label) + GRPO(Reward), trained with the Together AI prices, seed 18", "ret_grpo_a1_together_s18", "qa_grpo_a1_together_s18", "sft", "SFT(Label) + GRPO(Reward), trained with the Together AI prices"),
           ("SFT(Label) + GRPO(Reward), trained with the Together AI prices, seed 19", "ret_grpo_a1_together_s19", "qa_grpo_a1_together_s19", "sft", "SFT(Label) + GRPO(Reward), trained with the Together AI prices")]
PARAMS_B = {"rw": 7.0, "rs": 72.0, "qw": 3.0, "qs": 70.0, "router": 1.5}
PRICE = {"rw": 0.30, "rs": 1.20, "qw": 0.06, "qs": 0.88, "router": 0.10}      # USD per million tokens (Together AI, decided 23 Dec)
UNITS = {"rw": 77, "rs": 814, "qw": 3, "qs": 115}                               # stored cost of one execution (AgentTTS Table 5)
ref = PRICE["rs"] / PARAMS_B["rs"]; FP = {k: (PRICE[k] / PARAMS_B[k]) / ref for k in PRICE}


def route_costs(f):
    """Evaluation accounting: route index 0 WW, 1 WS, 2 SW, 3 SS; every execution that ran is counted."""
    c = {k: UNITS[k] * f[k] for k in UNITS}
    return [c["rw"] + c["qw"], c["rw"] + c["qw"] + c["qs"], c["rw"] + c["rs"] + c["qw"], c["rw"] + c["rs"] + c["qw"] + c["qs"]], c["rs"] + c["qs"]


SIZE, CSS = route_costs({k: 1.0 for k in UNITS}); PRICED, CSP = route_costs(FP)
assert SIZE == [80, 195, 894, 1009] and CSS == 929
# the same prices in the TRAINING accounting must give the route costs every Together AI training printed: 22.38 / 32.01 / 112.75 / 100
_c = {k: UNITS[k] * FP[k] for k in UNITS}
_tr = [round(100 * x / CSP, 2) for x in (_c["rw"] + _c["qw"], _c["rw"] + _c["qw"] + _c["qs"], _c["rw"] + _c["rs"] + _c["qw"], _c["rs"] + _c["qs"])]
print(f"price factors {({k: round(v, 4) for k, v in FP.items()})} | route costs in the training accounting {_tr}"); assert _tr == [22.38, 32.01, 112.75, 100.0]
test = [g for g in map(json.loads, open(GRID)) if g["split"] == "test"]; assert len(test) == 1481
ss = 100 * sum(g["em_standard"][3] for g in test) / len(test)
print(f"held-out test n={len(test)} | always strong {ss:.2f} @ 100 / 100"); assert abs(ss - 76.77) < 0.01
# ---- the four fixed routes: accuracy, and the cost of the two models the route runs (no router), token price / FLOP ----
for _k, (_n, _r, _q) in enumerate((("Always weak (weak retrieval, weak answer)", "rw", "qw"), ("Weak retrieval, strong answer", "rw", "qs"),
                                   ("Strong retrieval, weak answer", "rs", "qw"), ("Always strong (strong retrieval, strong answer)", "rs", "qs"))):
    print(f"FIXED | {_n} | {100 * sum(g['em_standard'][_k] for g in test) / len(test):.2f} @ {100 * (_c[_r] + _c[_q]) / CSP:.1f} / {100 * (UNITS[_r] + UNITS[_q]) / CSS:.1f}")


def load(fn):
    return {(r["idx"], r.get("ret_choice")): r["pW"] for r in map(json.loads, open(f"{TS}/{fn}.jsonl"))}


def routes(ret, qa, tr, tw, ts):
    out = {}
    for g in test:
        i = g["idx"]
        if ret[(i, None)] >= tr: out[i] = 0 if qa[(i, "W")] >= tw else 1
        else:                    out[i] = 2 if qa[(i, "S")] >= ts else 3
    return out


def acc_cost(rt, table, css):
    return 100 * sum(g["em_standard"][rt[g["idx"]]] for g in test) / len(test), 100 * sum(table[rt[g["idx"]]] for g in test) / len(test) / css


# ---- checks against the registered held-out reads (FLOP, without router) ----
a, c = acc_cost(routes(load("ret_grpo_fresh_objective"), load("qa_grpo_fresh_objective"), 0.5, 0.5, 0.5), SIZE, CSS)
print(f"check GRPO (Reward) at 0.5: {a:.2f} @ {c:.1f} (registered 74.21 @ 54.2)"); assert abs(a - 74.21) < 0.01 and abs(c - 54.2) < 0.06
a, c = acc_cost(routes(load("ret_grpo_a1"), load("qa_grpo_a1"), 0.95, 0.55, 0.65), SIZE, CSS)
print(f"check SFT(Label) + GRPO(Reward) at 0.95/0.55/0.65: {a:.2f} @ {c:.1f} (registered 76.23 @ 80.5)"); assert abs(a - 76.23) < 0.01 and abs(c - 80.5) < 0.06

# ---- router tokens per call, held-out test, for both router prompts ----
data = json.load(open(DATA))
def store(p):
    d = {}
    for line in open(p):
        r = json.loads(line); d[r["k"]] = r["v"]
    return d
retr = {"W": store(f"{B}/retr_weak.jsonl"), "S": store(f"{B}/retr_strong.jsonl")}; qa_w = store(f"{B}/qa_weak.jsonl")
users = {}
for line in open(ROWS):
    r = json.loads(line)
    if r["split"] != "test": continue
    i = r["idx"]; inst = data[i]; pool = R.trim_pool(inst)
    sel_w = R.parse_selection(retr["W"][str(i)], len(pool))
    u = {"ret": RP.INSTR_RET2.format(q=inst["question"], n_sel=len(sel_w), selections=RP.format_selections(sel_w, pool))}
    for rc, sfx in (("W", "weak"), ("S", "strong")):
        sel = R.parse_selection(retr[rc][str(i)], len(pool))
        u[rc] = RP.INSTR_QA1.format(q=inst["question"], evidence=RP.format_evidence(R.build_block(inst, sel)), weak_answer=str(qa_w[f"{i}|{sfx}"]))
    users[i] = u
assert set(users) == {g["idx"] for g in test}
tok = AutoTokenizer.from_pretrained(MODEL)
def count():                                             # input as assembled + 1 output token per call
    return {i: {k: RP.assemble(tok, v).shape[1] + 1 for k, v in u.items()} for i, u in users.items()}
NTOK = {"sft": count()}
router_prompts_objective.activate()                      # the reward router prompt
NTOK["reward"] = count()
for k, d in NTOK.items():
    print(f"router tokens per call, {k} router prompt: retrieval {sum(v['ret'] for v in d.values()) / len(d):.0f}, answering after weak retrieval {sum(v['W'] for v in d.values()) / len(d):.0f}, after strong retrieval {sum(v['S'] for v in d.values()) / len(d):.0f}")

# ---- every router at the 0.5 threshold ----
print("TABLE | accuracy @ token price cost / FLOP cost, both with router, % of always strong | held-out test, 0.5 threshold at both stages")
GROUP = {}
for name, rf, qf, prompt, grp in RECIPES:
    if not (os.path.exists(f"{TS}/{rf}.jsonl") and os.path.exists(f"{TS}/{qf}.jsonl")):
        print(f"TABLE | {name} | no stored held-out scores"); continue
    rt = routes(load(rf), load(qf), 0.5, 0.5, 0.5); n = len(test)
    acc, f = acc_cost(rt, SIZE, CSS); _, p = acc_cost(rt, PRICED, CSP)
    rtok = sum(NTOK[prompt][i]["ret"] + NTOK[prompt][i]["W" if r < 2 else "S"] for i, r in rt.items()) / n
    rf_pct = 100 * PARAMS_B["router"] * rtok / 192.0 / CSS; rp_pct = 100 * PARAMS_B["router"] * rtok / 192.0 * FP["router"] / CSP
    share = [100 * sum(1 for r in rt.values() if r == k) / n for k in range(4)]
    print(f"TABLE | {name} | {acc:.2f} @ {p + rp_pct:.1f} / {f + rf_pct:.1f} | without router {p:.1f} / {f:.1f} | router {rp_pct:.1f} / {rf_pct:.1f} ({rtok:.0f} tokens)"
          f" | routes %: weak→weak {share[0]:.1f}, weak→strong {share[1]:.1f}, strong→weak {share[2]:.1f}, strong→strong {share[3]:.1f}")
    if grp: GROUP.setdefault(grp, []).append((acc, p + rp_pct, f + rf_pct))
for grp, v in GROUP.items():
    m = [sum(x[k] for x in v) / len(v) for k in range(3)]
    print(f"MEAN | {grp} | {len(v)} seed(s) | {m[0]:.2f} @ {m[1]:.1f} / {m[2]:.1f}")
