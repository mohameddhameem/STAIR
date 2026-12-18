#!/usr/bin/env python3
# recipes_heldout_cost_18Dec.py — v1.1 DRAFT 2026-12-18 (v1.0 + two rows: the label-started recipes trained with the price) (for Jonathan's line-by-line validation)
# READ-ONLY readout of the HotpotQA training recipes on the HELD-OUT TEST (1,481 questions). No model, no GPU.
# It reads the router probabilities stored at each recipe's own held-out read (test_scores/) and the stored outcomes
# of the four routes (router_data_standard.jsonl), and reports every recipe at ONE fixed rule, the 0.5 threshold at
# both stages (decided 18 Dec 12:08), in the reporting format of 18 Dec:
#   accuracy @ FLOP cost / price, both WITH router, as % of always strong alone.
# Cost = EVALUATION ACCOUNTING: everything that ran is counted (weak first at every stage), as in grpo_test_readout.py:
#   route costs 80 / 195 / 894 / 1,009 units by FLOP; by price each execution is weighted by (price / parameters)
#   relative to the strong retrieval model (as trainer v1.8).
# Router cost: tokens of its two calls per question (retrieval; answering on the retrieval choice taken), counted with
#   the router's tokenizer on prompts built as the held-out store builds them; 1.5 x tokens / 192 units by FLOP, x 5.3333 by price.
# NOTE: for SFT (label), SFT (label) + Reward and SFT(Label) + GRPO(Reward) the 0.5 threshold is a NEW operating point on the
#   held-out test (their earlier reads used thresholds chosen on validation). It is a fixed rule, registered before this run.
# Checks: always strong 76.77; GRPO (Reward) at 0.5 = 74.21 @ 54.2 %; SFT(Label) + GRPO(Reward) at its registered
#   thresholds 0.95 / 0.55 / 0.65 = 76.23 @ 80.5 % (FLOP, without router) — the script stops if these are not reproduced.
# USAGE (slr-env python): recipes_heldout_cost_18Dec.py <helper directory>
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
# recipe -> (retrieval scores, answering scores, router prompt)
RECIPES = [("SFT (label)", "ret_label", "qa_label", "sft"),
           ("SFT (label) + Reward", "ret_reward", "qa_reward", "sft"),
           ("SFT(Label) + GRPO(Reward)", "ret_grpo_a1", "qa_grpo_a1", "sft"),
           ("SFT (label) + Reward, trained with the price", "ret_reward_price_s17", "qa_reward_price_s17", "sft"),
           ("SFT(Label) + GRPO(Reward), trained with the price", "ret_grpo_a1_price_s17", "qa_grpo_a1_price_s17", "sft"),
           ("GRPO (Reward), trained with the FLOP cost", "ret_grpo_fresh_objective", "qa_grpo_fresh_objective", "reward"),
           ("GRPO (Reward), trained with the price", "ret_grpo_fresh_objective_price_s17", "qa_grpo_fresh_objective_price_s17", "reward")]
PARAMS_B = {"rw": 7.0, "rs": 72.0, "qw": 3.0, "qs": 70.0, "router": 1.5}
PRICE = {"rw": 0.20, "rs": 0.90, "qw": 0.10, "qs": 0.90, "router": 0.10}      # USD per million tokens (Fireworks, by model size)
UNITS = {"rw": 77, "rs": 814, "qw": 3, "qs": 115}                               # stored cost of one execution (AgentTTS Table 5)
ref = PRICE["rs"] / PARAMS_B["rs"]; FP = {k: (PRICE[k] / PARAMS_B[k]) / ref for k in PRICE}


def route_costs(f):
    """Evaluation accounting: route index 0 WW, 1 WS, 2 SW, 3 SS; every execution that ran is counted."""
    c = {k: UNITS[k] * f[k] for k in UNITS}
    return [c["rw"] + c["qw"], c["rw"] + c["qw"] + c["qs"], c["rw"] + c["rs"] + c["qw"], c["rw"] + c["rs"] + c["qw"] + c["qs"]], c["rs"] + c["qs"]


SIZE, CSS = route_costs({k: 1.0 for k in UNITS}); PRICED, CSP = route_costs(FP)
assert SIZE == [80, 195, 894, 1009] and CSS == 929
test = [g for g in map(json.loads, open(GRID)) if g["split"] == "test"]; assert len(test) == 1481
ss = 100 * sum(g["em_standard"][3] for g in test) / len(test)
print(f"held-out test n={len(test)} | always strong {ss:.2f} @ 100 / 100"); assert abs(ss - 76.77) < 0.01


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

# ---- every recipe at the 0.5 threshold ----
print("TABLE | accuracy @ FLOP cost / price, both with router, % of always strong | held-out test, 0.5 threshold at both stages")
for name, rf, qf, prompt in RECIPES:
    if not (os.path.exists(f"{TS}/{rf}.jsonl") and os.path.exists(f"{TS}/{qf}.jsonl")):
        print(f"TABLE | {name} | no stored held-out scores yet"); continue
    rt = routes(load(rf), load(qf), 0.5, 0.5, 0.5); n = len(test)
    acc, f = acc_cost(rt, SIZE, CSS); _, p = acc_cost(rt, PRICED, CSP)
    rtok = sum(NTOK[prompt][i]["ret"] + NTOK[prompt][i]["W" if r < 2 else "S"] for i, r in rt.items()) / n
    rf_pct = 100 * PARAMS_B["router"] * rtok / 192.0 / CSS; rp_pct = 100 * PARAMS_B["router"] * rtok / 192.0 * FP["router"] / CSP
    share = [100 * sum(1 for r in rt.values() if r == k) / n for k in range(4)]
    print(f"TABLE | {name} | {acc:.2f} @ {f + rf_pct:.1f} / {p + rp_pct:.1f} | without router {f:.1f} / {p:.1f} | router {rf_pct:.1f} / {rp_pct:.1f} ({rtok:.0f} tokens)"
          f" | routes %: weak→weak {share[0]:.1f}, weak→strong {share[1]:.1f}, strong→weak {share[2]:.1f}, strong→strong {share[3]:.1f}")
