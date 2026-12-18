#!/usr/bin/env python3
# grpo_router_cost_18Dec.py — v1.0 DRAFT 2026-12-18 (for Jonathan's line-by-line validation)
# READ-ONLY measurement of the router's own cost on HotpotQA, VALIDATION questions only. No model is loaded, no GPU,
# no held-out data: only the router's tokenizer, to count the tokens of the two router calls of every question
# (one at retrieval, one at answering on the retrieval choice taken), built exactly as the trainer builds them
# (trainer v1.8 build_rows + router_prompts.assemble, reward router prompt).
# Routes: from the scores each run saved, at the 0.5 threshold (as grpo_price_val_readout_18Dec.py v1.2; good to ~0.3 points).
# Cost of the router, in the same units as the stored stage costs (cost proportional to parameters x tokens; the stored
# costs are AgentTTS Table 5 prices = parameters x tokens / 192 - 2, and the router is counted WITHOUT the "- 2"):
#   by FLOP : 1.5 x tokens / 192
#   by price: the same x (0.10 / 1.5) / (0.90 / 72), i.e. relative to the strong retrieval model as in trainer v1.8
# NOTE printed with the result: the stage costs use AgentTTS's fixed token counts per call, the router's tokens are measured.
# USAGE (slr-env python): grpo_router_cost_18Dec.py <helper directory> <run folder> [<run folder> ...]
import sys, os, json, hashlib

HELP = sys.argv[1]; sys.path.insert(0, HELP)
TRAINER = os.path.join(HELP, "grpo_trainer_v18_price.py")
assert hashlib.sha256(open(TRAINER, "rb").read()).hexdigest()[:12] == "d048e94661d8", "trainer v1.8 in the helper directory is not the registered file"
import grpo_trainer_v18_price as T
import router_prompts_objective
router_prompts_objective.activate()                       # the reward router prompt, as both runs were trained
from transformers import AutoTokenizer

PARAMS_B = {"ret_weak": 7.0, "ret_strong": 72.0, "qa_weak": 3.0, "qa_strong": 70.0, "router": 1.5}
PRICE = {"ret_weak": 0.20, "ret_strong": 0.90, "qa_weak": 0.10, "qa_strong": 0.90, "router": 0.10}   # USD per million tokens
tc = T.COST_CONSTANTS
ref = PRICE["ret_strong"] / PARAMS_B["ret_strong"]
F1 = {k: 1.0 for k in PRICE}; FP = {k: (PRICE[k] / PARAMS_B[k]) / ref for k in PRICE}


def route_costs(f):
    rw, rs = tc["COST_RET_W"] * f["ret_weak"], tc["COST_RET_S"] * f["ret_strong"]
    css = rs + tc["COST_QA_S_GIVEN_S"] * f["qa_strong"]
    return {"WW": rw + tc["COST_QA_W_GIVEN_W"] * f["qa_weak"],
            "WS": rw + tc["COST_QA_W_GIVEN_W"] * f["qa_weak"] + tc["COST_QA_S_GIVEN_W"] * f["qa_strong"],
            "SW": rw + rs + tc["COST_QA_W_GIVEN_S"] * f["qa_weak"], "SS": css}, css


SIZE, CSS_SIZE = route_costs(F1); PRICED, CSS_PRICE = route_costs(FP)
tok = AutoTokenizer.from_pretrained(T.MODEL)
val = T.build_rows(json.load(open(T.DATA)))["val"]
ntok = {}                                                # tokens of each router call: input as assembled + 1 output token
for r in val:
    ntok[r["idx"]] = {"ret": T.RP.assemble(tok, r["ret_user"]).shape[1] + 1,
                      "W": T.RP.assemble(tok, r["qa_user"]["W"]).shape[1] + 1,
                      "S": T.RP.assemble(tok, r["qa_user"]["S"]).shape[1] + 1}
n = len(val); m = lambda k: sum(v[k] for v in ntok.values()) / n
print(f"validation questions {n} | mean tokens per router call: retrieval {m('ret'):.0f}, answering after weak retrieval {m('W'):.0f}, after strong retrieval {m('S'):.0f}"
      f" | longest call {max(max(v.values()) for v in ntok.values())} (cap {T.RP.MAXLEN})")

for d in sys.argv[2:]:
    fin = json.load(open(os.path.join(d, "manifest.json")))["final_fullval"]
    ret = {}
    for line in open(os.path.join(d, "ret_val_scores.jsonl")):
        x = json.loads(line); ret[x["idx"]] = "W" if x["pW"] > 0.5 else "S"
    qa = {}
    for line in open(os.path.join(d, "qa_val_scores.jsonl")):
        x = json.loads(line); qa[(x["idx"], x["ret_choice"])] = "W" if x["pW"] > 0.5 else "S"
    assert set(ret) == set(ntok), "the saved scores and the validation rows are not the same questions"
    flop = sum(SIZE[ret[i] + qa[(i, ret[i])]] for i in ret) / n
    price = sum(PRICED[ret[i] + qa[(i, ret[i])]] for i in ret) / n
    rtok = sum(ntok[i]["ret"] + ntok[i][ret[i]] for i in ret) / n          # two router calls per question
    r_flop = PARAMS_B["router"] * rtok / 192.0; r_price = r_flop * FP["router"]
    pf, pp = 100 * flop / CSS_SIZE, 100 * price / CSS_PRICE
    pfr, ppr = 100 * (flop + r_flop) / CSS_SIZE, 100 * (price + r_price) / CSS_PRICE
    print(f"RUN {os.path.basename(d.rstrip('/'))} | lenient accuracy {100 * fin['val_lenient_acc']:.2f} % | router tokens per question {rtok:.0f}"
          f" | FLOP cost: without router {pf:.1f}, router {pfr - pf:.1f}, with router {pfr:.1f}"
          f" | price: without router {pp:.1f}, router {ppr - pp:.1f}, with router {ppr:.1f} (% of always strong)")
print("NOTE: stage costs use AgentTTS's fixed token counts per call (about 2,176 per retrieval call, 320 per answering call); the router's tokens are measured.")
