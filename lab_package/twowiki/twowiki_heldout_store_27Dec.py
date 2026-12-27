#!/usr/bin/env python3
# twowiki_heldout_store_27Dec.py -- v1.0 DRAFT 2026-12-27 (for Jonathan's line-by-line validation)
# STORE pass over the 2Wiki HELD-OUT TEST (600 questions, "test600") for the routers not yet read. It writes per-question
# router probabilities (and the number of tokens of each router call) ONLY and never reads an outcome. One held-out read per
# trained router: it refuses if an output file exists.
# It is built from two scripts that were run before, and nothing else:
#   - hotpotqa/heldout_store_26Dec.py (sha fda0cfcb9d4a, run 26 Dec): the table of routers, the two gates, the "dry" word;
#   - twowiki/twowiki_pair_test_store.py (run 12 Nov): how the 2Wiki rows are built (data, stored model outputs, full pool).
# Differences from the HotpotQA store of 26 Dec:
#   1. data and stored outputs: 2Wiki test600 for the held-out questions, the staged train + validation grid for the gate;
#      the full passage pool (SLR_POOL_K = 110), as in the 2Wiki trainers;
#   2. the routers (table CFG) and the folder of the output files;
#   3. each output row also holds "ntok", the number of tokens of that router call (for the router's own cost);
#   4. validation has 400 questions here (HotpotQA: 1,110).
# ACCEPTANCE GATE before any held-out question is scored (same two gates as 26 Dec):
#   GRPO routers (kind "grpo"): repeat the trainer's final evaluation on all 400 validation questions and reproduce the
#              manifest (mean probability of weak retrieval within 0.002, mean route cost within 1.5 units).
#   SFT (label) + Reward (kind "reward"): each router must reproduce its own val_scores.jsonl on every saved row:
#              mean|d| < 0.01, max|d| < 0.05, and at most 2 decisions differing at 0.50.
# Usage (lab, slr-env; GPU about 5 minutes each):  python3 twowiki_heldout_store_27Dec.py <router> [dry]
import os, sys, json

os.environ["SLR_POOL_K"] = "110"                                     # as the 2Wiki trainers
os.environ.setdefault("SLR_SHUFFLE", "off")
LAB_PKG = "/mnt/hdd/jonathan/slr/stage-level-routing/lab_package"    # the folder the 2Wiki trainers ran from
sys.path.insert(0, LAB_PKG)
import torch
import run_labels4 as R
import router_prompts as RP
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

S5 = "/mnt/hdd/jonathan/runs/twowiki"
GRID = os.path.join(S5, "grpo_grid")                                 # staged train + validation (gate only)
CELLS = os.path.join(S5, "labels6000_merged", "test600")             # the held-out test: data and stored model outputs
DATA_2W = os.path.join(CELLS, "tts_test_2wiki_adapted.json")
OUT = os.path.join(S5, "test600_scores_27Dec")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RECIPE = sys.argv[1] if len(sys.argv) > 1 else ""
DRY = len(sys.argv) > 2 and sys.argv[2] == "dry"
# router -> kind (which gate), run folder(s), router prompt it was trained with, name of its two output files
CFG = {}
for _s in (17, 18, 19):      # GRPO (Reward), fresh adapter, trained with the Together AI prices (26 Dec)
    CFG[f"grpo_together_s{_s}"] = {"kind": "grpo", "dir": f"grpo_2w_a1_fresh_ep6_objective_together_s{_s}", "prompt": "reward",
                                   "name": f"grpo_fresh_objective_together_s{_s}"}
for _s in (18, 19):          # GRPO (Reward), fresh adapter, trained with the FLOP cost (10 Nov; seed 17 was read on 10 Nov)
    CFG[f"grpo_flop_s{_s}"] = {"kind": "grpo", "dir": f"grpo_2w_a1_fresh_ep6_objective_s{_s}", "prompt": "reward",
                               "name": f"grpo_fresh_objective_flop_s{_s}"}
CFG["grpo_warm_together_s17"] = {"kind": "grpo", "dir": "grpo_2w_warm_sft_ep3_standard_together_s17", "prompt": "sft", "name": "grpo_warm_sft_together_s17"}
CFG["reward_together_s17"] = {"kind": "reward", "dir_ret": "reward_2w_ret_together_s17", "dir_qa": "reward_2w_qa_together_s17",
                              "prompt": "sft", "name": "reward_together_s17"}
assert RECIPE in CFG, "say one of: " + ", ".join(CFG)
C = CFG[RECIPE]; F_RET, F_QA = f"ret_{C['name']}.jsonl", f"qa_{C['name']}.jsonl"
if C["kind"] == "grpo":
    C["ret"] = os.path.join(S5, C["dir"], "ret_best_adapter"); C["qa"] = os.path.join(S5, C["dir"], "qa_best_adapter")
else:
    C["ret"] = os.path.join(S5, C["dir_ret"], "best_adapter"); C["qa"] = os.path.join(S5, C["dir_qa"], "best_adapter")
if C["prompt"] == "reward":
    import router_prompts_objective
    router_prompts_objective.activate()      # patches the router prompt template, as the trainer does with --prompts objective
    print("reward router prompt ACTIVE:", router_prompts_objective.OBJECTIVE_TEMPLATE, flush=True)


def load_store(path):
    d = {}
    for line in open(path):
        r = json.loads(line); d[r["k"]] = r["v"]
    return d


def builders(data, folder):
    """The two prompt builders for one set of questions (held-out test, or train + validation)."""
    retr = {"W": load_store(os.path.join(folder, "retr_weak.jsonl")), "S": load_store(os.path.join(folder, "retr_strong.jsonl"))}
    qa_w = load_store(os.path.join(folder, "qa_weak.jsonl"))

    def ret_user(i):
        inst = data[i]; pool = R.trim_pool(inst)                     # as the trainers; at SLR_POOL_K = 110 this is the full pool
        sel_w = R.parse_selection(retr["W"][str(i)], len(pool))
        return RP.INSTR_RET2.format(q=inst["question"], n_sel=len(sel_w), selections=RP.format_selections(sel_w, pool))

    def qa_user(i, rc):
        inst = data[i]; pool = R.trim_pool(inst)
        sel = R.parse_selection(retr[rc][str(i)], len(pool))
        return RP.INSTR_QA1.format(q=inst["question"], evidence=RP.format_evidence(R.build_block(inst, sel)),
                                   weak_answer=str(qa_w[f"{i}|{'weak' if rc == 'W' else 'strong'}"]))
    return ret_user, qa_user


def main():
    os.makedirs(OUT, exist_ok=True) if not DRY else None
    for _f in (F_RET, F_QA):
        if os.path.exists(os.path.join(OUT, _f)):
            sys.exit(f"REFUSING: {_f} exists -- the held-out test was already scored for this router")
    data = json.load(open(DATA_2W)); assert len(data) == 600, len(data)
    ret_user, qa_user = builders(data, CELLS); test = list(range(600))
    vdata = json.load(open(os.path.join(GRID, "tts_2wiki_trainval.json")))
    vret_user, vqa_user = builders(vdata, GRID)
    val = [r["idx"] for r in map(json.loads, open(os.path.join(GRID, "ret_labels", "ret_labels.jsonl"))) if r["split"] == "val"]
    print(f"router {RECIPE} | held-out rows: {len(test)} (expect 600) | validation rows: {len(val)} (expect 400)")
    assert len(val) == 400

    for _p in (C["ret"], C["qa"]):
        assert os.path.isdir(_p), f"no trained router at {_p}"
    if DRY:      # no model, no GPU, nothing written
        if C["kind"] == "grpo":
            man = json.load(open(os.path.join(S5, C["dir"], "manifest.json")))
            print(f"DRY {RECIPE}: seed {man.get('seed')} | prompts {man.get('prompts')} | epochs {man.get('epochs')} | final evaluation {json.dumps(man['final_fullval'])}"
                  f" | price factors {json.dumps((man.get('cost_by_price') or {}).get('factors'))}")
        else:
            for _d in (C["dir_ret"], C["dir_qa"]):
                print(f"DRY {RECIPE}: {_d} | saved validation rows {sum(1 for _ in open(os.path.join(S5, _d, 'val_scores.jsonl')))}")
        print(f"DRY {RECIPE}: prompt lengths in characters, first held-out question: retrieval {len(ret_user(0))}, answering after weak {len(qa_user(0, 'W'))}, after strong {len(qa_user(0, 'S'))}"
              f" | first validation question: retrieval {len(vret_user(val[0]))} | output files {F_RET}, {F_QA}: not existing | dry run done, nothing written")
        return
    tok = AutoTokenizer.from_pretrained(MODEL)
    idW, idS = RP.letter_ids(tok)

    def load_router(path):
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
        return PeftModel.from_pretrained(base, path).eval()

    def pW(model, user):         # probability of "weak", and the number of tokens of the call
        ids = RP.assemble(tok, user).to("cuda")
        out = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
        return float(torch.softmax(torch.stack([out[idW], out[idS]]), 0)[0]), int(ids.shape[1])

    ret_model, qa_model = load_router(C["ret"]), load_router(C["qa"])
    with torch.no_grad():
        if C["kind"] == "grpo":
            man = json.load(open(os.path.join(S5, C["dir"], "manifest.json"))); fin = man["final_fullval"]
            f = man["cost_by_price"]["factors"] if man.get("cost_by_price") else {"ret_weak": 1.0, "ret_strong": 1.0, "qa_weak": 1.0, "qa_strong": 1.0}   # FLOP: no factors
            rw, rs, qw, qs = 77 * f["ret_weak"], 814 * f["ret_strong"], 3 * f["qa_weak"], 115 * f["qa_strong"]
            PATH = {("W", "W"): rw + qw, ("W", "S"): rw + qw + qs, ("S", "W"): rw + rs + qw, ("S", "S"): rs + qs}   # as trainer v1.8 (HotpotQA's stage costs, registered 9 Nov)
            tot_pw = tot_cost = 0.0
            for i in val:
                p, _ = pW(ret_model, vret_user(i)); rc = "W" if p > 0.5 else "S"      # the trainer's rule in evaluate()
                qc = "W" if pW(qa_model, vqa_user(i, rc))[0] > 0.5 else "S"
                tot_pw += p; tot_cost += PATH[(rc, qc)]
            mp, mc = tot_pw / len(val), tot_cost / len(val)
            print(f"GATE v2: mean probability of weak retrieval {mp:.4f} (manifest {fin['mean_ret_pW']}) | mean route cost {mc:.1f} (manifest {fin['val_mean_cost']})")
            assert abs(mp - fin["mean_ret_pW"]) < 0.002 and abs(mc - fin["val_mean_cost"]) < 1.5, \
                "GATE v2 FAILED -- the trainer's final evaluation is not reproduced; TEST NOT SCORED"
        else:
            for stage, model, sub in (("ret", ret_model, C["dir_ret"]), ("qa", qa_model, C["dir_qa"])):
                ref = [json.loads(l) for l in open(os.path.join(S5, sub, "val_scores.jsonl"))]
                d = []; flips = 0
                for r in ref:
                    p, _ = pW(model, vret_user(r["idx"]) if stage == "ret" else vqa_user(r["idx"], r["ret_choice"]))
                    d.append(abs(p - r["pW"])); flips += ((p > 0.5) != (r["pW"] > 0.5))
                print(f"GATE ({stage} router): {len(d)} saved validation rows | mean|d|={sum(d)/len(d):.5f} max|d|={max(d):.5f} decisions differing at 0.50={flips}")
                assert len(d) >= 400 and sum(d) / len(d) < 0.01 and max(d) < 0.05 and flips <= 2, \
                    "GATE FAILED -- the trainer's validation scores are not reproduced; TEST NOT SCORED"
        with open(os.path.join(OUT, F_RET), "w") as fr, open(os.path.join(OUT, F_QA), "w") as fq:
            for k, i in enumerate(test):
                p, n = pW(ret_model, ret_user(i))
                fr.write(json.dumps({"idx": i, "pW": round(p, 6), "ntok": n}) + "\n")
                for rc in ("W", "S"):
                    p, n = pW(qa_model, qa_user(i, rc))
                    fq.write(json.dumps({"idx": i, "ret_choice": rc, "pW": round(p, 6), "ntok": n}) + "\n")
                if (k + 1) % 200 == 0:
                    print(f"  {k+1}/{len(test)}", flush=True)
    print(f"wrote test600_scores_27Dec/{F_RET} and {F_QA} -- scores only, no outcomes touched")


if __name__ == "__main__":
    main()
