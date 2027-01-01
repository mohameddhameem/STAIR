#!/usr/bin/env python3
# heldout_store_ablation.py -- v1.0 DRAFT 2027-01-01 (for Jonathan's line-by-line validation)
# STORE pass over the HotpotQA HELD-OUT TEST (1,481 questions) for the routers of the cost-weight ablation. Scores only; no outcome is read.
# It is heldout_store_27Dec.py (prepared 27 Dec; its parent heldout_store_26Dec.py ran 26 Dec) with THREE changes and nothing else:
#   1. the table of routers: the routers of the cost-weight ablation of 1 Jan 2027, named on the command line as
#        <recipe>_w<weight>_s<seed>   recipe = grpo | sftgrpo | reward ; weight = 010 | 030 | 050 ; for example sftgrpo_w030_s17
#      (folders ablation_w030_sftgrpo_s17, and for "reward" ablation_w030_reward_ret_s17 and ablation_w030_reward_qa_s17);
#   2. the gate of the GRPO routers: the route strong retrieval -> strong answer is charged with its two weak attempts when the
#      run's manifest says so ("charge_weak_attempts": true), as trainer v1.9 does, so that the manifest's mean route cost is reproduced;
#   3. the folder of the output files, so that the files of the earlier reads are not touched.
# Everything below this block is the parent file, unchanged except the lines marked "# ablation".
# heldout_store_27Dec.py -- v1.1 DRAFT 2026-12-27 (for Jonathan's line-by-line validation)
# v1.1 = heldout_store_26Dec.py v1.0 (sha fda0cfcb9d4a, run 26 Dec) with ONE change: two routers added to the table CFG,
#   SFT(Label) + GRPO(Reward) with the Together AI prices, seeds 18 and 19 (trained 26 Dec). Everything else is v1.0:
# STORE pass over the HotpotQA HELD-OUT TEST (1,481 questions) for the routers not yet read. It writes per-question router
# probabilities ONLY and never reads an outcome. One held-out read per trained router: it refuses if an output file exists.
# This file is recipes_price_test_store.py (sha e56975b28d6c, run 18 Dec) with FIVE changes and nothing else:
#   1. the routers (table CFG): the six trained with the Together AI prices and the two GRPO (Reward) seeds trained with the
#      FLOP cost that were never read;
#   2. GRPO (Reward) routers were trained with the REWARD router prompt, so it is switched on for them (as in
#      grpo_price_test_store.py); the two label-started recipes keep the SFT router prompt;
#   3. gate v2 also works for a router trained with the FLOP cost (its manifest has no price factors: every factor is 1);
#   4. the folder names in the gate of SFT (label) + Reward come from the table CFG;
#   5. a second word "dry": everything up to loading the model (folders, manifests, output files, one prompt of each kind),
#      then stop. No GPU, nothing written.
# ACCEPTANCE GATE before any held-out question is scored (as declared 18 Dec):
#   GRPO routers (kind "grpo"): gate v2 -- repeat the trainer's final evaluation on all 1,110 validation questions and
#              reproduce the manifest (mean probability of weak retrieval within 0.002, mean route cost within 1.5 units).
#   SFT (label) + Reward (kind "reward"): each router must reproduce its own val_scores.jsonl on every saved row:
#              mean|d| < 0.01, max|d| < 0.05, and at most 2 decisions differing at 0.50.
# Usage (lab, slr-env, from the helper directory; GPU about 10 min each):  python3 heldout_store_27Dec.py <router> [dry]
import os, sys, json

os.environ.setdefault("SLR_POOL_K", "100")
os.environ.setdefault("SLR_SHUFFLE", "off")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import run_labels4 as R
import router_prompts as RP
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

DATA = "/mnt/hdd/jonathan/data/tts_test.json"
GRID = "/mnt/hdd/jonathan/runs/config_b"
ROWS = os.path.join(GRID, "ret_labels", "ret_labels.jsonl")      # rows + splits only
OUT  = os.path.join(GRID, "test_scores_ablation")   # ablation
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RECIPE = sys.argv[1] if len(sys.argv) > 1 else ""
DRY = len(sys.argv) > 2 and sys.argv[2] == "dry"
# router -> kind (which gate), run folder(s), router prompt it was trained with, name of its two output files
CFG = {}                                                               # ablation: built from the name on the command line
import re as _re
_m = _re.fullmatch(r"(grpo|sftgrpo|reward)_w(010|030|050)_s(\d+)", RECIPE)  # ablation
if _m:                                                                 # ablation
    _rec, _w, _s = _m.groups()
    if _rec == "reward":
        CFG[RECIPE] = {"kind": "reward", "dir_ret": f"ablation_w{_w}_reward_ret_s{_s}", "dir_qa": f"ablation_w{_w}_reward_qa_s{_s}", "prompt": "sft", "name": RECIPE}
    else:                                                              # grpo = GRPO (Reward), objective prompt; sftgrpo = SFT(Label) + GRPO(Reward), SFT router prompt
        CFG[RECIPE] = {"kind": "grpo", "dir": f"ablation_w{_w}_{_rec}_s{_s}", "prompt": "reward" if _rec == "grpo" else "sft", "name": RECIPE}
assert RECIPE in CFG, "say <recipe>_w<weight>_s<seed>, for example sftgrpo_w030_s17 (recipe grpo, sftgrpo or reward; weight 010, 030 or 050)"   # ablation
C = CFG[RECIPE]; F_RET, F_QA = f"ret_{C['name']}.jsonl", f"qa_{C['name']}.jsonl"
if C["kind"] == "grpo":
    C["ret"] = os.path.join(GRID, C["dir"], "ret_best_adapter"); C["qa"] = os.path.join(GRID, C["dir"], "qa_best_adapter")
else:
    C["ret"] = os.path.join(GRID, C["dir_ret"], "best_adapter"); C["qa"] = os.path.join(GRID, C["dir_qa"], "best_adapter")
if C["prompt"] == "reward":
    import router_prompts_objective
    router_prompts_objective.activate()      # patches the router prompt template, as the trainer does with --prompts objective
    print("reward router prompt ACTIVE:", router_prompts_objective.OBJECTIVE_TEMPLATE, flush=True)


def load_store(path):
    d = {}
    for line in open(path):
        r = json.loads(line); d[r["k"]] = r["v"]
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    for _f in (F_RET, F_QA):
        if os.path.exists(os.path.join(OUT, _f)):
            sys.exit(f"REFUSING: {_f} exists -- the held-out test was already scored for this router")
    data = json.load(open(DATA))
    retr = {"W": load_store(os.path.join(GRID, "retr_weak.jsonl")),
            "S": load_store(os.path.join(GRID, "retr_strong.jsonl"))}
    qa_w = load_store(os.path.join(GRID, "qa_weak.jsonl"))

    def ret_user(i):
        inst = data[i]; pool = R.trim_pool(inst)
        sel_w = R.parse_selection(retr["W"][str(i)], len(pool))
        return RP.INSTR_RET2.format(q=inst["question"], n_sel=len(sel_w), selections=RP.format_selections(sel_w, pool))

    def qa_user(i, rc):
        inst = data[i]; pool = R.trim_pool(inst)
        sel = R.parse_selection(retr[rc][str(i)], len(pool))
        return RP.INSTR_QA1.format(q=inst["question"], evidence=RP.format_evidence(R.build_block(inst, sel)),
                                   weak_answer=str(qa_w[f"{i}|{'weak' if rc == 'W' else 'strong'}"]))

    split = {}
    for rline in open(ROWS):
        r = json.loads(rline); split[r["idx"]] = r["split"]
    test = [i for i, s in split.items() if s == "test"]; val = [i for i, s in split.items() if s == "val"]
    print(f"recipe {RECIPE} | test rows: {len(test)} (expect 1,481) | validation rows: {len(val)} (expect 1,110)")
    assert len(test) == 1481 and len(val) == 1110

    for _p in (C["ret"], C["qa"]):
        assert os.path.isdir(_p), f"no trained router at {_p}"
    if DRY:      # no model, no GPU, nothing written
        if C["kind"] == "grpo":
            man = json.load(open(os.path.join(GRID, C["dir"], "manifest.json")))
            print(f"DRY {RECIPE}: seed {man.get('seed')} | prompts {man.get('prompts')} | epochs {man.get('epochs')} | final evaluation {json.dumps(man['final_fullval'])}"
                  f" | price factors {json.dumps((man.get('cost_by_price') or {}).get('factors'))}")
        else:
            for _d in (C["dir_ret"], C["dir_qa"]):
                man = json.load(open(os.path.join(GRID, _d, "manifest.json")))
                print(f"DRY {RECIPE}: {_d} | seed {man.get('seed')} | saved validation rows {sum(1 for _ in open(os.path.join(GRID, _d, 'val_scores.jsonl')))}")
        print(f"DRY {RECIPE}: prompt lengths in characters, first held-out question: retrieval {len(ret_user(test[0]))}, answering after weak {len(qa_user(test[0], 'W'))}, after strong {len(qa_user(test[0], 'S'))}"
              f" | output files {F_RET}, {F_QA}: not existing | dry run done, nothing written")
        return
    tok = AutoTokenizer.from_pretrained(MODEL)
    idW, idS = RP.letter_ids(tok)

    def load_router(path):
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
        return PeftModel.from_pretrained(base, path).eval()

    def pW(model, user):
        ids = RP.assemble(tok, user).to("cuda")
        out = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
        return float(torch.softmax(torch.stack([out[idW], out[idS]]), 0)[0])

    ret_model, qa_model = load_router(C["ret"]), load_router(C["qa"])
    with torch.no_grad():
        if C["kind"] == "grpo":
            A1 = os.path.dirname(C["ret"])
            man = json.load(open(os.path.join(A1, "manifest.json"))); fin = man["final_fullval"]
            f = man["cost_by_price"]["factors"] if man.get("cost_by_price") else {"ret_weak": 1.0, "ret_strong": 1.0, "qa_weak": 1.0, "qa_strong": 1.0}   # FLOP: no factors
            rw, rs, qw, qs = 77 * f["ret_weak"], 814 * f["ret_strong"], 3 * f["qa_weak"], 115 * f["qa_strong"]
            PATH = {("W", "W"): rw + qw, ("W", "S"): rw + qw + qs, ("S", "W"): rw + rs + qw, ("S", "S"): rs + qs}   # as trainer v1.8
            if man.get("charge_weak_attempts"):                               # ablation: as trainer v1.9 with --charge-weak-attempts
                PATH[("S", "S")] = rw + rs + qw + qs
            tot_pw = tot_cost = 0.0
            for i in val:
                p = pW(ret_model, ret_user(i)); rc = "W" if p > 0.5 else "S"      # the trainer's rule in evaluate()
                qc = "W" if pW(qa_model, qa_user(i, rc)) > 0.5 else "S"
                tot_pw += p; tot_cost += PATH[(rc, qc)]
            mp, mc = tot_pw / len(val), tot_cost / len(val)
            print(f"GATE v2: mean probability of weak retrieval {mp:.4f} (manifest {fin['mean_ret_pW']}) | mean route cost {mc:.1f} (manifest {fin['val_mean_cost']})")
            assert abs(mp - fin["mean_ret_pW"]) < 0.002 and abs(mc - fin["val_mean_cost"]) < 1.5, \
                "GATE v2 FAILED -- the trainer's final evaluation is not reproduced; TEST NOT SCORED"
        else:
            for stage, model, sub in (("ret", ret_model, C["dir_ret"]), ("qa", qa_model, C["dir_qa"])):
                ref = [json.loads(l) for l in open(os.path.join(GRID, sub, "val_scores.jsonl"))]
                d = []; flips = 0
                for r in ref:
                    p = pW(model, ret_user(r["idx"]) if stage == "ret" else qa_user(r["idx"], r["ret_choice"]))
                    d.append(abs(p - r["pW"])); flips += ((p > 0.5) != (r["pW"] > 0.5))
                print(f"GATE ({stage} router): {len(d)} saved validation rows | mean|d|={sum(d)/len(d):.5f} max|d|={max(d):.5f} decisions differing at 0.50={flips}")
                assert len(d) >= 1000 and sum(d) / len(d) < 0.01 and max(d) < 0.05 and flips <= 2, \
                    "GATE FAILED -- the trainer's validation scores are not reproduced; TEST NOT SCORED"
        with open(os.path.join(OUT, F_RET), "w") as fr, open(os.path.join(OUT, F_QA), "w") as fq:
            for k, i in enumerate(test):
                fr.write(json.dumps({"idx": i, "pW": round(pW(ret_model, ret_user(i)), 6)}) + "\n")
                for rc in ("W", "S"):
                    fq.write(json.dumps({"idx": i, "ret_choice": rc, "pW": round(pW(qa_model, qa_user(i, rc)), 6)}) + "\n")
                if (k + 1) % 250 == 0:
                    print(f"  {k+1}/{len(test)}", flush=True)
    print(f"wrote test_scores_ablation/{F_RET} and {F_QA} -- scores only, no outcomes touched")   # ablation


if __name__ == "__main__":
    main()
