#!/usr/bin/env python3
# grpo_price_test_store.py -- 2026-12-18: grpo_fresh_test_store.py (reviewed 28 Oct) with THREE changes only: the adapters
# of the router trained with the price (grpo_ret_qa_fresh_ep6_objective_price_s17), the two output file names, and a
# guard that refuses to run if an output file exists (one held-out read per trained router).
# v2 (18 Dec 12:15): the acceptance gate reproduces the trainer's final evaluation on all 1,110 validation questions
# (see GATE v2 below); both routers are loaded before the gate.
# original header -- grpo_test_store.py -- VERSION: v1.0 2026-10-21
# STORE pass of the GRPO (A1) best adapters over the SEALED TEST split:
# writes per-instance probabilities ONLY. This script never touches outcomes
# (no em_standard, no gold answers) -- it produces scores; the separate
# read-only readout applies the pre-declared frozen thresholds.
# Inputs byte-identical to training/validation (same build as the certified
# trainers). Output file names mirror the certified test_scores convention.
#
# Usage (lab, slr-env):  python3 grpo_test_store.py        (~5 min GPU)
import os, sys, json

os.environ.setdefault("SLR_POOL_K", "100")
os.environ.setdefault("SLR_SHUFFLE", "off")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import run_labels4 as R
import router_prompts as RP
import router_prompts_objective
router_prompts_objective.activate()  # trainer v1.5 parity: patches RP.SYS_CASCADE_TEMPLATE
print("objective prompt ACTIVE:", router_prompts_objective.OBJECTIVE_TEMPLATE, flush=True)
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

DATA = "/mnt/hdd/jonathan/data/tts_test.json"
GRID = "/mnt/hdd/jonathan/runs/config_b"
ROWS = os.path.join(GRID, "ret_labels", "ret_labels.jsonl")      # rows + splits only
A1   = os.path.join(GRID, "grpo_ret_qa_fresh_ep6_objective_price_s17")
OUT  = os.path.join(GRID, "test_scores")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def load_store(path):
    d = {}
    for line in open(path):
        r = json.loads(line); d[r["k"]] = r["v"]
    return d


def main():
    data = json.load(open(DATA))
    retr = {"W": load_store(os.path.join(GRID, "retr_weak.jsonl")),
            "S": load_store(os.path.join(GRID, "retr_strong.jsonl"))}
    qa_w = load_store(os.path.join(GRID, "qa_weak.jsonl"))
    rows = []
    for rline in open(ROWS):
        r = json.loads(rline)
        if r["split"] != "test":
            continue
        i = r["idx"]; inst = data[i]
        pool = R.trim_pool(inst)
        sel_w = R.parse_selection(retr["W"][str(i)], len(pool))
        ret_user = RP.INSTR_RET2.format(q=inst["question"], n_sel=len(sel_w),
                       selections=RP.format_selections(sel_w, pool))
        qa_user = {}
        for rc, sfx in (("W", "weak"), ("S", "strong")):
            sel = R.parse_selection(retr[rc][str(i)], len(pool))
            qa_user[rc] = RP.INSTR_QA1.format(q=inst["question"],
                              evidence=RP.format_evidence(R.build_block(inst, sel)),
                              weak_answer=str(qa_w[f"{i}|{sfx}"]))
        rows.append({"idx": i, "ret_user": ret_user, "qa_user": qa_user})
    print(f"test rows: {len(rows)} (expect 1,481)")

    tok = AutoTokenizer.from_pretrained(MODEL)
    idW, idS = RP.letter_ids(tok)

    def load_router(sub):
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16,
                                                    device_map="cuda")
        return PeftModel.from_pretrained(base, os.path.join(A1, sub)).eval()

    def pW(model, user):
        ids = RP.assemble(tok, user).to("cuda")
        out = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
        return float(torch.softmax(torch.stack([out[idW], out[idS]]), 0)[0])

    os.makedirs(OUT, exist_ok=True)
    for _f in ("ret_grpo_fresh_objective_price_s17.jsonl", "qa_grpo_fresh_objective_price_s17.jsonl"):
        if os.path.exists(os.path.join(OUT, _f)):
            sys.exit(f"REFUSING: {_f} exists -- the held-out test was already scored for this router")
    ret_model = load_router("ret_best_adapter")
    qa_model = load_router("qa_best_adapter")
    # ---- ACCEPTANCE GATE v2 (declared 18 Dec, after the 28 Oct gate stopped the first attempt with 1 flip in 25 rows) ----
    # The 28 Oct gate compared 25 questions with the scores the trainer SAVED. Those were written with dropout active
    # (found 18 Dec: evaluate() ends by putting the routers back in training mode), so they are a noisy reference.
    # The trainer's FINAL EVALUATION, stored in the manifest, was made in evaluation mode on all 1,110 validation
    # questions. Gate v2 repeats it here and must reproduce it: mean probability of weak retrieval within 0.002 and
    # mean route cost (training currency, by price) within 1.5 units of the manifest. No outcome is read.
    man = json.load(open(os.path.join(A1, "manifest.json"))); fin = man["final_fullval"]
    f = man["cost_by_price"]["factors"]
    rw, rs, qw, qs = 77 * f["ret_weak"], 814 * f["ret_strong"], 3 * f["qa_weak"], 115 * f["qa_strong"]
    PATH = {("W", "W"): rw + qw, ("W", "S"): rw + qw + qs, ("S", "W"): rw + rs + qw, ("S", "S"): rs + qs}   # as trainer v1.8
    ref = {}
    for line in open(os.path.join(A1, "ret_val_scores.jsonl")):
        rr = json.loads(line); ref[rr["idx"]] = rr["pW"]
    n = tot_cost = tot_pw = flips = 0; diffs = []
    with torch.no_grad():
        for rline in open(ROWS):
            r = json.loads(rline)
            if r["split"] != "val":
                continue
            i = r["idx"]; inst = data[i]
            pool = R.trim_pool(inst)
            sel_w = R.parse_selection(retr["W"][str(i)], len(pool))
            p = pW(ret_model, RP.INSTR_RET2.format(q=inst["question"], n_sel=len(sel_w),
                                                   selections=RP.format_selections(sel_w, pool)))
            rc = "W" if p > 0.5 else "S"                       # the trainer's rule in evaluate()
            sel = R.parse_selection(retr[rc][str(i)], len(pool))
            q = pW(qa_model, RP.INSTR_QA1.format(q=inst["question"],
                              evidence=RP.format_evidence(R.build_block(inst, sel)),
                              weak_answer=str(qa_w[f"{i}|{'weak' if rc == 'W' else 'strong'}"])))
            qc = "W" if q > 0.5 else "S"
            n += 1; tot_pw += p; tot_cost += PATH[(rc, qc)]
            diffs.append(abs(p - ref[i])); flips += ((p > 0.5) != (ref[i] > 0.5))
    mean_pw, mean_cost = tot_pw / n, tot_cost / n
    print(f"GATE v2: validation questions {n} | mean probability of weak retrieval {mean_pw:.4f} (manifest {fin['mean_ret_pW']}) "
          f"| mean route cost {mean_cost:.1f} (manifest {fin['val_mean_cost']}) "
          f"| against the saved scores (noisy, for information): mean|d|={sum(diffs)/n:.5f} max|d|={max(diffs):.5f} flips at 0.50={flips}")
    assert n == 1110 and abs(mean_pw - fin["mean_ret_pW"]) < 0.002 and abs(mean_cost - fin["val_mean_cost"]) < 1.5, \
        "GATE v2 FAILED -- the trainer's final evaluation is not reproduced; TEST NOT SCORED"
    with torch.no_grad(), open(os.path.join(OUT, "ret_grpo_fresh_objective_price_s17.jsonl"), "w") as f:
        for k, r in enumerate(rows):
            f.write(json.dumps({"idx": r["idx"], "pW": round(pW(ret_model, r["ret_user"]), 6)}) + "\n")
            if (k + 1) % 250 == 0:
                print(f"  ret {k+1}/{len(rows)}", flush=True)
    with torch.no_grad(), open(os.path.join(OUT, "qa_grpo_fresh_objective_price_s17.jsonl"), "w") as f:
        for k, r in enumerate(rows):
            for rc in ("W", "S"):
                f.write(json.dumps({"idx": r["idx"], "ret_choice": rc,
                                    "pW": round(pW(qa_model, r["qa_user"][rc]), 6)}) + "\n")
            if (k + 1) % 250 == 0:
                print(f"  qa {k+1}/{len(rows)}", flush=True)
    print("wrote test_scores/ret_grpo_fresh_objective_price_s17.jsonl and qa_grpo_fresh_objective_price_s17.jsonl -- scores only, no outcomes touched")


if __name__ == "__main__":
    main()
