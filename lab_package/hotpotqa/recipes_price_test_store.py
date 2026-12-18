#!/usr/bin/env python3
# recipes_price_test_store.py -- v1.0 DRAFT 2026-12-18 (for Jonathan's line-by-line validation)
# STORE pass over the HELD-OUT TEST for the two label-started recipes trained with the PRICE (18 Dec):
#   reward     = SFT (label) + Reward        (reward_train_ret_price_s17, reward_train_qa_price_s17)
#   grpo_warm  = SFT(Label) + GRPO(Reward)   (grpo_ret_qa_a1_price_s17)
# Same construction as grpo_price_test_store.py (itself the store reviewed 28 Oct): it writes per-question router
# probabilities ONLY and never reads an outcome. Router prompt: the SFT router prompt (both recipes were trained with it).
# One held-out read per trained router: refuses if an output file exists.
# ACCEPTANCE GATE before any held-out question is scored (declared 18 Dec):
#   grpo_warm: gate v2 -- repeat the trainer's final evaluation on all 1,110 validation questions and reproduce the
#              manifest (mean probability of weak retrieval within 0.002, mean route cost within 1.5 units).
#   reward:    the reward trainers saved their validation scores in evaluation mode (a clean reference), so each router
#              must reproduce its own val_scores.jsonl on every saved row: mean|d| < 0.01, max|d| < 0.05, and at most
#              2 decisions differing at 0.50 (fp16 reload noise on a question at the threshold).
# Usage (lab, slr-env, from the helper directory, GPU ~10 min):  python3 recipes_price_test_store.py reward|grpo_warm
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
OUT  = os.path.join(GRID, "test_scores")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
RECIPE = sys.argv[1] if len(sys.argv) > 1 else ""
CFG = {"reward":    {"ret": os.path.join(GRID, "reward_train_ret_price_s17", "best_adapter"),
                     "qa":  os.path.join(GRID, "reward_train_qa_price_s17", "best_adapter"), "name": "reward_price_s17"},
       "grpo_warm": {"ret": os.path.join(GRID, "grpo_ret_qa_a1_price_s17", "ret_best_adapter"),
                     "qa":  os.path.join(GRID, "grpo_ret_qa_a1_price_s17", "qa_best_adapter"), "name": "grpo_a1_price_s17"}}
assert RECIPE in CFG, "say reward or grpo_warm"
C = CFG[RECIPE]; F_RET, F_QA = f"ret_{C['name']}.jsonl", f"qa_{C['name']}.jsonl"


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
        if RECIPE == "grpo_warm":
            A1 = os.path.dirname(C["ret"])
            man = json.load(open(os.path.join(A1, "manifest.json"))); fin = man["final_fullval"]; f = man["cost_by_price"]["factors"]
            rw, rs, qw, qs = 77 * f["ret_weak"], 814 * f["ret_strong"], 3 * f["qa_weak"], 115 * f["qa_strong"]
            PATH = {("W", "W"): rw + qw, ("W", "S"): rw + qw + qs, ("S", "W"): rw + rs + qw, ("S", "S"): rs + qs}   # as trainer v1.8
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
            for stage, model, sub in (("ret", ret_model, "reward_train_ret_price_s17"), ("qa", qa_model, "reward_train_qa_price_s17")):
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
    print(f"wrote test_scores/{F_RET} and {F_QA} -- scores only, no outcomes touched")


if __name__ == "__main__":
    main()
