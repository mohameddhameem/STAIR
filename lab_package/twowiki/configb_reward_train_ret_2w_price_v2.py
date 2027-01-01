# configb_reward_train_ret_2w_price.py -- 2026-12-26: the 2Wiki SFT (label) + Reward trainer of the retrieval router with the
# cost by PRICE per token in the reward. It is configb_reward_train_ret.py (HotpotQA, 16 Oct) with BOTH sets of changes that
# already exist and nothing else: the price changes of configb_reward_train_ret_price.py (18 Dec) and the lines marked # 2W of
# configb_reward_train_ret_2w.py (11 Nov). Built by a three-way merge; the two places where both sets touch the same
# lines (this header; the output folder and the refuse-if-finished guard) are marked # 2W+PRICE.
# --- header of the price version:
# configb_reward_train_ret_price.py -- 2026-12-18: configb_reward_train_ret.py (the SFT (label) + Reward trainer) with the
# cost by PRICE per token in the reward. Changes only: the price block after the stored costs are loaded, the four
# --price-* options, the default output folder, a refuse-if-finished guard, and the price fields in the manifest.
# original header follows.
# --- header of the 2W version:
# 2W COPY (2026-11-11): configb_reward_train_ret.py (the HotpotQA SFT (label) + Reward pass, run 16 Oct) byte-identical
#    except the lines marked # 2W: paths to the 2Wiki staged grid (sft_grid), pool size 110 (no-op trim), warm start from the
#    2Wiki SFT (label) adapter trained 11 Nov, default outdir, overwrite guard. Reward unchanged by decision (11 Nov 13:09):
#    R' = tokenF1 - 0.10 * C_path / C_SS with HotpotQA's path constants (token_costs.json, C_SS 929); LR 1e-5, 3 epochs,
#    accum 8, seed 17, entropy bonus 0.03, checkpoint by val mean R'. Reported 2Wiki cost stays the measured units at readout.
# reward_train_ret.py -- EXPERIMENT 2: the RETRIEVAL router trained against the
# registered reward R' = Q(tokenF1) - LAMBDA*(C/C_SS).
#
# Same exact-expectation form as the answering trainer:
#   loss = -( pi_W * R'(weak retrieval) + pi_S * R'(strong retrieval) ) - BETA*H(pi)
# A retrieval choice has no quality of its own: it earns what the answering
# stage earns downstream. DOWNSTREAM ASSUMPTION (A2, chosen 11 Oct measurement:
# A1/A2 agree in shape, and A1 would need an extra scoring pass over the train
# split): the answering stage plays reward-greedy on each branch, so
#   R'(branch) = max over answering choice a of [ tokenF1(answer) - LAMBDA*C_path(branch,a)/C_SS ]
# computed from the cached grid -- exact, no sampling.
#
# All three protections from the answering-stage ladder (11 Oct), from day one:
#   warm start  = Wednesday's retrieval adapter (raw base starts saturated)
#   entropy     = BETA*H keeps pi from freezing (gradient is prop. to pi_W*pi_S)
#   gentle rate = 1e-5 (10x below SFT: refinement, not from-scratch learning)
# Measured context (ret_reward_design.py, A2): always-W 0.5219, always-S 0.5387,
# perfect pick 0.6500; current retrieval router's alignment AUC 0.7212.
import os, sys, json, re, string, time, random, argparse, hashlib, subprocess
from collections import Counter
import torch
os.environ["SLR_POOL_K"] = "110"   # 2W: 2Wiki pools are 100-104, run untrimmed (as the 2Wiki SFT and GRPO trainers)
os.environ.setdefault("SLR_SHUFFLE", "off")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = "/mnt/hdd/jonathan/runs/twowiki/sft_grid/tts_2wiki_trainval.json"     # 2W
GRID = "/mnt/hdd/jonathan/runs/twowiki/sft_grid"                              # 2W
LABELS = "/mnt/hdd/jonathan/runs/twowiki/sft_grid/ret_labels/ret_labels.jsonl"   # 2W: rows + splits only
COSTS = "/mnt/hdd/jonathan/runs/config_b/token_costs/token_costs.json"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LR, EPOCHS, ACCUM, EVAL_EVERY, SEED = 1e-5, 3, 8, 100, 17
CURVE_EVAL_MAX = 1110
LAMBDA = 0.10
BETA = 0.03     # entropy bonus: keeps pi from saturating
WARM_START = "/mnt/hdd/jonathan/runs/twowiki/sft_2w_router5_ret/best_adapter"   # 2W: today's SFT (label) adapter

import run_labels4 as R
import router_prompts as RP
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

tc = json.load(open(COSTS))["gate_eval_constants"]

# ---- price training (18 Dec 2026): each stored cost is weighted by (price / parameters) of its model, relative to the
# strong retrieval model, exactly as GRPO trainer v1.8 does; then PATH and C_SS are built from the weighted costs as before.
# All four prices are REQUIRED on the command line (no default).
PARAMS_B = {"ret_weak": 7.0, "ret_strong": 72.0, "qa_weak": 3.0, "qa_strong": 70.0}
_pp = argparse.ArgumentParser(add_help=False)
for _k in ("ret-weak", "ret-strong", "qa-weak", "qa-strong"):
    _pp.add_argument("--price-" + _k, type=float, required=True, help="USD per million tokens of this model")
# ---- v2 (1 Jan 2027, decided by Jonathan): two options; without them this file trains exactly as the registered price trainer.
#   --lam                   the cost weight of the reward (default 0.10, the registered LAMBDA)
#   --charge-weak-attempts  the route strong retrieval -> strong answer is charged with everything that ran on it
#                           (weak retrieval + strong retrieval + weak answer + strong answer), as in the reported results
_pp.add_argument("--lam", type=float, default=LAMBDA)
_pp.add_argument("--charge-weak-attempts", action="store_true", dest="charge_weak_attempts")
_pv, _ = _pp.parse_known_args()
LAMBDA = _pv.lam                                     # v2: the cost weight used everywhere below
assert 0 < LAMBDA <= 1.0, "the cost weight must be above 0 and at most 1"
CHARGE_WEAK = _pv.charge_weak_attempts               # v2
PRICES = {"ret_weak": _pv.price_ret_weak, "ret_strong": _pv.price_ret_strong, "qa_weak": _pv.price_qa_weak, "qa_strong": _pv.price_qa_strong}
assert min(PRICES.values()) > 0, "prices must be positive"
_ref = PRICES["ret_strong"] / PARAMS_B["ret_strong"]
FACTORS = {k: (PRICES[k] / PARAMS_B[k]) / _ref for k in PRICES}
TC_SIZE = dict(tc)                                   # the stored costs, by model size
tc = {"COST_RET_W": TC_SIZE["COST_RET_W"] * FACTORS["ret_weak"], "COST_RET_S": TC_SIZE["COST_RET_S"] * FACTORS["ret_strong"],
      "COST_QA_W_GIVEN_W": TC_SIZE["COST_QA_W_GIVEN_W"] * FACTORS["qa_weak"], "COST_QA_S_GIVEN_W": TC_SIZE["COST_QA_S_GIVEN_W"] * FACTORS["qa_strong"],
      "COST_QA_W_GIVEN_S": TC_SIZE["COST_QA_W_GIVEN_S"] * FACTORS["qa_weak"], "COST_QA_S_GIVEN_S": TC_SIZE["COST_QA_S_GIVEN_S"] * FACTORS["qa_strong"]}
C_SS = tc["COST_RET_S"] + tc["COST_QA_S_GIVEN_S"]   # budget = baseline SS without router (814+115=929), registered 15 Oct
PATH = {("W", "W"): tc["COST_RET_W"] + tc["COST_QA_W_GIVEN_W"],
        ("W", "S"): tc["COST_RET_W"] + tc["COST_QA_W_GIVEN_W"] + tc["COST_QA_S_GIVEN_W"],
        ("S", "W"): tc["COST_RET_W"] + tc["COST_RET_S"] + tc["COST_QA_W_GIVEN_S"],
        ("S", "S"): C_SS}
if CHARGE_WEAK:                                      # v2: the one route whose cost changes
    PATH[("S", "S")] = tc["COST_RET_W"] + tc["COST_RET_S"] + tc["COST_QA_W_GIVEN_S"] + tc["COST_QA_S_GIVEN_S"]
PRICE_INFO = {"cost_measure": "token price (USD per million tokens)", "prices": PRICES, "params_b": PARAMS_B,
              "factors": {k: round(v, 4) for k, v in FACTORS.items()},
              "route_cost_pct_of_always_strong_by_price": {a + b: round(100 * v / C_SS, 2) for (a, b), v in PATH.items()}}
print(json.dumps({"COST_BY_PRICE": True, **PRICE_INFO, "c_ss_price_units": round(C_SS, 4),
                  "cost_weight": LAMBDA, "charge_weak_attempts": CHARGE_WEAK}), flush=True)   # v2

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def base_(s): return ''.join(c for c in s.lower() if c not in set(string.punctuation))
def norm_(s): return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', base_(s)).split())
def tokenF1(pred, golds):
    pt = norm_(pred).split(); best = 0.0
    for g in golds:
        gt = norm_(g).split()
        if not pt or not gt: continue
        common = sum((Counter(pt) & Counter(gt)).values())
        if common:
            p, r = common / len(pt), common / len(gt)
            best = max(best, 2 * p * r / (p + r))
    return best

def load_store(path):
    d = {}
    for line in open(path):
        try:
            r = json.loads(line); d[r["k"]] = r["v"]
        except Exception: pass
    return d

def build_rows(data):
    lab = [json.loads(l) for l in open(LABELS)]
    retr_w = load_store(os.path.join(GRID, "retr_weak.jsonl"))
    qa_w = load_store(os.path.join(GRID, "qa_weak.jsonl"))
    qa_s = load_store(os.path.join(GRID, "qa_strong.jsonl"))
    rows = {"train": [], "val": []}
    for r in lab:
        if r["split"] not in rows: continue
        i = r["idx"]; inst = data[i]
        pool = R.trim_pool(inst)
        # the certified retrieval-router view: question + the WEAK retriever's selections
        sel = R.parse_selection(retr_w[str(i)], len(pool))
        user = RP.INSTR_RET2.format(q=inst["question"], n_sel=len(sel),
                   selections=RP.format_selections(sel, pool))
        golds = inst["answers"]
        br = {}   # branch reward under A2: answering plays reward-greedy
        for rc, sfx in (("W", "weak"), ("S", "strong")):
            fW = tokenF1(str(qa_w[f"{i}|{sfx}"]), golds) - LAMBDA * PATH[(rc, "W")] / C_SS
            fS = tokenF1(str(qa_s[f"{i}|{sfx}"]), golds) - LAMBDA * PATH[(rc, "S")] / C_SS
            br[rc] = max(fW, fS)
        rows[r["split"]].append({"idx": i, "user": user,
                                 "rW": br["W"], "rS": br["S"],
                                 "target": r["ret_target"]})   # AUC reporting only
    return rows

def auc_of(ps, ys):
    pairs = sorted(zip(ps, ys))
    pos = [i+1 for i, (p, y) in enumerate(pairs) if y == 1]
    nP, nN = len(pos), len(pairs) - len(pos)
    return (sum(pos) - nP*(nP+1)/2) / (nP*nN) if nP and nN else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/mnt/hdd/jonathan/runs/twowiki/reward_2w_ret_together_s17")   # 2W+PRICE
    for _k in ("ret-weak", "ret-strong", "qa-weak", "qa-strong"):   # read at the top of the file; declared here so that parse_args accepts them
        ap.add_argument("--price-" + _k, type=float, required=True)
    ap.add_argument("--lam", type=float, default=0.10)                       # v2: read at the top of the file; declared here so that parse_args accepts it
    ap.add_argument("--charge-weak-attempts", action="store_true")         # v2: same
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.outdir, "manifest.json")):                        # 2W+PRICE: refuse-if-finished guard
        sys.exit(f"REFUSING: {a.outdir} holds a finished training")
    os.makedirs(a.outdir, exist_ok=True)

    chk = subprocess.run([sys.executable, os.path.join(HERE, "router_prompts.py"),
                          os.path.join(HERE, "probe_ret_coverage.py")],
                         capture_output=True, text=True)
    if chk.returncode != 0:
        print("DRIFT CHECK FAILED -- refusing to train.\n", chk.stdout, chk.stderr)
        sys.exit(1)
    print("drift check OK", flush=True)

    random.seed(SEED); torch.manual_seed(SEED)
    data = json.load(open(DATA))
    rows = build_rows(data)
    dR = [abs(r["rW"] - r["rS"]) for r in rows["train"]]
    print(f"objective=expected R' at the RETRIEVAL stage (downstream A2: reward-greedy answering)  "
          f"train={len(rows['train'])}  val={len(rows['val'])}  "
          f"mean|R'_W - R'_S|={sum(dR)/len(dR):.4f}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    idW, idS = RP.letter_ids(tok)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16,
                                                 device_map="cuda")
    model = PeftModel.from_pretrained(model, WARM_START, is_trainable=True)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR)

    def logits_WS(user):
        ids = RP.assemble(tok, user).to("cuda")
        out = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
        return out[idW], out[idS]

    curve_val = rows["val"] if len(rows["val"]) <= CURVE_EVAL_MAX \
                else random.sample(rows["val"], CURVE_EVAL_MAX)

    def evaluate(vrows):
        model.eval(); ps, ys, exp = [], [], 0.0
        with torch.no_grad():
            for r in vrows:
                zW, zS = logits_WS(r["user"])
                pW = float(torch.softmax(torch.stack([zW, zS]), 0)[0])
                ps.append(pW); ys.append(1 if r["target"] == "W" else 0)
                exp += pW * r["rW"] + (1 - pW) * r["rS"]
        model.train()
        return auc_of(ps, ys), exp / len(vrows), ps

    curve = open(os.path.join(a.outdir, "curve.jsonl"), "a")
    best_obj, step, t0 = -1e9, 0, time.time()
    order = rows["train"][:]
    for ep in range(EPOCHS):
        random.shuffle(order); opt.zero_grad()
        for k, r in enumerate(order):
            zW, zS = logits_WS(r["user"])
            pW = torch.softmax(torch.stack([zW, zS]), 0)[0]
            exp_reward = pW * r["rW"] + (1 - pW) * r["rS"]
            pS = 1 - pW
            entropy = -(pW * torch.log(pW + 1e-8) + pS * torch.log(pS + 1e-8))
            loss = -(exp_reward + BETA * entropy) / ACCUM
            if not torch.isfinite(loss):
                print(f"skipped non-finite loss (epoch {ep}, row {k})", flush=True)
                continue
            loss.backward()
            if (k+1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); opt.zero_grad(); step += 1
                if step % EVAL_EVERY == 0:
                    aucv, meanR, ps_ = evaluate(curve_val)
                    line = {"step": step, "epoch": ep, "val_meanR": round(meanR, 4),
                            "mean_pW": round(sum(ps_)/len(ps_), 4),
                            "pW_gt_half": round(sum(p > 0.5 for p in ps_)/len(ps_), 4),
                            "val_auc_vs_labels": round(aucv, 4),
                            "min": round((time.time()-t0)/60, 1)}
                    print(json.dumps(line), flush=True)
                    curve.write(json.dumps(line) + "\n"); curve.flush()
                    if meanR > best_obj:          # checkpoint by THE OBJECTIVE
                        best_obj = meanR
                        model.save_pretrained(os.path.join(a.outdir, "best_adapter"))

    model.save_pretrained(os.path.join(a.outdir, "last_adapter"))
    del model; torch.cuda.empty_cache()
    basem = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16,
                                                 device_map="cuda")
    model = PeftModel.from_pretrained(basem, os.path.join(a.outdir, "best_adapter")).eval()
    aucv, meanR, ps = evaluate(rows["val"])
    with open(os.path.join(a.outdir, "val_scores.jsonl"), "w") as f:
        for r, p in zip(rows["val"], ps):
            f.write(json.dumps({"idx": r["idx"], "pW": round(p, 6)}) + "\n")
    manifest = {"stage": "ret_reward_optimized_entropy_warmstart_clipped", "objective":
                f"maximize E[R'] + {BETA}*entropy at the retrieval stage; "
                f"R'(branch) = max over answering choice of tokenF1 - {LAMBDA}*C_path/C_SS "
                f"(downstream A2: reward-greedy answering)",
                "cost_by_price": PRICE_INFO, "charge_weak_attempts": CHARGE_WEAK,   # v2
                 "base_model": MODEL, "warm_start": WARM_START,
                "labels_file": LABELS, "labels_sha256": sha256(LABELS),
                "char_cap": RP.CHAR_CAP, "maxlen": RP.MAXLEN,
                "lr": LR, "epochs": EPOCHS, "accum": ACCUM, "seed": SEED,
                "lambda": LAMBDA, "beta": BETA, "c_ss": round(C_SS, 4),
                "curve_eval_rows": len(curve_val),
                "best_val_meanR_fullval": round(meanR, 4),
                "fullval_auc_vs_labels": round(aucv, 4)}
    json.dump(manifest, open(os.path.join(a.outdir, "manifest.json"), "w"), indent=2)
    print(json.dumps({"FINAL": True, **manifest}), flush=True)

if __name__ == "__main__":
    main()
