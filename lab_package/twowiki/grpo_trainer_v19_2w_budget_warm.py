# WARM COPY (2026-11-11) of grpo_trainer_v15_2w.py (the fresh 2Wiki GRPO trainer, run 9-10 Nov): identical except the lines
# marked # WARM. --warm sft      = SFT (label) + GRPO (Reward): start from the 2Wiki SFT (label) adapters (11 Nov), SFT router prompt
# --warm hotpotqa = HotpotQA-warmed GRPO (Reward): start from the HotpotQA champion adapters (21 Oct), objective prompt.
# Weights are loaded (PeftModel.from_pretrained, is_trainable=True) -- the from-scratch branch is refused here. Param-count guard
# must print 4,358,144 for both. Reward, costs (HotpotQA constants), G, LR, ACCUM, seed, A1 advantage, entropy bonus: unchanged.
#!/usr/bin/env python3
# =============================================================================
# grpo_trainer.py — VERSION: v1.8 2026-12-17 (v1.7 + --price-ret-weak/--price-ret-strong/--price-qa-weak/--price-qa-strong: route costs by token price instead of model size; all four or none; without them identical to v1.7)
# previous header — VERSION: v1.7 2026-11-18 (--lam: cost weight in the reward, default LAMBDA unchanged; --lam 0 = cost is a CONSTRAINT on the set at inference, not an optimisation term; per-instance over-budget guard max(0, C/C_SS - 1) added, = 0 on all four K = 1 paths; Jonathan 18 Nov 13:25) / previous: v1.1 2026-10-21 (AMENDMENT A1, approved by Jonathan)
#
# AMENDMENT A1 (21 Oct, after the registered v1.0 run FAILED the kill
# criterion — best 0.6316 vs bar 0.6892, with over-cheapening: ret P(W)
# 0.61->0.90, lenient 71.3%->64%):
#   advantage = R' - group mean   (the /std normalization is REMOVED).
#   Diagnosis: dividing by the group std erases the reward's calibrated
#   magnitudes — on the 52% of questions where all four F1 tie, a ~0.04
#   cost-only gap became a full-strength "go cheap" gradient on half the
#   dataset, overwhelming the (up to 0.45, but equally normalized) quality
#   signal. The certified expected-R' trainers push proportionally to the RAW
#   reward gap; the mean-baseline advantage restores that property while
#   keeping GRPO's sampling. Everything else is unchanged from v1.0.
#   Output dir default changed so the failed registered run stays intact.
#
# GRPO training of BOTH routers (Ret + QA1) against the registered reward,
# per the pre-registered plan amended 20 Oct. Sibling of the certified
# configb_reward_train_ret.py / _qa.py: same model loading, same prompt
# contract (router_prompts), same logits_WS extraction, same guards, same
# manifest discipline. THE ONLY STRUCTURAL CHANGE IS THE LOSS:
#
#   certified reward trainers:  loss = -( pi_W*R'_W + pi_S*R'_S ) - BETA*H
#                               (exact expectation — possible only because the
#                                grid makes both branch rewards available)
#   this trainer (GRPO):        sample G rollouts; each samples a decision at
#                               BOTH stages from the routers' current
#                               probabilities; the chosen path's outcome is
#                               REPLAYED from the certified record; one R' per
#                               rollout scores the DELIVERED answer;
#                               advantage = (R' - group mean)/(group std);
#                               loss = -(1/G) * sum_g A_g * [ log pi_ret(rc_g)
#                                      + log pi_qa(qc_g | rc_g) ]  - BETA*H
#
# No labels anywhere: gold answers appear only inside R', after the episode.
# Decisions are SAMPLED (exploration replaces the label). One update covers
# both adapters (together in time and signal, separate weights).
#
# Imports of certified implementations (nothing re-implemented):
#   tokenF1, PATH, C_SS, LAMBDA  <- configb_reward_train_ret.py
#   prompts, assemble, letter_ids <- router_prompts.py (byte-identical inputs;
#       assemble() called with DEFAULT model names, exactly as the certified
#       Config B trainers called it — byte-identity with the certified
#       adapters' training inputs takes precedence)
#   trim_pool, parse_selection, build_block <- run_labels4.py
#   LEN <- lenient_match_agenttts.py (reporting only, never in the signal)
#
# Guards (all from the certified ladder): drift check before training (refuses
# to train if router_prompts drifted from the probe), warm start from the
# SFT (label) adapters, entropy bonus BETA, LR 1e-5, grad clip 1.0, non-finite
# loss skipped, checkpoint by THE OBJECTIVE (delivered-path val mean-R',
# greedy decisions — the kill criterion's currency).
#
# Modes:
#   --smoke         ~50 train questions, G=4, eval every 5 steps, stops at 20
#                   steps, writes to <outdir>_smoke — run this FIRST.
#   --from-scratch  fresh LoRA adapters (config copied from the SFT adapters'
#                   own adapter_config.json — no hand-written LoraConfig), the
#                   one guarded from-scratch run the register allows.
#   --baseline X    the kill-criterion baseline (both-reward pair delivered
#                   val mean-R', from grpo_feasibility_analysis v1.1); printed
#                   against every eval so the 3-epoch kill rule is visible.
#
# Usage (lab, slr-env):
#   python3 grpo_trainer.py --smoke
#   python3 grpo_trainer.py --baseline <v1.1 number>
# =============================================================================
import os, sys, json, time, random, argparse, hashlib, subprocess

os.environ["SLR_POOL_K"] = "110"   # 2W: 2Wiki pools are 100-104; labels ran untrimmed (K=110) -> trim_pool is a no-op
os.environ.setdefault("SLR_SHUFFLE", "off")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch
import run_labels4 as R
import router_prompts as RP
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel, PeftConfig, get_peft_model, LoraConfig
from configb_reward_train_ret import tokenF1, PATH, C_SS, LAMBDA
from configb_reward_train_ret import tc as COST_CONSTANTS   # v1.8: the six stored stage costs (model-size units)
LAM = LAMBDA   # v1.7: overridden by --lam in main() before build_rows() is called
from lenient_match_agenttts import LEN     # reporting only

VERSION = "grpo_trainer v1.9-2W-warm 2027-01-01 (v1.8-2W-warm + options --charge-weak-attempts and --average-budget; without them the training is identical to v1.8-2W-warm)"
# v1.9 (1 Jan 2027, decided by Jonathan), the same changes as the HotpotQA trainer grpo_trainer_v19_budget.py:
#   --charge-weak-attempts  the route strong retrieval -> strong answer is charged with everything that ran on it
#                           (weak retrieval + strong retrieval + weak answer + strong answer), as in the reported results.
#   --average-budget        the over-budget penalty is on the AVERAGE cost, not on each question: training, the average cost of
#                           the routes sampled in one update step decides whether the NEXT step's routes are charged their full
#                           cost; validation (choice of the checkpoint), objective = mean reward - max(0, mean cost / always strong - 1).
AVG_BUDGET = False   # v1.9: set in main() from --average-budget, before build_rows() is called
PARAMS_B = {"ret_weak": 7.0, "ret_strong": 72.0, "qa_weak": 3.0, "qa_strong": 70.0}   # v1.8: Qwen2.5-7B / 72B retrieve, Llama-3.2-3B / 3.1-70B answer
PRICE_INFO = None   # v1.8: filled in main() when the price options are given
DATA   = "/mnt/hdd/jonathan/runs/twowiki/grpo_grid/tts_2wiki_trainval.json"   # 2W: train5000 + val400, staged
GRID   = "/mnt/hdd/jonathan/runs/twowiki/grpo_grid"                           # 2W: staged stores + ret_labels
RET_ROWS = os.path.join(GRID, "ret_labels", "ret_labels.jsonl")   # rows + splits only
MODEL  = "Qwen/Qwen2.5-1.5B-Instruct"
WARM = {  # WARM: weights ARE loaded (is_trainable=True); chosen by --warm
    "sft":      ("/mnt/hdd/jonathan/runs/twowiki/sft_2w_router5_ret/best_adapter",                     # 2Wiki SFT (label), 11 Nov
                 "/mnt/hdd/jonathan/runs/twowiki/sft_2w_router5_qa/best_adapter"),
    "hotpotqa": ("/mnt/hdd/jonathan/runs/config_b/grpo_ret_qa_a1_fresh_ep6_objective/ret_best_adapter",  # HotpotQA champion, 21 Oct
                 "/mnt/hdd/jonathan/runs/config_b/grpo_ret_qa_a1_fresh_ep6_objective/qa_best_adapter"),
}
LR, EPOCHS, ACCUM, EVAL_EVERY, SEED = 1e-5, 3, 8, 100, 17
BETA = 0.03                     # entropy bonus, as in the certified ladder
CURVE_EVAL_MAX = 1110

PATHKEY = {("W", "W"): "WW", ("W", "S"): "WS", ("S", "W"): "SW", ("S", "S"): "SS"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_store(path):
    d = {}
    for line in open(path):
        try:
            r = json.loads(line); d[r["k"]] = r["v"]
        except Exception:
            pass
    return d


def build_rows(data):
    """One row per question: the two router inputs (QA input per retrieval
    branch) + the four replayed path rewards. Inputs byte-identical to the
    certified trainers' build_rows. Gold is consumed HERE, into R' — it never
    appears in any router input."""
    lab = [json.loads(l) for l in open(RET_ROWS)]
    retr = {"W": load_store(os.path.join(GRID, "retr_weak.jsonl")),
            "S": load_store(os.path.join(GRID, "retr_strong.jsonl"))}
    qa_w = load_store(os.path.join(GRID, "qa_weak.jsonl"))
    qa_s = load_store(os.path.join(GRID, "qa_strong.jsonl"))
    rows = {"train": [], "val": []}
    for r in lab:
        if r["split"] not in rows:
            continue
        i = r["idx"]; inst = data[i]
        pool = R.trim_pool(inst)
        golds = inst["answers"]

        # Ret router input: question + the WEAK retriever's selections (never the pool)
        sel_w = R.parse_selection(retr["W"][str(i)], len(pool))
        ret_user = RP.INSTR_RET2.format(q=inst["question"], n_sel=len(sel_w),
                       selections=RP.format_selections(sel_w, pool))

        # QA router input, one per retrieval branch: question + that branch's
        # evidence + the weak answer produced ON that branch
        qa_user, rprime = {}, {}
        for rc, sfx in (("W", "weak"), ("S", "strong")):
            sel = R.parse_selection(retr[rc][str(i)], len(pool))
            qa_user[rc] = RP.INSTR_QA1.format(q=inst["question"],
                              evidence=RP.format_evidence(R.build_block(inst, sel)),
                              weak_answer=str(qa_w[f"{i}|{sfx}"]))
            for qc, store in (("W", qa_w), ("S", qa_s)):
                delivered = str(store[f"{i}|{sfx}"])
                over = 0.0 if AVG_BUDGET else max(0.0, PATH[(rc, qc)] / C_SS - 1.0)   # v1.9: with --average-budget there is no per-question over-budget term
                rprime[rc + qc] = tokenF1(delivered, golds) - over - LAM * PATH[(rc, qc)] / C_SS   # v1.7: LAM = --lam (default LAMBDA)
                rprime[rc + qc + "_cost"] = PATH[(rc, qc)] / C_SS   # v1.9: route cost as a fraction of always strong
                # lenient verdict for reporting only
                rprime[rc + qc + "_len"] = LEN(delivered, golds)
        rows[r["split"]].append({"idx": i, "ret_user": ret_user,
                                 "qa_user": qa_user, "rp": rprime})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)                                     # WARM: set from --warm below
    ap.add_argument("--warm", choices=["sft", "hotpotqa"], required=True)       # WARM: which adapters to start from
    ap.add_argument("--G", type=int, default=8, help="rollouts per question")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="training epochs; default 3 unchanged")
    ap.add_argument("--lam", type=float, default=LAMBDA, help="v1.7 (18 Nov, Jonathan): cost weight in the reward; default = LAMBDA unchanged; 0 = cost is a constraint on the whole set at inference, not an optimisation term")
    ap.add_argument("--prompts", choices=["standard","guided","objective"], default="standard", help="router system prompt variant; standard = byte-identical to all previous runs")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--from-scratch", action="store_true", dest="from_scratch")
    ap.add_argument("--baseline", type=float, default=None,
                    help="kill-criterion baseline: both-reward pair delivered val mean-R'")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="training seed (default 17, the registered run's; vary for the seed-robustness run)")
    for _k in ("ret-weak", "ret-strong", "qa-weak", "qa-strong"):   # v1.8
        ap.add_argument("--price-" + _k, type=float, default=None,
                        help="v1.8 (17 Dec, Jonathan): price in USD per million tokens of this model; give all four or none; none = cost by model size as in v1.7")
    ap.add_argument("--charge-weak-attempts", action="store_true", dest="charge_weak_attempts",
                    help="v1.9: charge the route strong retrieval -> strong answer with its two weak attempts too")
    ap.add_argument("--average-budget", action="store_true", dest="average_budget",
                    help="v1.9: over-budget penalty on the average cost (training step, validation), not per question")
    a = ap.parse_args()
    global AVG_BUDGET; AVG_BUDGET = a.average_budget   # v1.9
    if a.outdir is None:                                                          # WARM: one outdir per warm start
        a.outdir = f"/mnt/hdd/jonathan/runs/twowiki/grpo_2w_warm_{a.warm}_ep{a.epochs}_{a.prompts}"
    global LAM; LAM = a.lam   # v1.7
    # ---- v1.8: route costs by token price ------------------------------------
    # A stored cost is 2 * params_b * tokens / 1152, so tokens are proportional to cost / params_b and the
    # price of a stage is proportional to price * cost / params_b. Each stored cost is multiplied by
    # (price / params_b) of its model, divided by the same quantity for the strong retrieval model, so the
    # strong retrieval cost keeps its value and every other cost is in the same price-proportional unit.
    global C_SS, PRICE_INFO
    prices = {"ret_weak": a.price_ret_weak, "ret_strong": a.price_ret_strong,
              "qa_weak": a.price_qa_weak, "qa_strong": a.price_qa_strong}
    given = [k for k, v in prices.items() if v is not None]
    if given:
        if len(given) != 4:
            sys.exit("REFUSING: give all four --price-* options or none (got " + ", ".join(given) + ")")
        if min(prices.values()) <= 0:
            sys.exit("REFUSING: prices must be positive")
        if a.baseline is not None:
            sys.exit("REFUSING: --baseline is a reward measured with cost by model size; it does not apply to cost by price")
        ref = prices["ret_strong"] / PARAMS_B["ret_strong"]
        f = {k: (prices[k] / PARAMS_B[k]) / ref for k in prices}
        tc = COST_CONSTANTS
        size_path, size_css = dict(PATH), C_SS
        c = {"RET_W": tc["COST_RET_W"] * f["ret_weak"], "RET_S": tc["COST_RET_S"] * f["ret_strong"],
             "QA_W_GIVEN_W": tc["COST_QA_W_GIVEN_W"] * f["qa_weak"], "QA_S_GIVEN_W": tc["COST_QA_S_GIVEN_W"] * f["qa_strong"],
             "QA_W_GIVEN_S": tc["COST_QA_W_GIVEN_S"] * f["qa_weak"], "QA_S_GIVEN_S": tc["COST_QA_S_GIVEN_S"] * f["qa_strong"]}
        C_SS = c["RET_S"] + c["QA_S_GIVEN_S"]
        PATH[("W", "W")] = c["RET_W"] + c["QA_W_GIVEN_W"]
        PATH[("W", "S")] = c["RET_W"] + c["QA_W_GIVEN_W"] + c["QA_S_GIVEN_W"]
        PATH[("S", "W")] = c["RET_W"] + c["RET_S"] + c["QA_W_GIVEN_S"]
        PATH[("S", "S")] = C_SS
        PRICE_INFO = {"cost_measure": "token price (USD per million tokens)", "prices": prices,
                      "params_b": PARAMS_B, "factors": {k: round(v, 4) for k, v in f.items()},
                      "stored_stage_costs_model_size": {k: tc[k] for k in sorted(tc) if k.startswith("COST_")},
                      "route_cost_pct_of_always_strong_by_price": {PATHKEY[k]: round(100 * PATH[k] / C_SS, 2) for k in PATH},
                      "route_cost_pct_of_always_strong_by_model_size": {PATHKEY[k]: round(100 * size_path[k] / size_css, 2) for k in size_path}}
        print(json.dumps({"COST_BY_PRICE": True, **PRICE_INFO, "c_ss_price_units": round(C_SS, 4)}), flush=True)
    else:
        print(json.dumps({"COST_BY_MODEL_SIZE": True, "c_ss": round(C_SS, 4)}), flush=True)
    if a.charge_weak_attempts:   # v1.9: the one route whose cost changes
        _k = COST_CONSTANTS
        _f = f if given else {"ret_weak": 1.0, "ret_strong": 1.0, "qa_weak": 1.0, "qa_strong": 1.0}
        PATH[("S", "S")] = (_k["COST_RET_W"] * _f["ret_weak"] + _k["COST_RET_S"] * _f["ret_strong"]
                            + _k["COST_QA_W_GIVEN_S"] * _f["qa_weak"] + _k["COST_QA_S_GIVEN_S"] * _f["qa_strong"])
    ROUTE_PCT = {PATHKEY[k]: round(100 * PATH[k] / C_SS, 2) for k in PATH}   # v1.9: the route costs the training uses
    print(json.dumps({"ROUTE_COSTS_USED": ROUTE_PCT, "charge_weak_attempts": a.charge_weak_attempts,
                      "average_budget": a.average_budget}), flush=True)
    if a.smoke:
        a.outdir = a.outdir.rstrip("/") + "_smoke"
    if os.path.exists(os.path.join(a.outdir, "manifest.json")) and not a.smoke:   # 2W: overwrite guard
        raise SystemExit(f"REFUSING: {a.outdir}/manifest.json exists")
    if a.from_scratch:                                                            # WARM: this file is the WARM-START runs only
        raise SystemExit("REFUSING: the warm trainer never runs --from-scratch (the fresh run is grpo_trainer_v15_2w.py)")
    WARM_RET, WARM_QA = WARM[a.warm]                                              # WARM
    os.makedirs(a.outdir, exist_ok=True)

    # ---- guard 1: drift check (identical to the certified trainers) ----------
    chk = subprocess.run([sys.executable, os.path.join(HERE, "router_prompts.py"),
                          os.path.join(HERE, "probe_ret_coverage.py")],
                         capture_output=True, text=True)
    if chk.returncode != 0:
        print("DRIFT CHECK FAILED -- refusing to train.\n", chk.stdout, chk.stderr)
        sys.exit(1)
    print("drift check OK", flush=True)
    if a.prompts == "guided":
        chk2 = subprocess.run([sys.executable, os.path.join(HERE, "router_prompts_guided.py")], capture_output=True, text=True)
        if chk2.returncode != 0:
            print("GUIDED PROMPT CHECK FAILED -- refusing to train.\n", chk2.stdout, chk2.stderr); sys.exit(1)
        import router_prompts_guided
        router_prompts_guided.activate()
        print("guided prompts ACTIVE:", router_prompts_guided.GUIDANCE, flush=True)
    if a.prompts == "objective":
        chk3 = subprocess.run([sys.executable, os.path.join(HERE, "router_prompts_objective.py")], capture_output=True, text=True)
        if chk3.returncode != 0:
            print("OBJECTIVE PROMPT CHECK FAILED -- refusing to train.\n", chk3.stdout, chk3.stderr); sys.exit(1)
        import router_prompts_objective
        router_prompts_objective.activate()
        print("objective prompt ACTIVE:", router_prompts_objective.OBJECTIVE_TEMPLATE, flush=True)

    random.seed(a.seed); torch.manual_seed(a.seed)
    data = json.load(open(DATA))
    rows = build_rows(data)
    if a.smoke:
        rows["train"] = rows["train"][:50]
        rows["val"] = rows["val"][:100]
        a.G, eval_every, max_steps = 4, 5, 20
    else:
        eval_every, max_steps = EVAL_EVERY, None
    print(f"{VERSION}  G={a.G}  train={len(rows['train'])}  val={len(rows['val'])}  "
          f"warm_start={a.warm}: {WARM_RET}",                                      # WARM
          flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    idW, idS = RP.letter_ids(tok)

    def load_router(warm):
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16,
                                                    device_map="cuda")
        if a.from_scratch:
            cfg = PeftConfig.from_pretrained(warm)      # SAME LoRA shape as SFT
            cfg.inference_mode = False
            m = get_peft_model(base, LoraConfig(**{k: v for k, v in cfg.to_dict().items()
                                                   if k in LoraConfig.__dataclass_fields__}))
        else:
            m = PeftModel.from_pretrained(base, warm, is_trainable=True)
        m.gradient_checkpointing_enable()
        m.enable_input_require_grads()
        m.config.use_cache = False
        n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"loaded router from {warm}: trainable params = {n_train:,} "
              f"(from-scratch and warm-start runs must show the SAME count)", flush=True)
        return m

    ret_model = load_router(WARM_RET)
    qa_model  = load_router(WARM_QA)
    params = [p for m in (ret_model, qa_model) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR)

    def logprobs_WS(model, user):
        """log pi over (W, S) at the opened assistant turn — the certified
        extraction: two letter logits, log_softmax over exactly those two."""
        ids = RP.assemble(tok, user).to("cuda")
        out = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
        return torch.log_softmax(torch.stack([out[idW], out[idS]]), 0)

    # ---- evaluation: greedy decisions at BOTH stages, delivered-path R' ------
    curve_val = rows["val"] if len(rows["val"]) <= CURVE_EVAL_MAX \
                else random.sample(rows["val"], CURVE_EVAL_MAX)

    def evaluate(vrows):
        ret_model.eval(); qa_model.eval()
        tot_r, tot_len, tot_cost, pws = 0.0, 0, 0.0, []
        with torch.no_grad():
            for r in vrows:
                lp = logprobs_WS(ret_model, r["ret_user"])
                pW = float(lp[0].exp()); pws.append(pW)
                rc = "W" if pW > 0.5 else "S"
                lq = logprobs_WS(qa_model, r["qa_user"][rc])
                qc = "W" if float(lq[0].exp()) > 0.5 else "S"
                tot_r += r["rp"][rc + qc]
                tot_len += r["rp"][rc + qc + "_len"]
                tot_cost += PATH[(rc, qc)]
        ret_model.train(); qa_model.train()
        n = len(vrows)
        pen = max(0.0, tot_cost / n / C_SS - 1.0) if AVG_BUDGET else 0.0   # v1.9: over-budget penalty on the AVERAGE validation cost
        return {"val_meanR_delivered": round(tot_r / n, 4),
                "val_lenient_acc": round(tot_len / n, 4),
                "val_mean_cost": round(tot_cost / n, 1),
                "mean_ret_pW": round(sum(pws) / len(pws), 4),
                "val_cost_pct": round(100 * tot_cost / n / C_SS, 2),      # v1.9
                "val_budget_penalty": round(pen, 4),                       # v1.9
                "val_objective": round(tot_r / n - pen, 4)}                # v1.9: what the checkpoint is chosen on (= val_meanR_delivered without --average-budget)

    ev0 = evaluate(curve_val)
    print(json.dumps({"step": 0, "WARM_START_EVAL": True, **ev0,
                      "baseline": a.baseline}), flush=True)

    curve = open(os.path.join(a.outdir, "curve.jsonl"), "a")
    best_obj, step, t0, stop = -1e9, 0, time.time(), False
    over_budget, step_costs, n_over = 0.0, [], 0   # v1.9: 1.0 while the previous step's average sampled cost was above always strong
    order = rows["train"][:]
    for ep in range(a.epochs):
        if stop:
            break
        random.shuffle(order); opt.zero_grad()
        for k, r in enumerate(order):
            # ---- one GRPO group: G rollouts over the 2x2 action space --------
            lp_ret = logprobs_WS(ret_model, r["ret_user"])
            pW_ret = lp_ret[0].exp()
            lp_qa = {}
            # sample decisions (exploration replaces the label)
            draws = []
            for _ in range(a.G):
                rc = "W" if random.random() < float(pW_ret.detach()) else "S"
                if rc not in lp_qa:
                    lp_qa[rc] = logprobs_WS(qa_model, r["qa_user"][rc])
                qc = "W" if random.random() < float(lp_qa[rc][0].exp().detach()) else "S"
                draws.append((rc, qc, r["rp"][rc + qc] - over_budget * r["rp"][rc + qc + "_cost"]))   # v1.9: full cost charged while over budget
                step_costs.append(r["rp"][rc + qc + "_cost"])
            rewards = [d[2] for d in draws]
            mu = sum(rewards) / a.G
            # AMENDMENT A1: mean-baseline advantage, NO std normalization —
            # keeps the reward's calibrated magnitudes (a 0.45 quality gap
            # pushes ~10x harder than a 0.04 cost gap, as in the certified
            # expected-R' trainers). An all-tie group still teaches nothing
            # (every advantage is exactly 0).
            adv = [x - mu for x in rewards]
            # ---- policy-gradient loss over the sampled decisions -------------
            pg = 0.0
            for (rc, qc, _), A in zip(draws, adv):
                if A == 0.0:
                    continue
                pg = pg + A * (lp_ret[0 if rc == "W" else 1]
                               + lp_qa[rc][0 if qc == "W" else 1])
            # entropy bonus on the distributions actually used
            ent = -(lp_ret.exp() * lp_ret).sum()
            for rc in lp_qa:
                ent = ent + (-(lp_qa[rc].exp() * lp_qa[rc]).sum()) / max(1, len(lp_qa))
            loss = (-(pg / a.G) - BETA * ent) / ACCUM
            if not torch.isfinite(loss):
                print(f"skipped non-finite loss (epoch {ep}, row {k})", flush=True)
                continue
            loss.backward()
            if (k + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(); step += 1
                if AVG_BUDGET and step_costs:   # v1.9: this step's average sampled cost decides the penalty of the next step
                    over_budget = 1.0 if sum(step_costs) / len(step_costs) > 1.0 else 0.0
                    n_over += int(over_budget)
                step_costs = []
                if step % eval_every == 0:
                    ev = evaluate(curve_val)
                    line = {"step": step, "epoch": ep, **ev,
                            "baseline": a.baseline,
                            "beats_baseline": (None if a.baseline is None
                                               else ev["val_meanR_delivered"] > a.baseline),
                            "over_budget_steps": n_over,   # v1.9
                            "min": round((time.time() - t0) / 60, 1)}
                    print(json.dumps(line), flush=True)
                    curve.write(json.dumps(line) + "\n"); curve.flush()
                    if ev["val_objective"] > best_obj:   # checkpoint by THE OBJECTIVE (v1.9: with the average-budget penalty when that option is on)
                        best_obj = ev["val_objective"]
                        ret_model.save_pretrained(os.path.join(a.outdir, "ret_best_adapter"))
                        qa_model.save_pretrained(os.path.join(a.outdir, "qa_best_adapter"))
                if max_steps and step >= max_steps:
                    stop = True
                    break
        # epoch-end kill-criterion line (the 3-epoch rule is applied by Jonathan)
        ev = evaluate(curve_val)
        print(json.dumps({"EPOCH_END": ep, **ev, "baseline": a.baseline,
                          "beats_baseline": (None if a.baseline is None
                                             else ev["val_meanR_delivered"] > a.baseline)}),
              flush=True)

    ret_model.save_pretrained(os.path.join(a.outdir, "ret_last_adapter"))
    qa_model.save_pretrained(os.path.join(a.outdir, "qa_last_adapter"))

    # ---- final: reload BEST, score full validation, write STORE inputs -------
    del ret_model, qa_model; torch.cuda.empty_cache()
    def reload(sub):
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16,
                                                    device_map="cuda")
        return PeftModel.from_pretrained(base, os.path.join(a.outdir, sub)).eval()
    ret_model, qa_model = reload("ret_best_adapter"), reload("qa_best_adapter")
    final = evaluate(rows["val"])
    ret_model.eval(); qa_model.eval()   # FIX 12 Nov: evaluate() leaves the models in train mode (LoRA dropout ON); the dump must be deterministic
    with torch.no_grad(), \
         open(os.path.join(a.outdir, "ret_val_scores.jsonl"), "w") as fr, \
         open(os.path.join(a.outdir, "qa_val_scores.jsonl"), "w") as fq:
        for r in rows["val"]:
            pW = float(logprobs_WS(ret_model, r["ret_user"])[0].exp())
            fr.write(json.dumps({"idx": r["idx"], "pW": round(pW, 6)}) + "\n")
            for rc in ("W", "S"):
                q = float(logprobs_WS(qa_model, r["qa_user"][rc])[0].exp())
                fq.write(json.dumps({"idx": r["idx"], "ret_choice": rc,
                                     "pW": round(q, 6)}) + "\n")

    manifest = {"stage": "grpo_ret_qa_mean_baseline_advantage_A1", "version": VERSION,
                "objective": (f"GRPO (A1): G={a.G} sampled rollouts/question, decisions sampled at both "
                              f"stages, outcomes replayed from the certified record, one R' per "
                              f"delivered answer (tokenF1 - {'[over-budget penalty on the AVERAGE cost]' if a.average_budget else 'max(0, C_path/C_SS - 1)'} - {LAM}*C_path/C_SS), MEAN-BASELINE "
                              f"advantage (no std normalization — amendment A1, 21 Oct), one update "
                              f"across both adapters; + {BETA}*entropy"),
                "base_model": MODEL,
                "warm_start": ("FRESH (config copied from SFT adapters)" if a.from_scratch
                               else {"ret": WARM_RET, "qa": WARM_QA}),
                "rows_file": RET_ROWS, "rows_sha256": sha256(RET_ROWS),
                "char_cap": RP.CHAR_CAP, "maxlen": RP.MAXLEN,
                "lr": LR, "epochs": a.epochs, "prompts": a.prompts, "accum": ACCUM, "seed": a.seed,
                "lambda": LAM, "lambda_default": LAMBDA, "over_budget_guard": ("average cost: training step (ACCUM x G sampled routes, applied to the next step), validation objective" if a.average_budget else "max(0, C_path/C_SS - 1)"), "beta": BETA, "c_ss": round(C_SS, 4), "G": a.G,
                "smoke": a.smoke, "kill_baseline": a.baseline,
                "cost_by_price": PRICE_INFO,   # v1.8: None = cost by model size
                "charge_weak_attempts": a.charge_weak_attempts, "average_budget": a.average_budget,   # v1.9
                "route_cost_pct_of_always_strong_used": ROUTE_PCT, "over_budget_steps": n_over, "steps": step,   # v1.9
                "final_fullval": final,
                "warm_start_eval": ev0}
    json.dump(manifest, open(os.path.join(a.outdir, "manifest.json"), "w"), indent=2)
    print(json.dumps({"FINAL": True, **manifest}), flush=True)


if __name__ == "__main__":
    main()
