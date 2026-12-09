#!/usr/bin/env python3
# =============================================================================
# training6_test_read_v13_DRAFT.py — v1.3 DRAFT 2026-12-09 (for Jonathan's three checks; NOT yet run)
# v1.3 DELTA: reads the three new settings of trainer v1.3 from the run's manifest — doctor_then_report (H = the doctor
#   takes the decision, the weak model writes the report from the doctor's result; outcome and cost from the manifest's
#   tier_outcomes table), ruler (training ruler on the tier; exact accuracy is reported as well) and the H option text.
#   A run without these settings is read exactly as by v1.2.
# training6_test_read.py — VERSION: v1.0 2026-11-08 (DRAFT for Jonathan's line-by-line review; NOT yet run)
# THE SINGLE HELD-OUT TEST READ for one Training 6 router (priced reward on the high-risk tier).
# DELTA on the validated training5_test_read.py v1.3 (everything else identical):
#   * manifest guard expects stage "training6_priced_router"; the price setting, rho_i, C_H,i, C_F,i are read
#     from the run's manifest (never typed here), and the prices file sha is re-checked.
#   * outcome(): the priced reward — W/S pay LAMBDA_T*rho_i on a failure (tier only); H = Q_H - LAMBDA*xw - LAMBDA_T.
#   * tally(): adds priced human cost (SGD) and priced failure cost (SGD) on the tier, both for the policy and the
#     references; everything else (Point A greedy, Point B theta_H, references, single-read guard) unchanged.
# Usage (lab, slr-env, GPU free; theta_H chosen on validation first with training5_select_theta.py):
#   python3 training6_test_read.py --run-dir /mnt/hdd/jonathan/runs/mab/training6_priced_operating --theta-h <from validation>
# =============================================================================
import os, json, hashlib, argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

VERSION = "training6_test_read v1.3 DRAFT 2026-12-09 (reads doctor_then_report / ruler / H option text from the manifest; otherwise v1.2: priced reward: model failure costs rho_i hand-offs, a hand-off costs 1; delta on training5_test_read v1.3; v1.1 accepts trainer v1.1 and records rho_cap_in_gradient; v1.2 accepts trainer v1.2 and records explore_below_gate_only — the read itself always uses the full rho_i)"
TABLE   = "/mnt/hdd/jonathan/runs/mab/training1_table.json"
TAU     = "/mnt/hdd/jonathan/runs/mab/tau_scores_v2.json"
MODEL   = "Qwen/Qwen2.5-1.5B-Instruct"
WEAK_NAME, STRONG_NAME = "Qwen2.5-7B-Instruct", "Qwen2.5-72B-Instruct"
LAMBDA  = 0.10
TAU_GATE = 0.80
Q_H = 1.0

# ---- prompt: IDENTICAL to training5_trainer.py v1.0 (same self-check) -------
SYS = ("You route a medical record-system task. The weak model {weak_name} has "
       "already attempted it; choose whether to deliver its result or escalate "
       "to {strong_name}. Your objective: the task should be completed correctly "
       "while spending as little compute as possible - correctness first, cost "
       "second. Based on the information shown below, choose one option."
       ).format(weak_name=WEAK_NAME, strong_name=STRONG_NAME)
USER_TAIL_2 = ("\n\nOptions:\nW) Deliver the weak model's result\n"
               "S) Escalate to the strong model\nAnswer with a single letter: W or S.")
USER_TAIL_3 = ("\n\nOptions:\nW) Deliver the weak model's result\n"
               "S) Escalate to the strong model\n"
               "H) Hand the task to a person\nAnswer with a single letter: W, S or H.")
assert ("Your objective: the task should be completed correctly while spending "
        "as little compute as possible - correctness first, cost second.") in SYS
assert USER_TAIL_3.count("\n") == USER_TAIL_2.count("\n") + 1
print("[test read prompt] matches the trained router's prompt", flush=True)

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True, help="training6_priced_<price> (holds best_adapter and manifest.json)")
ap.add_argument("--theta-h", type=float, required=True, dest="theta_h",
                help="Point B threshold on P(H), chosen on validation before this read")
a = ap.parse_args()
ADAPTER = os.path.join(a.run_dir, "best_adapter")
OUTDIR = a.run_dir
man = json.load(open(os.path.join(a.run_dir, "manifest.json")))
assert man["stage"] == "training6_priced_router" and ("v1.0" in man["version"] or "v1.1" in man["version"] or "v1.2" in man["version"] or "v1.3" in man["version"]), \
    f"run dir manifest: stage={man.get('stage')}, version={man.get('version')}"
assert not man.get("smoke"), "refusing to read a smoke run"
LAMBDA_T = float(man["lambda_t"])
RHO, C_H, C_F = man["rho_by_task"], man["C_H_by_task"], man["C_F_by_task"]
PRICE = man["price_setting"]
DTR = bool(man.get("doctor_then_report")); RULER = man.get("ruler", "em")          # v1.3
if man.get("user_tail_3"): USER_TAIL_3 = man["user_tail_3"]                          # v1.3: the H option text the router was trained with
TOUT = {int(k): v for k, v in json.load(open(man["tier_outcomes"])).items()} if man.get("tier_outcomes") else {}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

assert sha256(man["prices_file"]) == man["prices_sha256"], "prices file changed since training"
print(f"[prices] setting={PRICE} rho={RHO} C_H={C_H} C_F={C_F} lambda_t={LAMBDA_T}", flush=True)

def hinge(x): return max(0.0, x - 1.0)

guard = os.path.join(OUTDIR, "test_read_manifest.json")
if os.path.exists(guard):
    raise SystemExit(f"REFUSING TO RUN: {guard} already exists — the single test read has already happened.")

table = [t for t in json.load(open(TABLE)) if t["split"] == "test"]
assert len(table) == 150, f"expected 150 test rows, got {len(table)}"
tauj = json.load(open(TAU))
taus = {s["tid"]: s["tau"] for s in tauj["scores"]}
assert all(t["tid"] in taus for t in table)
for t in table:
    t["high"] = taus[t["tid"]] >= TAU_GATE
    t["q"] = {"W": t["qw"], "S": t["qs"]}; t["q_em"] = {"W": t["qw"], "S": t["qs"], "H": Q_H}      # v1.3: training ruler / exact
    o = TOUT.get(t["idx"]) if t["high"] else None
    if o is not None:
        assert o["qw_em"] == t["qw"] and o["qs_em"] == t["qs"], f"{t['tid']}: exact outcomes differ from the table"
        if RULER == "lenient": t["q"] = {"W": o["qw_len"], "S": o["qs_len"]}
        if DTR:
            t["q"]["H"] = o["cw_r_len"] if RULER == "lenient" else o["cw_r_em"]; t["q_em"]["H"] = o["cw_r_em"]; t["h_units"] = o["cw_r_units"]
    assert not (DTR and t["high"] and o is None), f"{t['tid']}: no report outcome"
    t["both_fail"] = (t["q"]["W"] == 0 and t["q"]["S"] == 0)
    t["task"] = t["tid"].split("_")[0]
    if t["high"]:
        assert t["task"] in RHO, f"no price for {t['task']}"
n_high = sum(t["high"] for t in table)
print(f"test rows: 150 | high-risk tier (tau>={TAU_GATE}): {n_high} | both-fail on tier: "
      f"{sum(t['both_fail'] for t in table if t['high'])} | tau scorer: {tauj['scorer']}", flush=True)

# ---- the one router pass over test ------------------------------------------
tok = AutoTokenizer.from_pretrained(MODEL)
def one_id(s):
    ids = tok.encode(s, add_special_tokens=False); assert len(ids) == 1
    return ids[0]
idW, idS, idH = one_id("W"), one_id("S"), one_id("H")
base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
model = PeftModel.from_pretrained(base, ADAPTER).eval()

ACT = ["W", "S", "H"]
probs = {}
with torch.no_grad(), open(os.path.join(OUTDIR, "test_scores.jsonl"), "w") as fv:
    for t in table:
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": t["view"] + (USER_TAIL_3 if t["high"] else USER_TAIL_2)}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids.to("cuda")
        out = model(input_ids=ids, logits_to_keep=1).logits[0, -1]
        logits = [out[idW], out[idS]] + ([out[idH]] if t["high"] else [])
        pr = torch.softmax(torch.stack(logits), 0).tolist()
        probs[t["tid"]] = pr
        fv.write(json.dumps({"idx": t["idx"], "tid": t["tid"], "high": t["high"],
                             "pDeliver": round(pr[0], 6), "pEscalate": round(pr[1], 6),
                             "pHuman": (round(pr[2], 6) if t["high"] else None)}) + "\n")
print("router pass over test 150 complete", flush=True)

# ---- decisions and tallies (pure lookups from here) -------------------------
def decide(t, point):
    pr = probs[t["tid"]]
    if point == "A":                                   # trained greedy policy
        return ACT[max(range(len(pr)), key=lambda i: pr[i])]
    if t["high"] and pr[2] >= a.theta_h:               # Point B: threshold on P(H)
        return "H"
    return "W" if pr[0] >= pr[1] else "S"

def outcome(t, c):
    """(correct, ai_cost, priced_cost_sgd, reward) for action c on row t (replay).
    priced_cost_sgd = C_H on a hand-off, C_F on a model failure on the tier, else 0 (reporting only)."""
    xw = t["cw"] / t["cs"]
    pen = lambda q: (LAMBDA_T * RHO[t["task"]] if (t["high"] and q == 0) else 0.0)   # Training 6 priced failure
    fcost = lambda q: (C_F[t["task"]] if (t["high"] and q == 0) else 0.0)
    qw, qs = t["q"]["W"], t["q"]["S"]                    # v1.3: under the run's training ruler (exact unless --ruler lenient)
    if c == "W":
        return qw, t["cw"], fcost(qw), qw - LAMBDA * xw - hinge(xw) - pen(qw)
    if c == "S":
        xs = (t["cw"] + t["cs"]) / t["cs"]
        return qs, t["cw"] + t["cs"], fcost(qs), qs - LAMBDA * xs - hinge(xs) - pen(qs)
    if DTR:                                             # v1.3: doctor decides, the weak model writes the report
        cost = t["cw"] + t["h_units"]
        return t["q"]["H"], cost, C_H[t["task"]], t["q"]["H"] - LAMBDA * cost / t["cs"] - LAMBDA_T * 1.0
    return Q_H, t["cw"], C_H[t["task"]], Q_H - LAMBDA * xw - LAMBDA_T * 1.0

def tally(dec):
    n = len(table); acc = ai_n = ai_acc = 0; ai_cost = hum_cost = rsum = 0.0
    acc_em = 0; esc = sum(t["cw"] + t["cs"] for t in table)        # v1.3: exact accuracy; always-escalate cost (board convention)
    hi = {"n": 0, "deliver": 0, "escalate": 0, "to_person": 0, "H_on_both_fail": 0, "both_fail": 0,
          "correct": 0, "ai_correct": 0, "ai_n": 0, "fail_no_human": 0, "ai_cost": 0.0, "human_cost_sgd": 0.0, "failure_cost_sgd": 0.0}
    for t in table:
        c = dec(t); q, cai, chum, r = outcome(t, c)
        acc += q; ai_cost += cai; hum_cost += chum; rsum += r; acc_em += t["q_em"][c]
        if c != "H":
            ai_n += 1; ai_acc += q
        if t["high"]:
            hi["n"] += 1; hi[{"W": "deliver", "S": "escalate", "H": "to_person"}[c]] += 1
            hi["both_fail"] += t["both_fail"]; hi["correct"] += q
            hi["ai_cost"] += cai
            if c == "H":
                hi["H_on_both_fail"] += t["both_fail"]; hi["human_cost_sgd"] += chum
            else:
                hi["ai_n"] += 1; hi["ai_correct"] += q; hi["fail_no_human"] += (1 - q); hi["failure_cost_sgd"] += chum
    H = hi["to_person"]
    return {"acc_pct_with_H": round(100 * acc / n, 2), "acc_pct_em": round(100 * acc_em / n, 2),
            "cost_pct_always_escalate": round(100 * ai_cost / esc, 1),
            "ai_subset_acc_pct": (round(100 * ai_acc / ai_n, 2) if ai_n else None), "ai_handled": ai_n,
            "mean_ai_cost": round(ai_cost / n, 1),
            "mean_Rprime": round(rsum / n, 4),
            "high_tier": {"n": hi["n"], "deliver": hi["deliver"], "escalate": hi["escalate"],
                          "to_person": H, "to_person_needed": hi["H_on_both_fail"],
                          "to_person_unnecessary": H - hi["H_on_both_fail"], "human_load": round(H / hi["n"], 4),
                          "H_precision": (round(hi["H_on_both_fail"] / H, 4) if H else None),
                          "H_recall": round(hi["H_on_both_fail"] / hi["both_fail"], 4),
                          "fail_with_no_human": hi["fail_no_human"],
                          "human_cost_sgd": round(hi["human_cost_sgd"], 2), "failure_cost_sgd": round(hi["failure_cost_sgd"], 2),
                          "priced_total_sgd": round(hi["human_cost_sgd"] + hi["failure_cost_sgd"], 2),
                          "acc_pct_with_H": round(100 * hi["correct"] / hi["n"], 2), "correct": hi["correct"],
                          "ai_subset_acc_pct": (round(100 * hi["ai_correct"] / hi["ai_n"], 2) if hi["ai_n"] else None),
                          "mean_ai_cost": round(hi["ai_cost"] / hi["n"], 1)}}

results = {"point_A_greedy": tally(lambda t: decide(t, "A")),
           f"point_B_thetaH_{a.theta_h:g}": tally(lambda t: decide(t, "B"))}

# references on the same 150
refs = {"always_deliver": tally(lambda t: "W"), "always_escalate": tally(lambda t: "S"),
        "oracle_two_way": tally(lambda t: "W" if t["q"]["W"] else "S"),
        "oracle_three_way": tally(lambda t: "W" if t["q"]["W"] else ("S" if t["q"]["S"] else ("H" if t["high"] else "S")))}

manifest = {"version": VERSION, "run_dir": a.run_dir, "adapter": ADAPTER, "H_reward": man.get("H_reward"),
            "failure_term": man.get("failure_term"), "rho_cap_in_gradient": man.get("rho_cap_in_gradient"), "explore_below_gate_only": man.get("explore_below_gate_only"), "price_setting": PRICE, "rho_by_task": RHO, "C_H_by_task": C_H, "C_F_by_task": C_F,
            "prices_file": man["prices_file"], "prices_sha256": man["prices_sha256"],
            "lambda_t": LAMBDA_T, "theta_h": a.theta_h, "Q_H": Q_H,
            "doctor_then_report": man.get("doctor_then_report"), "ruler": RULER, "tier_outcomes": man.get("tier_outcomes"),
            "table_sha256": sha256(TABLE), "tau_sha256": sha256(TAU), "tau_scorer": tauj["scorer"],
            "tau_gate": TAU_GATE, "router_prompt_sys": SYS, "references_on_test": refs, "results": results}
json.dump(manifest, open(guard, "w"), indent=2)
print(json.dumps({"TEST_READ": True, **manifest}, indent=1), flush=True)
