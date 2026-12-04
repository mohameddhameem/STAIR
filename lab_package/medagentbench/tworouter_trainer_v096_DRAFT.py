#!/usr/bin/env python3
# =============================================================================
# tworouter_trainer.py — VERSION: v0.9 2026-12-02 (DRAFT for Jonathan's line-by-line review; NOT yet run)
# v0.9.6 DELTA (4 Dec, DRAFT for Jonathan's line-by-line review; NOT yet run — for the human-cost sweep): --doctor-rate R
#   prices the doctor at R SGD per hour instead of the reference 70 (junior doctor). One doctor decision then costs
#   DOCTOR_K = R / 70 reference-doctor units in the reward (H and the doctor-then-report paths: - lambda_t * DOCTOR_K,
#   was - lambda_t * 1.0) and C_H in SGD is multiplied by DOCTOR_K for the reported doctor cost. The failure penalty is
#   NOT rescaled: rho stays C_F / (reference C_H), so the failure cost in SGD is the same at every doctor rate.
#   Without --doctor-rate, DOCTOR_K = 1.0 and every number is identical to v0.9.5.
# v0.9.5 DELTA (2 Dec 21:2x, for the failure-cost sweep): --failure-cost X sets the failure cost C_F of every high-risk
#   task to X (SGD) and recomputes the penalty rho = X / C_H per task (doctor cost unchanged); the sweep runs WITHOUT
#   --rho-cap, so the training sees the true price (with cap 15 every price above ~SGD 70-114 trains the same router).
#   Dry run also prints the fixed-policy anchors available under the AI -> doctor -> AI rules (the fair bar).
# v0.9.4 DELTA (Jonathan 2 Dec 15:20-15:23): Router 2 uses ONE standard prompt; the option list depends only on risk,
#   with Jonathan's wording — low risk: "W) The weak model's answer goes through / S) The strong model writes the answer";
#   high risk: the same plus "H) Human doctor". The report after the doctor (AI -> doctor -> AI is what is tested; AI ->
#   doctor -> doctor is done) uses the standard prompt with the W / S options — the special report prompt is withdrawn.
# v0.9.3 DELTA (Jonathan 2 Dec 15:17-15:18): the report after the doctor is NOT a decision stage — the clinical
#   decision (order / no order) is the doctor's; later stages, the report included, get W / S only. The "doctor writes the
#   report too" option (AI -> doctor -> doctor, already tested) and its per-stage doctor price are removed: every doctor
#   path is AI -> doctor -> AI. Before the doctor, the weak model's first decision stage (order, first final answer, or
#   "no decision") keeps W / S / H.
# v0.9.2 DELTA (Jonathan 2 Dec 14:05-14:08): AI -> doctor -> AI inside the routers (--report-stage). After H at a
#   high-risk decision stage the NEXT stage (the report, FINISH) starts with the weak model's report given the doctor's
#   decision (stored continuation, doctor at this trainer's decision stage) and Router 2 routes it: W (the weak model's
#   report goes through), S (the strong model writes the report: stored strong continuation), H (the doctor writes it =
#   the terminal hand-off of v0.9.1). High-risk outcomes (own episodes and continuations) under --ruler em|lenient
#   (tier_outcomes_v1.json, built by tworouter_tier_outcomes.py); evaluation reports BOTH rulers. No failure price on a
#   wrong report after the doctor (the order decision was the doctor's). Low-risk instances unchanged (EM, as always).
# v0.9.1 DELTA (Jonathan 2 Dec 14:03, "exactly correct"):
#   Router 1 = every NON-decision stage (lookups): W / S.   Router 2 = every DECISION stage (order, final answer, or
#   "no decision"): W / S below the gate, W / S / H on the tier — ALWAYS starting from the weak model's prepared decision.
#   The weak model executes every stage first. v0.4-v0.8.2 broke this: S at a lookup meant "strong redoes the whole task",
#   which ended the instance and cut Router 2 (and the doctor) out. The stored episodes cannot represent "strong does ONE
#   lookup, weak carries on", so this version runs STEP 1 of the design with --router2-only: Router 1 holds W at every
#   lookup (no forward, no update), Router 2 decides every decision stage from the weak model's prepared decision.
#   Step 2 (Router 1 on lookups with true per-stage semantics) needs live execution with both models — separate study.
#   (The v0.9 draft's "strong model's decision, S / H" stage is withdrawn: it broke "always starting from the weak model".)
# =============================================================================
import os, sys, json, time, random, argparse, hashlib, collections
import torch

VERSION = "tworouter_trainer v0.9.6 2026-12-04 (--doctor-rate for the human-cost sweep; --failure-cost for the price sweep, AI->doctor->AI fixed-policy anchors; Router 2 option wording per Jonathan, one standard prompt, report after the doctor W / S on the standard prompt; report after the doctor W / S only — every doctor path AI -> doctor -> AI; fix: evaluation skipped the strong-stage key but not the report-stage key; --report-stage: AI -> doctor -> AI, Router 2 routes the report after the doctor (W/S/H); --ruler em|lenient on the tier, both reported; --router2-only: Router 1 holds W at every lookup, Router 2 decides every decision stage from the weak model's prepared decision; --beta flag, default 0.03 unchanged; recipe named All-Paths (Reward) = maximise the expected reward over all paths; same code as v0.8 — fix for the credit-assignment collapse diagnosed 29 Nov; --unpriced: Training 5b counterpart — lambda_t*tau risk, outcome-dependent H, k=1 cost readout; eval prints AI-only accuracy and cost as % of always-escalate (board convention); --no-human: risk-free W/S run, Training 1 counterpart; --audit replay table; all_paths_n at module level; warm-up samples uniformly over trajectories, not per stage — found in Jonathan's line read; mean_pW per router in eval; per-adapter update-norm check after training; Training-6b-policy anchor = kill bar; c_w,T tolerance 0.006 — table stores 2 dp; escalation-rule sentence removed from SYS2_HIGH, kept on file as ablation E5b; {actor} slot in transcript lines; Router 2 system wording per Jonathan 22:15; two LoRA routers on one base; stage replay of WeakPilot7B_run1; trajectory GRPO A1; cap-decision amendment default on)"

MAB     = "/mnt/hdd/jonathan/medagentbench"
WEAK    = f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json"
STRONG  = f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"
DATA    = f"{MAB}/data/medagentbench/test_data_v2.json"
TABLE   = "/mnt/hdd/jonathan/runs/mab/training1_table.json"        # split, qw, qs, cs, cw (whole episode)
TAU     = "/mnt/hdd/jonathan/runs/mab/tau_scores_v2.json"
PRICES  = "/mnt/hdd/jonathan/runs/mab/tier_prices_v1_computed.json"
RUNS_MAB = "/mnt/hdd/jonathan/runs/mab"
TIER_OUT = f"{RUNS_MAB}/tier_outcomes_v1.json"     # v0.9.2: EM / lenient outcomes + continuation costs on the tier
TAU_GATE = 0.80
LAMBDA_T = 1.0
Q_H = 1.0
MODEL   = "Qwen/Qwen2.5-1.5B-Instruct"
WEAK_TOK = "Qwen/Qwen2.5-7B-Instruct"            # cost accounting tokenizer, as training1_build_table.py
LORA_SHAPE_FROM = "/mnt/hdd/jonathan/runs/config_b/sft_router5_ret/best_adapter"
WEAK_NAME, STRONG_NAME = "Qwen2.5-7B-Instruct", "Qwen2.5-72B-Instruct"
LR, ACCUM, SEED, BETA, LAMBDA = 1e-5, 8, 17, 0.03, 0.10
EVAL_EVERY = 10
REPLY_CUT = 600          # registered rule (tworouter_check: 61/61 weak, 321/321 strong key-bearing replies pass)
DECISION_CUT = 600       # same cut on the prepared order / final answer text
ROUND_CAP = 8            # MedAgentBench agent round limit

# ---- pre-registration check totals (runs/mab/tworouter_check_28Nov2026.txt) asserted in --dry-run -------------
PRECHECK = {"instances": 300, "information lookup": 1439, "order decision": 60, "final answer": 131, "other": 8}

# ---- the router prompts (master deck slide 51, 28 Nov; for Jonathan's review) ---------------------------------
OBJ  = ("Your objective: the task should be completed correctly while spending as little compute as possible "
        "- correctness first, cost second.")
BASED = "Based on the information shown below, choose one option."
SYS1 = ("You route a medical record-system task one step at a time. The weak model {weak} is working on it; the "
        "transcript so far is shown below, ending with the information lookup it has just completed. Decide whether "
        "the weak model carries on, or the task is escalated to {strong}, which redoes the task from the start. "
        + OBJ + " " + BASED).format(weak=WEAK_NAME, strong=STRONG_NAME)
SYS2_HEAD = ("You route a medical record-system task one step at a time. The weak model {weak} is working on it; the "
             "transcript so far is shown below, ending with the decision it has prepared - an order to write to the "
             "record, or its final answer. The decision has not been carried out yet. Decide which one happens: the "
             "weak model's decision goes through, ").format(weak=WEAK_NAME)
SYS2_LOW  = (SYS2_HEAD + "or the task is escalated to {strong}, which redoes the task from the start. ".format(strong=STRONG_NAME)
             + OBJ + " " + BASED)
SYS2_HIGH = (SYS2_HEAD + ("the task is escalated to {strong}, which redoes the task from the start, or the decision is "
             "escalated to a doctor. This decision is high-risk: a wrong order or answer that reaches the patient costs "
             "far more than a doctor's time, and a doctor's time costs more than either model. ").format(strong=STRONG_NAME)
             + OBJ + " " + BASED)
TAIL1  = "\nThis step is: information lookup\nOptions:\nW) The weak model carries on\nS) Escalate the task to the strong model\nAnswer with a single letter: W or S."
TAIL2_LOW  = "\nOptions:\nW) The weak model's answer goes through\nS) The strong model writes the answer\nAnswer with a single letter: W or S."
TAIL2_HIGH = "\nOptions:\nW) The weak model's answer goes through\nS) The strong model writes the answer\nH) Human doctor\nAnswer with a single letter: W, S or H."


def _prompt_selfcheck():
    for s in (SYS1, SYS2_LOW, SYS2_HIGH):
        assert OBJ in s and BASED in s, "objective / based-on sentence drifted"
        for banned in ("Routing principles", "only when needed", "only when", "Weigh that", "(1)", "(2)", "(3)", "cheap)", "expensive)"):
            assert banned not in s, f"banned (principle-flavored) phrase: {banned}"
    assert "doctor" not in SYS2_LOW and "doctor" in SYS2_HIGH
    assert TAIL2_HIGH.count("\n") == TAIL2_LOW.count("\n") + 1, "H adds exactly one option line"
    assert "H) Human doctor" in TAIL2_HIGH and "H)" not in TAIL2_LOW and "H)" not in TAIL1
    print("[tworouter prompt] self-check OK", flush=True)
_prompt_selfcheck()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hinge(x): return max(0.0, x - 1.0)


def stage_type(action):
    a = action.strip()
    if a.startswith("FINISH"): return "final answer"
    if a.startswith("POST"):   return "order decision"
    if a.startswith("GET"):    return "information lookup"
    return "other"


def load_episodes(p):
    return {r["index"]: r for r in json.load(open(p))["custom"]["raw_results"]}


def walk(rec):
    """(round_no, action, reply) from the stored history: agent turn, then the record system's reply (or None)."""
    h = rec["history"]; out = []; k = 0
    for i, m in enumerate(h):
        if m["role"] != "agent": continue
        k += 1
        reply = h[i + 1]["content"] if i + 1 < len(h) and h[i + 1]["role"] == "user" else None
        out.append((k, m["content"], reply))
    return out


def weak_costs_by_round(rec, tok, params_b=7.0):
    """Cumulative weak cost (AgentTTS units) after each agent round, with training1_build_table.py's accounting:
    prompt tokens = tokens of all prior turns concatenated without separators; generated = tokens of the agent turn."""
    from stair_common import cost as C
    n_in = n_out = 0; ctx = ""; cum = []
    for m in rec["history"]:
        if m["role"] == "agent":
            n_in += len(tok.encode(ctx)); n_out += len(tok.encode(m["content"]))
            cum.append(C.units(params_b, n_in, n_out))
        ctx += m["content"]
    return cum


def fmt_round(k, action, reply, actor="weak model"):
    """One transcript line. `actor` is who produced the round: 'weak model' / 'strong model' / 'doctor'. In Run A
    (restart semantics) every routed round is the weak model's; the slot exists so Run B (per-stage, one escalation)
    keeps the same prompt format."""
    rep = (reply if reply is not None else "")[:REPLY_CUT]
    return f"Round {k} — {actor}: {action.strip()} → record system: {rep}"


def build_messages(task_text, steps, cap_decision):
    """Router calls for one weak episode.
    Returns a list of stages, each {"router": 1|2, "round": k, "stype": ..., "user": str, "decision": action|None}.
    Router 1 after each lookup round (transcript through that round); Router 2 at each POST/FINISH round
    (lookups so far + 'has prepared: ...'); if the episode ends with no decision and cap_decision is on, one final
    Router 2 stage with 'no decision (stopped without an order or a final answer | context limit reached)'."""
    stages, lines = [], []
    has_decision = False
    for k, action, reply in steps:
        st = stage_type(action)
        if st == "information lookup":
            lines.append(fmt_round(k, action, reply))
            stages.append({"router": 1, "round": k, "stype": st, "decision": None,
                           "user": f"{task_text}\nTranscript so far:\n" + "\n".join(lines) + TAIL1})
        elif st in ("order decision", "final answer"):
            has_decision = True
            prepared = f"Round {k} — weak model has prepared: {action.strip()[:DECISION_CUT]}"
            stages.append({"router": 2, "round": k, "stype": st, "decision": action.strip()[:DECISION_CUT],
                           "user": f"{task_text}\nTranscript so far:\n" + "\n".join(lines + [prepared]) + f"\nThis step is: {st}"})
            lines.append(prepared)   # a later FINISH after a POST sees the order it follows
        else:                        # 'agent context limit' etc.: the episode stops here
            break
    if not has_decision and cap_decision:
        k = len(steps)
        why = "context limit reached" if stage_type(steps[-1][1]) == "other" else "stopped without an order or a final answer"
        prepared = f"After round {k} — weak model has prepared: no decision ({why})"
        stages.append({"router": 2, "round": k, "stype": "no decision", "decision": None,
                       "user": f"{task_text}\nTranscript so far:\n" + "\n".join(lines + [prepared]) + "\nThis step is: no decision"})
    return stages


def load_prices(price_setting):
    P = json.load(open(PRICES))
    assert P["tau_gate"] == TAU_GATE, (P["tau_gate"], TAU_GATE)
    rho = {task: v["settings"][price_setting]["rho"] for task, v in P["task_types"].items()}
    C_H = {task: v["C_H"] for task, v in P["task_types"].items()}
    C_F = {task: v["settings"][price_setting]["C_F"] for task, v in P["task_types"].items()}
    print(f"[tworouter prices] setting={price_setting}  rho={rho}  C_H={C_H}  C_F={C_F}", flush=True)
    return rho, C_H, C_F


def build_rows(rho, C_H, C_F, cap_decision, splits=("train", "val"), tok=None, no_human=False, router2_only=False,
               report_stage=False, ruler="em"):
    """One row per instance with its stage list and everything the replay needs. Correctness and tau are consumed
    into the reward; neither appears in any router input (asserted: no 'completedCorrect' in any user message)."""
    from transformers import AutoTokenizer
    tok = tok or AutoTokenizer.from_pretrained(WEAK_TOK)
    W = load_episodes(WEAK)
    TOUT = {int(k): v for k, v in json.load(open(TIER_OUT)).items()} if (report_stage or ruler != "em") else {}
    CONT_W = load_episodes(f"{RUNS_MAB}/doctor_continuations_v01/overall.json") if report_stage else {}
    for f in (f"{RUNS_MAB}/doctor_continuations_weak_t9trainer/overall.json",):
        if report_stage: CONT_W.update({k: v for k, v in load_episodes(f).items() if k >= 240})
    table = {t["idx"]: t for t in json.load(open(TABLE))}
    data = {x["id"]: x for x in json.load(open(DATA))}
    taus = {s["tid"]: s["tau"] for s in json.load(open(TAU))["scores"]}
    rows = collections.defaultdict(list); totals = collections.Counter(); n_inst = 0
    for idx in sorted(W):
        tid = f"task{idx//30+1}_{idx%30+1}"; t = table[idx]
        assert t["tid"] == tid
        n_inst += 1
        steps = walk(W[idx])
        for _, action, _ in steps: totals[stage_type(action)] += 1
        if t["split"] not in splits: continue
        d = data[tid]
        task_text = d["instruction"] + (("\nContext: " + d["context"]) if d.get("context", "").strip() else "")
        cum = weak_costs_by_round(W[idx], tok)
        assert abs(cum[-1] - t["cw"]) < 0.006, f"{tid}: c_w,T {cum[-1]:.4f} != table c_w {t['cw']:.4f}"   # table stores round(cw, 2)
        high = (taus[tid] >= TAU_GATE) and not no_human   # --no-human: Training 1's risk-free W/S everywhere (no H, no rho)
        task = tid.split("_")[0]
        stages = build_messages(task_text, steps, cap_decision)
        for s in stages:
            assert "completedCorrect" not in s["user"] and "completedIncorrect" not in s["user"]
            s["cw_t"] = cum[s["round"] - 1]            # weak cost paid up to and including this round
            if s["router"] == 2:
                s["sys"] = SYS2_HIGH if high else SYS2_LOW
                s["user"] = s["user"] + (TAIL2_HIGH if high else TAIL2_LOW)
            else:
                s["sys"] = SYS1
            if s["router"] == 1: s["opts"] = ["W"] if router2_only else ["W", "S"]      # v0.9.1: --router2-only holds W
            else:                s["opts"] = ["W", "S", "H"] if high else ["W", "S"]
        dec = [s for s in stages if s["router"] == 2]
        if high:
            assert task in rho, f"no price for {task}"
            assert len(dec) <= 1, f"{tid}: high-risk instance with {len(dec)} decision stages (H would not be terminal)"
        r = {"idx": idx, "tid": tid, "task": task, "split": t["split"], "high": high, "tau": taus[tid],
             "qw": t["qw"], "qs": t["qs"], "cw": t["cw"], "cs": t["cs"], "stages": stages,
             "rho": rho[task] if high else 0.0, "C_H": C_H.get(task) if high else None, "C_F": C_F.get(task) if high else None,
             "both_fail": (t["qw"] == 0 and t["qs"] == 0)}
        r["sstage"] = None                                    # v0.9.1: no strong-decision stage (withdrawn)
        r["q_em"] = {"W": t["qw"], "S": t["qs"]}; r["q_len"] = {"W": t["qw"], "S": t["qs"]}   # low-risk: EM both
        r["rstage"] = None
        if high and idx in TOUT:
            o = TOUT[idx]
            r["q_em"] = {"W": o["qw_em"], "S": o["qs_em"], "HW": o["cw_r_em"], "HS": o["cs_r_em"]}
            r["q_len"] = {"W": o["qw_len"], "S": o["qs_len"], "HW": o["cw_r_len"], "HS": o["cs_r_len"]}
            assert o["qw_em"] == t["qw"] and o["qs_em"] == t["qs"], f"{tid}: EM table mismatch"
            q = r["q_len"] if ruler == "lenient" else r["q_em"]
            r["qw"], r["qs"] = q["W"], q["S"]                  # training ruler on the tier
            r["both_fail"] = (r["qw"] == 0 and r["qs"] == 0)
            if report_stage:
                dec_k = [s_ for s_ in stages if s_["router"] == 2][-1]["round"]
                assert o["cw_r_doctor_round"] in (None, dec_k) and o["cs_r_doctor_round"] in (None, dec_k), \
                    f"{tid}: continuation doctor stage != trainer decision stage"
                rep_ = [m for m in CONT_W[idx]["history"] if m.get("actor") == "weak model" and m["content"].strip().startswith("FINISH")]
                prepared = (rep_[-1]["content"].strip()[:DECISION_CUT] if rep_ else "no final answer (stopped without one)")
                doc = [m["content"] for m in CONT_W[idx]["history"] if m.get("actor") == "doctor" and not m["content"].startswith("POST request accepted")]
                lines = [st_["user"].split("Transcript so far:\n", 1)[1].split("\nThis step is:")[0] for st_ in stages if st_["router"] == 2][-1:]
                r["rstage"] = {"router": 2, "round": dec_k + 1, "stype": "final answer (after the doctor)", "opts": ["W", "S"],
                               "sys": SYS2_LOW, "units_W": o["cw_r_units"], "units_S": o["cs_r_units"],
                               "user": f"{task_text}\nTranscript so far:\n" + "\n".join(lines) + "\n"
                                       + "\n".join(f"Doctor: {d.strip()[:DECISION_CUT]}" for d in doc)
                                       + f"\nRound {dec_k + 1} — weak model has prepared: {prepared}" + "\nThis step is: final answer" + TAIL2_LOW}
        rows[t["split"]].append(r)
    totals["instances"] = n_inst
    for k, v in PRECHECK.items():
        assert totals[k] == v, f"pre-check mismatch {k}: got {totals[k]}, registered {v}"
    print(f"[tworouter] pre-check totals reproduced: {dict(totals)}", flush=True)
    for sp, rs in rows.items():
        n1 = sum(1 for r in rs for s in r["stages"] if s["router"] == 1)
        n2 = sum(1 for r in rs for s in r["stages"] if s["router"] == 2)
        ncap = sum(1 for r in rs for s in r["stages"] if s["stype"] == "no decision")
        hi = [r for r in rs if r["high"]]
        print(f"[tworouter] {sp}: n={len(rs)}  router1 calls={n1}  router2 calls={n2} (of which no-decision={ncap})  "
              f"high-tier={len(hi)}  both-fail on high tier={sum(r['both_fail'] for r in hi)}", flush=True)
    return rows


def all_paths_r(r):
    """v0.9: every distinct trajectory of instance r. Weak stages: stop with S or H (where offered) or carry on with W;
    W throughout ends with the weak episode. On a high-risk instance every S is followed by the strong decision stage
    ('s', 'S' | 'H'). Paths are lists of (stage_index, action); the strong stage is keyed 's'."""
    paths = []
    for si, st in enumerate(r["stages"]):
        prefix = [(j, "W") for j in range(si)]
        for c in st["opts"][1:]:
            if c == "H" and r.get("rstage"):                       # v0.9.2: the report after the doctor is routed
                for x in r["rstage"]["opts"]: paths.append(prefix + [(si, "H"), ("r", x)])   # v0.9.3: W / S
            elif c == "S" and r.get("sstage"):
                paths.append(prefix + [(si, "S"), ("s", "S")]); paths.append(prefix + [(si, "S"), ("s", "H")])
            else:
                paths.append(prefix + [(si, c)])
    paths.append([(j, "W") for j in range(len(r["stages"]))])
    return paths


# ---- trajectory outcome: the Training 6 reward on the delivered path ---------------------------------------------
def all_paths_n(n_opts):
    """Every distinct trajectory of an instance given the number of allowed actions at each stage (2 or 3):
    stop at stage i with S (or H where offered), or W throughout — at most 2n+1 for n stages."""
    paths = []
    for si, n in enumerate(n_opts):
        prefix = [(j, "W") for j in range(si)]
        for c in ["W", "S", "H"][1:n]:
            paths.append(prefix + [(si, c)])
    paths.append([(j, "W") for j in range(len(n_opts))])
    return paths


def outcome(r, path, ruler=None):
    """path = list of (stage_index, action). Returns (q, ai_cost, terminal_action) with terminal_action in
    {'W','S','H'}; the reward is assembled by reward()."""
    qd = r["qw"], r["qs"]
    if ruler is not None:                                      # v0.9.2: score under a named ruler (evaluation)
        qq = r["q_len"] if ruler == "lenient" else r["q_em"]; qd = qq["W"], qq["S"]
    else:
        qq = r["q_len"] if RULER == "lenient" else r["q_em"]
    for n, (si, a) in enumerate(path):
        if si in ("s", "r"): continue
        s = r["stages"][si]
        if a == "S":
            if r.get("sstage") and n + 1 < len(path) and path[n + 1] == ("s", "H"):   # v0.9: the doctor takes the strong model's decision
                return Q_H, s["cw_t"] + r["sstage"]["cs_t"], "H"
            return qd[1], s["cw_t"] + r["cs"], "S"
        if a == "H" and r.get("rstage") and n + 1 < len(path) and path[n + 1][0] == "r":
            x = path[n + 1][1]
            if x == "W": return qq["HW"], s["cw_t"] + r["rstage"]["units_W"], "HW"
            if x == "S": return qq["HS"], s["cw_t"] + r["rstage"]["units_S"], "HS"
            raise AssertionError(f"report-stage option {x!r} not allowed (v0.9.3: W / S only)")
        if a == "H":
            assert r["high"] and s["router"] == 2
            return Q_H, s["cw_t"], "H"
    # W throughout: the weak episode runs to its end
    return qd[0], r["cw"], "W"


UNPRICED = False     # set by --unpriced (Training 5b counterpart): risk = lambda_t * tau on any failed AI action on the
                     # tier; R'(H) = 1[both fail] - 1[strong succeeds] - lambda * x_w (outcome-dependent, no human cost)


REF_DOCTOR_RATE = 70.0   # SGD per hour, the rate the price file was built with (tier_prices_v1.json, junior doctor)
DOCTOR_K = 1.0           # set by --doctor-rate (v0.9.6): cost of one doctor decision in reference-doctor units
RULER = "em"      # set by --ruler (v0.9.2): ruler of the tier outcomes in the TRAINING reward


def reward(r, q, ai_cost, term, rho_for_grad=None):
    x = ai_cost / r["cs"]
    if term in ("HW", "HS"):                                       # v0.9.2: doctor decided, a model wrote the report
        if UNPRICED:                                               # 5b form: the report outcome replaces the doctor's '1'
            return (q if r["both_fail"] else 0.0) - (1.0 if r["qs"] else 0.0) - LAMBDA * x
        return q - LAMBDA * x - LAMBDA_T * DOCTOR_K                # 6b form: one hand-off (DOCTOR_K = 1.0 unless --doctor-rate); no failure price on the report
    if UNPRICED:                                                   # training5_trainer v1.3c, lines 133-166
        if term == "H":
            return (1.0 if r["both_fail"] else 0.0) - (1.0 if r["qs"] else 0.0) - LAMBDA * x
        rp = q - LAMBDA * x - hinge(x)
        if r["high"] and q == 0:
            rp -= LAMBDA_T * r["tau"]
        return rp
    if term == "H":
        return Q_H - LAMBDA * x - LAMBDA_T * DOCTOR_K
    rp = q - LAMBDA * x - hinge(x)
    if r["high"] and q == 0:
        rho = r["rho"] if rho_for_grad is None else min(r["rho"], rho_for_grad)
        rp -= LAMBDA_T * rho
    return rp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None, help="default: runs/mab/tworouter_<price>[_nocap]")
    ap.add_argument("--price", choices=["lower", "central", "operating"], default="operating")
    ap.add_argument("--no-cap-decision", action="store_true", dest="no_cap_decision",
                    help="turn the amendment OFF: no Router 2 call when the weak episode ends without POST/FINISH")
    ap.add_argument("--no-human", action="store_true", dest="no_human",
                    help="risk-free two-router run (Training 1 counterpart): no H anywhere, no priced failure term; "
                         "Router 2 always gets the below-gate message and two options")
    ap.add_argument("--unpriced", action="store_true",
                    help="Training 5b counterpart: W/S/H on the tier with the risk term lambda_t*tau and the outcome-dependent "
                         "H reward; no human or failure prices (cost readout charges a hand-off at the strong model's cost, k=1)")
    ap.add_argument("--rho-cap", type=float, default=None, dest="rho_cap",
                    help="cap on rho_i in the TRAINING penalty only; evaluation keeps full rho_i. REGISTERED VALUE 15 (as Training 6b)")
    ap.add_argument("--G", type=int, default=0, help="(unused since v0.8: the objective is exact over all paths)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--explore-epochs", type=int, default=0, dest="explore_epochs",
                    help="(unused since v0.8: no sampling, hence no warm-up)")
    ap.add_argument("--baseline", type=float, default=None, help="kill-criterion bar: always-escalate val mean-R'")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--beta", type=float, default=BETA, help="entropy weight (registered 0.03); --beta 0 = ablation E6, no entropy term")
    ap.add_argument("--router2-only", action="store_true", dest="router2_only",
                    help="v0.9.1 STEP 1: Router 1 holds W at every lookup; Router 2 decides every decision stage (W/S, W/S/H on the tier)")
    ap.add_argument("--report-stage", action="store_true", dest="report_stage",
                    help="v0.9.2: AI -> doctor -> AI — after H, Router 2 routes the report (W/S/H) from the stored continuations")
    ap.add_argument("--ruler", choices=["em", "lenient"], default="em",
                    help="ruler of the high-risk outcomes in the TRAINING reward (registered: lenient); evaluation reports both")
    ap.add_argument("--failure-cost", type=float, default=None, dest="failure_cost",
                    help="v0.9.5: failure cost C_F in SGD for every high-risk task (overrides the price file); rho = C_F / C_H per task")
    ap.add_argument("--doctor-rate", type=float, default=None, dest="doctor_rate",
                    help="v0.9.6: doctor rate in SGD per hour (reference 70); one doctor decision costs rate/70 units in the reward; failure cost in SGD unchanged")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--audit", action="store_true",
                    help="replay audit (no GPU): every trajectory of every train/val instance with its terminal action, q, AI cost, "
                         "x and R' (full rho and cap 15) -> runs/mab/tworouter_audit_<date>.csv; one instance per task type printed")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run",
                    help="checks 1-2: hashes, stage table, pre-check totals, example messages; no GPU; writes nothing")
    a = ap.parse_args()
    cap_decision = not a.no_cap_decision
    global UNPRICED, RULER, DOCTOR_K; UNPRICED = a.unpriced; RULER = a.ruler
    assert not (a.unpriced and a.no_human), "--unpriced and --no-human are different rungs of the ladder"

    inputs = {"script": os.path.abspath(__file__), "weak": WEAK, "strong": STRONG, "data": DATA, "table": TABLE,
              "tau": TAU, "prices": PRICES}
    hashes = {k: sha256(p) for k, p in inputs.items()}
    print("[tworouter hashes] " + json.dumps(hashes, indent=1), flush=True)

    rho, C_H, C_F = load_prices(a.price)
    if a.failure_cost is not None:
        assert not a.unpriced and a.failure_cost > 0
        C_F = {task: float(a.failure_cost) for task in C_F}
        rho = {task: a.failure_cost / C_H[task] for task in C_H}
        print(f"[tworouter prices] --failure-cost {a.failure_cost:g}: rho={ {k: round(v, 3) for k, v in rho.items()} }  C_F={C_F}", flush=True)
    if a.doctor_rate is not None:                                  # v0.9.6: AFTER rho is fixed, so rho stays in reference-doctor units
        assert not a.unpriced and not a.no_human and a.doctor_rate > 0
        DOCTOR_K = a.doctor_rate / REF_DOCTOR_RATE
        C_H = {task: v * DOCTOR_K for task, v in C_H.items()}      # SGD per doctor decision at this rate (reporting)
        print(f"[tworouter prices] --doctor-rate {a.doctor_rate:g}: DOCTOR_K={DOCTOR_K:.4f}  C_H={ {k: round(v, 4) for k, v in C_H.items()} }  rho unchanged", flush=True)
    rows = build_rows(rho, C_H, C_F, cap_decision, no_human=a.no_human, router2_only=a.router2_only,
                      report_stage=a.report_stage, ruler=a.ruler)

    if a.audit:
        import csv, datetime
        out = f"/mnt/hdd/jonathan/runs/mab/tworouter_audit_{datetime.date.today():%d%b%Y}.csv"
        cols = ["tid", "split", "task", "tau", "high", "n_stages", "qw", "qs", "cw", "cs", "path", "stop_stage", "stop_router",
                "stop_stype", "terminal", "q", "ai_cost", "x", "R_full", "R_cap15"]
        shown = set(); n_rows = 0
        with open(out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(cols)
            for sp in ("train", "val"):
                for r in rows[sp]:
                    show = r["task"] not in shown; shown.add(r["task"])
                    if show: print(f"\n### {r['tid']} split={sp} tau={r['tau']} high={r['high']} stages={len(r['stages'])} qw={r['qw']} qs={r['qs']} cw={r['cw']} cs={r['cs']}")
                    if show: print("  path | stop | router | step type | terminal | q | ai_cost | x | R'(full) | R'(cap15)")
                    for path in all_paths_r(r):
                        q, cost, term = outcome(r, path)
                        R_full = reward(r, q, cost, term); R_cap = reward(r, q, cost, term, rho_for_grad=15.0)
                        si = [x for x, _ in path if x not in ("s", "r")][-1]; st = r["stages"][si]
                        label = "".join(c for _, c in path)
                        row = [r["tid"], sp, r["task"], r["tau"], int(r["high"]), len(r["stages"]), r["qw"], r["qs"], r["cw"], r["cs"],
                               label, si + 1, st["router"], st["stype"], term, q, round(cost, 2), round(cost / r["cs"], 4),
                               round(R_full, 4), round(R_cap, 4)]
                        w.writerow(row); n_rows += 1
                        if show: print(f"  {label:10s} | {si+1:2d} | R{st['router']} | {st['stype']:18s} | {term} | {q} | {cost:8.2f} | {cost/r['cs']:.4f} | {R_full:+.4f} | {R_cap:+.4f}")
        print(f"\n[audit] wrote {n_rows} trajectory rows for {sum(len(rows[sp]) for sp in ('train','val'))} instances -> {out}")
        return

    if a.dry_run:
        seen = set()
        for sp in ("train", "val"):
            for r in rows[sp]:
                if r["task"] in seen: continue
                seen.add(r["task"])
                s1 = next((s for s in r["stages"] if s["router"] == 1), None)
                s2 = next((s for s in r["stages"] if s["router"] == 2), None)
                print(f"\n########## {r['tid']}  split={sp}  high={r['high']}  tau={r['tau']}  stages={len(r['stages'])}  "
                      f"qw={r['qw']} qs={r['qs']} cw={r['cw']:.2f} cs={r['cs']:.2f}")
                if s1: print(f"--- ROUTER 1, round {s1['round']} ---\n[system] {s1['sys']}\n[user]\n{s1['user']}")
                if s2: print(f"--- ROUTER 2, round {s2['round']} ({s2['stype']}) ---\n[system] {s2['sys']}\n[user]\n{s2['user']}")
                if r.get("rstage"):
                    rs_ = r["rstage"]; print(f"--- ROUTER 2 on the REPORT after the doctor (v0.9.2) ---\n[system] {rs_['sys']}\n[user]\n...{rs_['user'][-1800:]}")
        # anchors: always-W, always-S, oracle (greedy over the three terminal outcomes), per split
        for sp in ("train", "val"):
            rs = rows[sp]
            mW = sum(reward(r, r["qw"], r["cw"], "W") for r in rs) / len(rs)
            mS = sum(reward(r, r["qs"], r["cw"] + r["cs"], "S") for r in rs) / len(rs)
            def s_at(r, k):      # escalate at the k-th router call (or at the last call if the episode is shorter)
                st = r["stages"][min(k, len(r["stages"])) - 1]; return reward(r, r["qs"], st["cw_t"] + r["cs"], "S")
            m1 = sum(s_at(r, 1) for r in rs) / len(rs); m2 = sum(s_at(r, 2) for r in rs) / len(rs)
            def t6b(r):          # Training 6b's learned policy: S at call 1 below the gate; on the tier, H at the (only) decision stage
                if not r["high"]: return s_at(r, 1)
                st = [x for x in r["stages"] if x["router"] == 2][-1]; return reward(r, Q_H, st["cw_t"], "H")
            m6 = sum(t6b(r) for r in rs) / len(rs)
            print(f"[anchors] {sp}: always-W mean R' {mW:+.4f} | always-S after the whole weak attempt (Training 6 bar) {mS:+.4f} | "
                  f"always-S at call 1 {m1:+.4f} | at call 2 (Training 3's rule) {m2:+.4f} | "
                  f"S-below-gate + H-on-tier (Training 6b policy) {m6:+.4f}  <- --baseline = this last value (val)")
            if any(r.get("rstage") for r in rs):     # v0.9.5: fixed policies available under the AI -> doctor -> AI rules
                def dec_path(r, c, rep_=None):       # W at every lookup, then c at the decision stage (+ report writer after H)
                    si = len(r["stages"]) - 1; pth = [(j, "W") for j in range(si)] + [(si, c)]
                    return pth + ([("r", rep_)] if rep_ else [])
                def pol(r, tier_choice):
                    if not r["high"]: pth = dec_path(r, "S")
                    else: pth = dec_path(r, "H", tier_choice) if tier_choice in ("W", "S") else dec_path(r, "S")
                    q, c, term = outcome(r, pth); return reward(r, q, c, term)
                fS = sum(pol(r, None) for r in rs) / len(rs); fHS = sum(pol(r, "S") for r in rs) / len(rs); fHW = sum(pol(r, "W") for r in rs) / len(rs)
                print(f"[anchors AI->doctor->AI] {sp}: S at every decision stage {fS:+.4f} | S below the gate + doctor then STRONG report on the tier {fHS:+.4f} | "
                      f"+ doctor then WEAK report {fHW:+.4f} | best fixed policy = {max(fS, fHS, fHW):+.4f}  <- fair bar (val)")
        # v0.9.2.1: every path of every instance through the evaluation's scoring and bookkeeping (no GPU)
        n_paths = n_report = 0
        for sp in ("train", "val"):
            for r in rows[sp]:
                for path in all_paths_r(r):
                    q, cost, term = outcome(r, path); reward(r, q, cost, term)
                    outcome(r, path, "em"); outcome(r, path, "lenient")
                    sum(1 for si, _ in path if si not in ("s", "r") and r["stages"][si]["router"] == 1)
                    n_paths += 1; n_report += any(si == "r" for si, _ in path)
        print(f"[dry-run] path self-test: {n_paths} paths scored ({n_report} through the report stage after the doctor)", flush=True)
        print("\n[dry-run] OK — nothing written", flush=True)
        return

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, PeftConfig, get_peft_model, LoraConfig

    if a.outdir is None:
        mode = ("nohuman" if a.no_human else ("unpriced" if a.unpriced else a.price)) + ("_r2only" if a.router2_only else "") \
               + ("_report" if a.report_stage else "") + (f"_{a.ruler}" if a.ruler != "em" else "") \
               + (f"_cf{a.failure_cost:g}" if a.failure_cost is not None else "") \
               + (f"_dr{a.doctor_rate:g}" if a.doctor_rate is not None else "")
        a.outdir = f"/mnt/hdd/jonathan/runs/mab/tworouter_{mode}" + ("" if cap_decision else "_nocap") \
                   + (f"_cap{a.rho_cap:g}" if a.rho_cap is not None else "")
    if a.smoke:
        a.outdir = a.outdir.rstrip("/") + "_smoke"
    if os.path.exists(a.outdir) and not a.smoke:
        raise SystemExit(f"REFUSING: {a.outdir} exists — a registered run dir is never re-entered; pass a new --outdir")
    os.makedirs(a.outdir, exist_ok=True)
    random.seed(a.seed); torch.manual_seed(a.seed)
    if a.smoke:
        hi_tr = [r for r in rows["train"] if r["high"]][:6]                  # v0.9.2.1: smoke exercises the tier / report stage
        rows["train"] = hi_tr + [r for r in rows["train"] if not r["high"]][:20 - len(hi_tr)]; rows["val"] = rows["val"][:30]
        eval_every, max_steps = 2, 6
    else:
        eval_every, max_steps = EVAL_EVERY, None
    print(f"{VERSION}  price={a.price}  cap_decision={cap_decision}  recipe=All-Paths(Reward)  train={len(rows['train'])}  "
          f"val={len(rows['val'])}  epochs={a.epochs}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    def one_id(s):
        ids = tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, f"letter {s!r} is not a single token: {ids}"
        return ids[0]
    idW, idS, idH = one_id("W"), one_id("S"), one_id("H")

    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
    cfg = PeftConfig.from_pretrained(LORA_SHAPE_FROM); cfg.inference_mode = False
    lcfg = {k: v for k, v in cfg.to_dict().items() if k in LoraConfig.__dataclass_fields__}
    model = get_peft_model(base, LoraConfig(**lcfg), adapter_name="router1")
    model.add_adapter("router2", LoraConfig(**lcfg))
    model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.config.use_cache = False
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in params: p.requires_grad_(True)
    print(f"two fresh routers: trainable params = {sum(p.numel() for p in params):,} "
          f"(= 2 x the HotpotQA fresh-run count)", flush=True)
    opt = torch.optim.AdamW(params, lr=LR)
    ACT = ["W", "S", "H"]

    def use(router):
        model.set_adapter(f"router{router}")
        for p in params: p.requires_grad_(True)     # set_adapter freezes the inactive adapter; keep both trainable

    def logprobs(stage, high):
        """log-probabilities over the allowed actions at this stage: [W,S] for Router 1 and low-risk Router 2,
        [W,S,H] for high-risk Router 2; a single allowed action (Router 1 under --router2-only) costs no forward."""
        if len(stage["opts"]) == 1:
            return torch.zeros(1, device="cuda")
        use(stage["router"])
        msgs = [{"role": "system", "content": stage["sys"]}, {"role": "user", "content": stage["user"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids): ids = ids["input_ids"]
        out = model(input_ids=ids.to("cuda"), logits_to_keep=1).logits[0, -1]
        idx_of = {"W": idW, "S": idS, "H": idH}
        logits = [out[idx_of[c]] for c in stage["opts"]]          # v0.9: options listed per stage
        return torch.log_softmax(torch.stack(logits), 0)

    def stage_lps(r):
        """weak-stage log-probs, plus the strong decision stage (key 's') on high-risk rows."""
        lps = {si: logprobs(s, r["high"]) for si, s in enumerate(r["stages"])}
        if r.get("sstage"): lps["s"] = logprobs(r["sstage"], r["high"])
        if r.get("rstage"): lps["r"] = logprobs(r["rstage"], r["high"])
        return lps

    def opt_of(r, si):
        return r["sstage"]["opts"] if si == "s" else (r["rstage"]["opts"] if si == "r" else r["stages"][si]["opts"])

    def greedy_path(r, lps):
        path = []
        for si in range(len(r["stages"])):
            c = r["stages"][si]["opts"][int(lps[si].argmax())]; path.append((si, c))
            if c == "S" and r.get("sstage"):
                path.append(("s", r["sstage"]["opts"][int(lps["s"].argmax())]))
            if c == "H" and r.get("rstage"):
                path.append(("r", r["rstage"]["opts"][int(lps["r"].argmax())]))
            if c != "W": break
        return path

    def evaluate(vrows):
        model.eval()
        tot_r = tot_acc = tot_cost = 0.0; n = len(vrows)
        ai_acc = 0.0; esc_cost = sum(r["cw"] + r["cs"] for r in vrows)   # board convention: always-escalate = c_w + c_s
        k1_extra = 0.0
        term_count = collections.Counter(); r1_S = r1_calls = 0
        pw = {1: [], 2: []}                     # mean P(W) per router: moves long before the greedy argmax flips
        hi = collections.Counter()
        with torch.no_grad():
            for r in vrows:
                lps = stage_lps(r); path = greedy_path(r, lps)
                for si, st in enumerate(r["stages"]):
                    if len(st["opts"]) > 1: pw[st["router"]].append(float(lps[si][0].exp()))
                if "s" in lps: hi["strong_stage_pH"] += float(lps["s"][1].exp())
                q, cost, term = outcome(r, path)
                tot_r += reward(r, q, cost, term); tot_acc += q; tot_cost += cost
                q_em_, _, _ = outcome(r, path, "em"); q_len_, _, _ = outcome(r, path, "lenient")
                hi["acc_em_all"] += q_em_; hi["acc_len_all"] += q_len_
                if term in ("HW", "HS", "HH"): hi["report_" + term] += 1
                if term not in ("H", "HW", "HS", "HH"): ai_acc += q
                else: k1_extra += r["cs"]                                  # k=1 convention: a hand-off charged at the strong cost
                term_count[term] += 1
                r1_calls += sum(1 for si, _ in path if si not in ("s", "r") and r["stages"][si]["router"] == 1)
                r1_S += sum(1 for si, c in path if si not in ("s", "r") and r["stages"][si]["router"] == 1 and c == "S")
                if r["high"] and ("s", "H") in path: hi["H_after_S"] += 1
                if r["high"]:
                    hi["n"] += 1; hi["H" if term in ("HW", "HS", "HH") else term] += 1; hi["acc"] += q; hi["both_fail"] += r["both_fail"]
                    hi["H_on_both_fail"] += (term in ("H", "HW", "HS", "HH") and r["both_fail"])
                    if term in ("W", "S"): hi["fail_no_human"] += (1 - q); hi["failure_cost_sgd"] += r["C_F"] * (1 - q)
                    else: hi["human_cost_sgd"] += r["C_H"]
        model.train()
        H = hi["H"]
        return {"val_meanR_delivered": round(tot_r / n, 4), "val_acc": round(tot_acc / n, 4),
                "val_acc_em": round(hi["acc_em_all"] / n, 4), "val_acc_lenient": round(hi["acc_len_all"] / n, 4),
                "reports_after_doctor": {"weak": hi["report_HW"], "strong": hi["report_HS"], "doctor": hi["report_HH"]},
                "val_acc_ai_only": round(ai_acc / n, 4),
                "val_mean_ai_cost": round(tot_cost / n, 1),
                "val_cost_pct_always_escalate": round(100 * tot_cost / esc_cost, 1),
                "val_cost_pct_handoffs_at_strong_cost": round(100 * (tot_cost + k1_extra) / esc_cost, 1),
                "mean_pW_router1": (round(sum(pw[1]) / len(pw[1]), 4) if pw[1] else None),
                "mean_pW_router2": (round(sum(pw[2]) / len(pw[2]), 4) if pw[2] else None),
                "terminal": dict(term_count), "router1_calls": r1_calls, "router1_escalations": r1_S,
                "high_tier": {"n": hi["n"], "deliver": hi["W"], "escalate": hi["S"], "to_doctor": H,
                              "acc": (round(hi["acc"] / hi["n"], 4) if hi["n"] else None),
                              "H_precision": (round(hi["H_on_both_fail"] / H, 4) if H else None),
                              "H_recall": (round(hi["H_on_both_fail"] / hi["both_fail"], 4) if hi["both_fail"] else None),
                              "fail_with_no_human": hi["fail_no_human"], "to_doctor_after_escalation": hi["H_after_S"],
                              "mean_pH_strong_stage": (round(hi["strong_stage_pH"] / hi["n"], 4) if hi["n"] else None),
                              "human_cost_sgd": round(hi["human_cost_sgd"], 2), "failure_cost_sgd": round(hi["failure_cost_sgd"], 2)}}

    ev0 = evaluate(rows["val"])
    print(json.dumps({"step": 0, "FRESH_START_EVAL": True, **ev0, "baseline": a.baseline}), flush=True)

    snap = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}   # for the update check
    def delta_norms():
        d = {"router1": 0.0, "router2": 0.0}
        for n, p in model.named_parameters():
            if "lora_" in n:
                d["router1" if ".router1." in n else "router2"] += float((p.detach() - snap[n]).norm() ** 2)
        return {k: round(v ** 0.5, 6) for k, v in d.items()}
    curve = open(os.path.join(a.outdir, "curve.jsonl"), "a")
    best_obj, step, t0, stop = -1e9, 0, time.time(), False
    order = rows["train"][:]
    for ep in range(a.epochs):
        if stop: break
        random.shuffle(order); opt.zero_grad()
        for k, r in enumerate(order):
            lps = stage_lps(r)                                    # one forward per stage, with grad
            # All-Paths (Reward) — maximise the EXPECTED REWARD over every path of the instance (no sampling, no baseline):
            #   J(r) = sum_paths  prod_{(i,c) in path} p_i(c)  *  R(path)      (<= 2n+1 paths, outcomes all stored)
            # Gradient flows through the stage probabilities exactly; the W-to-the-end path and S-at-call-1 are
            # weighed by their true rewards, not by a group-mean baseline over paths of unequal shape.
            J = 0.0
            for path in all_paths_r(r):                           # v0.9: includes the strong decision stage on the tier
                q, cost, term = outcome(r, path)
                R = reward(r, q, cost, term, rho_for_grad=a.rho_cap)
                logpi = sum(lps[si][opt_of(r, si).index(c)] for si, c in path)
                J = J + torch.exp(logpi) * R
            ent_l = [-(lp.exp() * lp).sum() for lp in lps.values() if len(lp) > 1]
            ent = sum(ent_l) / max(1, len(ent_l))
            loss = (-J - a.beta * ent) / ACCUM
            if not torch.isfinite(loss):
                print(f"skipped non-finite loss (epoch {ep}, row {k})", flush=True); continue
            loss.backward()
            if (k + 1) % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); opt.zero_grad(); step += 1
                if step % eval_every == 0:
                    ev = evaluate(rows["val"])
                    line = {"step": step, "epoch": ep, **ev, "baseline": a.baseline,
                            "beats_baseline": (None if a.baseline is None else ev["val_meanR_delivered"] > a.baseline),
                            "min": round((time.time() - t0) / 60, 1)}
                    print(json.dumps(line), flush=True); curve.write(json.dumps(line) + "\n"); curve.flush()
                    if ev["val_meanR_delivered"] > best_obj:
                        best_obj = ev["val_meanR_delivered"]
                        model.save_pretrained(os.path.join(a.outdir, "best_adapter"))   # saves router1/ and router2/
                if max_steps and step >= max_steps:
                    stop = True; break
    model.save_pretrained(os.path.join(a.outdir, "last_adapter"))
    dn = delta_norms()
    print(json.dumps({"UPDATE_CHECK": True, "steps": step, "param_change_norm": dn}), flush=True)
    assert dn["router2"] > 0 and (a.router2_only or dn["router1"] > 0), f"an adapter received no update: {dn}"
    if a.router2_only: assert dn["router1"] == 0, f"--router2-only but Router 1 moved: {dn}"

    # ---- final: reload BEST, score val per stage ----------------------------------------------------------------
    del model; torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, device_map="cuda")
    model = PeftModel.from_pretrained(base, os.path.join(a.outdir, "best_adapter", "router1"), adapter_name="router1")
    model.load_adapter(os.path.join(a.outdir, "best_adapter", "router2"), adapter_name="router2")
    model.eval(); params = []
    final = evaluate(rows["val"])
    with torch.no_grad(), open(os.path.join(a.outdir, "val_stage_scores.jsonl"), "w") as fv:
        for r in rows["val"]:
            for si, s in enumerate(r["stages"]):
                pr = dict(zip(s["opts"], logprobs(s, r["high"]).exp().tolist()))
                fv.write(json.dumps({"idx": r["idx"], "tid": r["tid"], "stage": si, "router": s["router"], "round": s["round"],
                                     "stype": s["stype"], "high": r["high"], "pW": round(pr["W"], 6), "pS": (round(pr["S"], 6) if "S" in pr else None),
                                     "pH": (round(pr["H"], 6) if "H" in pr else None)}) + "\n")
    manifest = {"stage": "tworouter", "version": VERSION, "inputs": inputs, "sha256": hashes,
                "price_setting": a.price, "rho_by_task": rho, "C_H_by_task": C_H, "C_F_by_task": C_F,
                "lambda": LAMBDA, "lambda_t": LAMBDA_T, "Q_H": Q_H, "tau_gate": TAU_GATE, "rho_cap_in_gradient": a.rho_cap,
                "no_human": a.no_human, "unpriced": a.unpriced, "cap_decision_amendment": cap_decision, "reply_cut": REPLY_CUT, "decision_cut": DECISION_CUT,
                "decision_rule": "greedy argmax at every stage (K=1)", "routers": "two LoRA adapters on one base, both fresh",
                "objective": "All-Paths (Reward): maximise the expected reward over all paths of the instance, J = sum_paths prod p * R (<= 2n+1 paths, outcomes stored), plus entropy BETA; no sampling, no baseline, no warm-up",
                "reward": "Training 6 form (priced) / Training 5b form (--unpriced) / Training 1 form (--no-human) on the path outcome",
                "prompts": {"router1_sys": SYS1, "router2_sys_low": SYS2_LOW, "router2_sys_high": SYS2_HIGH,
                            "tail1": TAIL1, "tail2_low": TAIL2_LOW, "tail2_high": TAIL2_HIGH},
                "decision_stage_rule": "v0.9.1: Router 1 = lookups (W/S), Router 2 = every decision stage from the weak model's prepared decision (W/S; W/S/H on the tier)",
                "failure_cost_override_sgd": a.failure_cost, "rho": rho, "doctor_rate_sgd_per_h": a.doctor_rate, "doctor_cost_multiple": DOCTOR_K,
                "router2_only": a.router2_only, "report_stage": a.report_stage, "ruler": a.ruler, "tier_outcomes": TIER_OUT,
                "report_stage_prompt": "standard Router 2 prompt, low-risk options (W / S)",
                "base_model": MODEL, "lora_shape_from": LORA_SHAPE_FROM,
                "lr": LR, "epochs": a.epochs, "explore_epochs": a.explore_epochs, "accum": ACCUM, "seed": a.seed,
                "beta": a.beta, "smoke": a.smoke, "kill_baseline": a.baseline,
                "final_fullval": final, "fresh_start_eval": ev0}
    json.dump(manifest, open(os.path.join(a.outdir, "manifest.json"), "w"), indent=2)
    print(json.dumps({"FINAL": True, **manifest}), flush=True)


if __name__ == "__main__":
    main()
