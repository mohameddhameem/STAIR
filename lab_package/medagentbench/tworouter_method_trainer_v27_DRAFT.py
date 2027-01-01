#!/usr/bin/env python3
# =============================================================================
# tworouter_method_trainer_v26_DRAFT.py — VERSION: v2.6 DRAFT 2026-12-25 (for Jonathan's line-by-line validation; NOT yet run)
# v2.6 = v2.5 (596076c9c22c, left unchanged) plus ONE option; without it the behaviour is v2.5's:
#   --low-risk-penalty P   Jonathan, 25 Dec 14:08 and 14:10: "We may give more penalty for wrong selection"; "I want to test
#                   candidate C". TRAINING REWARD ONLY. On a LOW-RISK instance, a route whose final answer is wrong under the
#                   training ruler gets P reward points taken off, in addition to not earning the accuracy point.
#                   Why: on low-risk tasks the right model wins by about 0.95 points per instance (referral: +0.925 against
#                   -0.025), while a failed high-risk decision counts 15 in the gradient; the low-risk choices are learned
#                   slowly and move with the high-risk learning (logs of 25 Dec).
#                   NOT changed: high-risk instances, the bar, the validation figures, checkpoint selection and the held-out
#                   read - they use the reward as before. Works with and without --grpo.
#                   Places changed: R_of (one new argument, two lines), the two training lines that call it, one option, a
#                   table printed before training, the manifest (one key), the version text.
# (v2.5 header follows)
# tworouter_method_trainer_v24_DRAFT.py — VERSION: v2.4 DRAFT 2026-12-16 (for Jonathan's line-by-line validation; NOT yet run)
# v2.4 = v2.2 (cd43a88fb73d, left unchanged) plus ONE option; without it the behaviour is v2.2's:
#   --expected-failure  Jonathan, 15 Dec 19:54: "let's go for option a". TRAINING REWARD ONLY. For a high-risk decision that
#                   stays with a model (the route does not go to the doctor), the failure term of the reward is no longer
#                   "the failure price if THIS instance failed, else nothing" but
#                       failure price x FAILURE RATE of the same kind of route on the OTHER training instances of the task
#                   (same task type, same lookup choice, same decision executor, same report choice; the instance itself is
#                   left out). The accuracy term, the AI cost terms and the doctor's reward are unchanged. The failure price
#                   is the one already used in training (limited by --rho-cap when given). The rule this implies:
#                   escalate when failure rate x failure cost exceeds the doctor cost. The router still decides.
#                   NOT changed: the bar, the validation figures, checkpoint selection and the held-out read - they use
#                   each instance's own outcome and the real price, as before. Works with and without --grpo.
# (v2.2 header follows)
# v2.2 DRAFT 2026-12-12:
# ROUTING LEVEL: stage-level (weak model first at every stage, at most two executions per stage; path tree of v2.0).
# v2.2 = v2.1 (8ef15502edbc, left unchanged) plus ONE option; without it the behaviour is v2.1's (All-Paths):
#   --grpo [--G 8]  Jonathan, 12 Dec 04:28: "can we do GRPO for both one router and two routers?" GRPO (Reward) on the SAME
#                   path tree, prompts and reward. Per training instance: G routes are SAMPLED from the router's current
#                   probabilities (a route = one choice at every stage that has one); advantage of a route = its reward
#                   minus the mean reward of the group (Amendment A1 of the registered GRPO: no division by the standard
#                   deviation); loss = -(sum of advantage x log-probability of the route) / G - beta x entropy.
#                   All-Paths computes the expected reward over ALL routes exactly; GRPO estimates it from G samples.
#                   Works with --one-router (one adapter) and without (two adapters). Evaluation, bar and read unchanged.
# (v2.1 header follows)
# v2.1 = v2.0 (36e8cac1daba, left unchanged) plus ONE option; without it the behaviour is v2.0's:
#   --one-router   Jonathan, 11 Dec 21:54: "we should train one router with our routing method". ONE adapter answers
#                  every stage - lookup, decision and report - with the same prompts, the same path tree and the same
#                  reward as the two routers. Only the number of routers differs (and so the trainable parameters:
#                  one adapter instead of two). The second adapter is created but never used or updated.
# (v2.0 header follows)
# v2.0 = v1.6 with the path tree rebuilt on the routing method as restated by Jonathan on 11 Dec 15:37:
#   "weak model first and then strong model. Maximum two executions per stage" (weak + strong, or weak + human at a
#   high-risk decision stage). Until v1.6 "the strong model takes the decision" was the strong model's whole own attempt
#   (a restart of the task), also offered after the weak model's last round where it had reached no decision.
#   M1  An escalated decision is ONE step of the strong model, taken from its stored attempt and charged as that step:
#         - no lookup before the decision (the strong model's own first step is an order or a final answer): exact;
#         - after the strong model's lookup: its own next step (exact where that lookup is its own first step);
#         - after ONE answered lookup of the weak model: its own final step is used (APPROXIMATION A2: the strong model
#           is assumed to answer from the weak model's lookup as from its own; to be replaced by generated steps).
#       If that step is an order, the next stage is the report: the weak model attempts it and Router 1 keeps it or
#       escalates it (experiment 2); every execution is charged once.
#   M2  Where no such single step is stored (the strong model's next step would be another lookup; a decision reached
#       after rejected lookups only), the strong option is NOT offered at that stage.
#   M3  "No decision" (the weak model used its rounds without an order or a final answer) is the weak model's failed
#       attempt at the decision stage: it can be kept (the task fails) or, on a high-risk task, escalated to the
#       doctor (weak + human). The strong option there - a restart of the task - is removed.
#   M4  Report after the doctor escalated to the strong model: the weak model's attempt is charged as well.
#   Unchanged: prompts except one phrase of Router 2 (NEW_S), reward, optimiser, the first-lookup limit of Router 1.
# (v1.6 header follows)
# v1.6 = v1.5 (left unchanged for the runs in progress) plus the two corrections of the diagnosis of 11 Dec 08:54
#   (Jonathan 10:44: "let's test with two corrections"); with neither option the behaviour is v1.5's:
#   --penalty-ref escalate   CORRECTION 1: the cost penalty starts above the cost of always-escalate (weak attempt +
#                            strong attempt) instead of above the strong model alone. Under weak-first every escalation
#                            costs more than the strong model alone, so the registered penalty hit every escalation.
#   --lookup-outcomes v2     CORRECTION 2: after a strong lookup the weak model continues with the hand-over text
#                            (lookup_outcomes_v2.json, built from tworouter_lookup_form_DRAFT.py)
# (v1.5 header follows)
# v1.5 = v1.4 (tworouter_design_trainer_DRAFT.py, sha 69f5de9e3c93, left unchanged for the runs in progress) plus two
#   options for the summary table's remaining rows; with neither option the behaviour is v1.4's:
#   --doctor-completes  AI -> Human -> Human: the doctor's decision ends the task (no report stage after the doctor)
#   --unpriced          without failure and human costs: the reward of Training 5b (T's --unpriced form), no prices
# EXPERIMENT 3 of the plan: two routers under the design decided on 9 Dec 2026, human escalation, priced.
#   Routing method (Jonathan, 9 Dec 18:25): weak model first at every stage; the router keeps the weak model's result
#   or escalates; the downstream stage receives the upstream RESULT.
#   Router 1 = every stage except the decision stage: lookups and the report (weak / strong).
#   Router 2 = the decision stage only (weak / strong; weak / strong / doctor when high-risk).
# This file is a layer on tworouter_trainer_v097_DRAFT.py (imported as T): the weak episodes, stage table, costs,
# prices, reward formula and the report after the doctor are T's, unchanged. What this file adds:
#   (a) Router 1 has a real choice at the FIRST lookup: keep the weak model's lookup, or escalate that one lookup to
#       the strong model; the strong model's result is passed on and the weak model prepares the next step from it
#       (lookup_outcomes_v1.json, built 9 Dec; the strong model is not shown the weak model's failed attempt).
#       Later lookups stay with the weak model (no stored outcome for escalating them) — stated limit.
#   (b) Router 1 routes the report: after the doctor's decision (stored hand-over runs of 8-9 Dec) and after the
#       strong model's order (experiment 2, report_after_order_weak_v01).
#   (c) prompts reworded for (a) and (b); everything else is T's text.
# v1.1 (Jonathan 9 Dec 19:06): at the report after the doctor, Router 1 is shown the decision and the upstream result only
#   (the doctor's lines and the prepared report), not the weak model's lookups - the routing method, no reason to show more.
# Stored-outcome approximations, each printed in the dry run:
#   - "strong model takes the decision" is scored by the strong model's own stored attempt (after a strong first
#     lookup this is exact where the strong lookup equals the first turn of that attempt; counted in the dry run).
#   - the report after the doctor uses the stored reports (generated with the weak model's own lookups in view) also
#     when the first lookup was the strong model's.
#   - a weak model's own final answer after its own order has no stored alternative: the weak model keeps it.
# Objective, optimiser, LoRA shape, seed handling: as T (All-Paths (Reward): expected reward over all paths).
# USAGE (dry run, no GPU, writes nothing):
#   <slr-env python> tworouter_design_trainer_DRAFT.py --dry-run
# =============================================================================
import os, sys, json, time, random, argparse, collections, itertools
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_trainer_v097_DRAFT as T

# v2.7 (1 Jan 2027, decided by Jonathan 15:56: the cost-weight ablation on MedAgentBench): ONE new option, --lam, the cost
# weight of the reward (the reward's "LAMBDA": reward = correctness - LAMBDA x route cost / strong model alone - ...).
# Default 0.10, the registered value; without the option this file trains exactly as v2.6. Nothing else is changed.
VERSION = "tworouter_method_trainer v2.7 DRAFT 2027-01-01 (v2.6 + --lam: the cost weight of the reward, default 0.10 = v2.6) | was: v2.6 DRAFT 2026-12-25 (v2.5 + --low-risk-penalty: points taken off a wrong low-risk answer, training only; v2.4 + --price-weak / --price-strong: cost by price per token; v2.2 + --expected-failure; v2.1 + --grpo; routing method: at most two executions per stage, no task restart; two routers by stage type: Router 1 lookups + report, Router 2 decision; first-lookup escalation from lookup_outcomes_v1; report after the strong model's order from experiment 2; layer on tworouter_trainer v0.9.7)"
RUNS = T.RUNS_MAB
LOOKUP_OUT = f"{RUNS}/lookup_outcomes_v1.json"      # --lookup-outcomes v2 -> lookup_outcomes_v2.json
PENALTY_REF = "strong"                                # --penalty-ref escalate (v1.6, correction 1)
REPORT_AFTER_ORDER = f"{RUNS}/report_after_order_weak_v01/overall.json"

# ---- prompt wording changed by the design (everything else is T's text) ------------------------------------------
OLD_S = "which redoes the task from the start"
SYS1_LOOKUP = ("You route a medical record-system task one step at a time. The weak model {weak} is working on it; the "
               "transcript so far is shown below, ending with the information lookup it has just completed. Decide whether "
               "the weak model's lookup is kept and the weak model carries on, or this lookup is escalated to {strong}: "
               "the strong model does this one lookup, its result is passed to the next step, and the weak model continues "
               "from that result. " + T.OBJ + " " + T.BASED).format(weak=T.WEAK_NAME, strong=T.STRONG_NAME)
TAIL1_LOOKUP = ("\nThis step is: information lookup\nOptions:\nW) The weak model's lookup is kept\n"
                "S) Escalate this lookup to the strong model\nAnswer with a single letter: W or S.")
NEW_S = "which takes this one step using the results of the earlier steps; the next step starts with the weak model again"
SYS1_REPORT = ("You route a medical record-system task one step at a time. The decision for this task has been taken; "
               "it is shown below with the results of the earlier steps. The weak model {weak} has prepared the report "
               "(the final answer). Decide whether the weak model's report goes through, or the report is escalated to "
               "{strong}, which writes it using the results of the earlier steps. " + T.OBJ + " " + T.BASED
               ).format(weak=T.WEAK_NAME, strong=T.STRONG_NAME)
TAIL1_REPORT = ("\nOptions:\nW) The weak model's report goes through\nS) The strong model writes the report\n"
                "Answer with a single letter: W or S.")


def units(params_b, usage):
    from stair_common import cost as C
    us = usage if isinstance(usage, list) else [usage]
    return round(sum(C.units(params_b, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)) for u in us if u), 3)


def leaf(q_em, q_len, cost, doctor, lookup, dec, rep):
    return {"q_em": q_em, "q_len": q_len, "cost": cost, "doctor": doctor, "lookup": lookup, "dec": dec, "rep": rep}


def extend_rows(rows, need_report_after_order=True, fix_router1=False, fix_router2=False, doctor_completes=False):
    """Adds to every row of T.build_rows: the first-lookup choice (r['lk'], r['b']), the report after the strong
    model's order (r['ro']) and Router 1 on the report after the doctor (r['rstage'] re-pointed)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.WEAK_TOK)
    LO = {int(k): v for k, v in json.load(open(LOOKUP_OUT)).items()}
    SOWN = T.load_episodes(T.STRONG); WOWN = T.load_episodes(T.WEAK)
    KIND = {"final answer": "F", "order decision": "P", "information lookup": "G"}
    RO = {}
    if os.path.exists(REPORT_AFTER_ORDER):
        RO = {x["index"]: x for x in json.load(open(REPORT_AFTER_ORDER))["custom"]["raw_results"]}
    elif need_report_after_order:
        raise SystemExit(f"REFUSING: {REPORT_AFTER_ORDER} is missing (experiment 2) - Router 1 cannot be trained on the report after an order")
    data = {x["id"]: x for x in json.load(open(T.DATA))}
    c = collections.Counter(); c["report_after_order_file"] = int(bool(RO))
    for sp, rs in rows.items():
        for r in rs:
            idx, st = r["idx"], r["stages"]; d = data[r["tid"]]
            task_text = d["instruction"] + (("\nContext: " + d["context"]) if d.get("context", "").strip() else "")
            c[f"{sp} instances"] += 1
            # Router 2 wording: the strong model uses the upstream results
            seen_order = False
            for s in st:
                if s["router"] == 2:
                    assert OLD_S in s["sys"]; s["sys"] = s["sys"].replace(OLD_S, NEW_S)
                    if seen_order and s["stype"] == "final answer":          # the weak model's own report after its own order
                        s["opts"] = ["W"]; c[f"{sp} weak report after its own order (kept, no stored alternative)"] += 1
                    seen_order = seen_order or s["stype"] == "order decision"
            # (a) the first lookup
            r["lk"] = False; r["b"] = None
            if st and st[0]["router"] == 1 and idx in LO:
                lo = LO[idx]; s0 = st[0]
                assert s0["round"] == 1 and s0["user"].endswith(T.TAIL1)
                s0["sys"] = SYS1_LOOKUP; s0["user"] = s0["user"][:-len(T.TAIL1)] + TAIL1_LOOKUP; s0["opts"] = ["W", "S"]
                prepared = lo["weak_prepared"]
                stype = T.stage_type(prepared) if prepared else "no decision"
                if stype not in ("order decision", "final answer"): stype = "no decision"
                ptxt = prepared.strip()[:T.DECISION_CUT] if stype != "no decision" else "no decision (stopped without an order or a final answer)"
                user = (f"{task_text}\nTranscript so far:\n" + T.fmt_round(1, lo["strong_action"], lo["strong_reply"], actor="strong model")
                        + f"\nRound 2 — weak model has prepared: {ptxt}\nThis step is: {stype}"
                        + (T.TAIL2_HIGH if r["high"] else T.TAIL2_LOW))
                assert "completedCorrect" not in user and "completedIncorrect" not in user
                r["b"] = {"router": 2, "round": 2, "stype": stype, "opts": ["W", "S", "H"] if r["high"] else ["W", "S"],
                          "sys": (T.SYS2_HIGH if r["high"] else T.SYS2_LOW).replace(OLD_S, NEW_S), "user": user,
                          "pre": s0["cw_t"] + lo["units_S_lookup"] + lo["units_W_cont"],     # weak lookup + strong lookup + weak's prepared step
                          "q_em": lo["q_em"], "q_len": lo["q_len"]}
                r["lk"] = True; c[f"{sp} first-lookup choice"] += 1
                c[f"{sp} strong lookup = first turn of the strong model's own attempt"] += bool(lo["strong_same_first_turn"])
            # (b) the report after the doctor: Router 1
            if r.get("rstage"):
                rs_ = r["rstage"]; old_tail = "\nThis step is: final answer" + T.TAIL2_LOW
                assert rs_["user"].endswith(old_tail)
                head, rest = rs_["user"][:-len(old_tail)].split("Transcript so far:\n", 1)
                i = rest.index("\nDoctor: ")                 # v1.1: the report router sees the decision and the upstream result only,
                rs_["user"] = head + "Transcript so far:\n" + rest[i + 1:] + "\nThis step is: report" + TAIL1_REPORT   # not the weak model's lookups
                rs_["sys"] = SYS1_REPORT; rs_["router"] = 1; rs_["stype"] = "report (after the doctor)"
                c[f"{sp} report after the doctor"] += 1
            # (b) the report after the strong model's order: Router 1
            r["ro"] = None
            if idx in RO:
                x = RO[idx]; h = x["history"]; nb = x["rounds_before"]
                cum = T.weak_costs_by_round(SOWN[idx], tok, params_b=72.0)      # the strong model's own attempt, cost by round
                c["max |strong cost by round - table|"] = max(c["max |strong cost by round - table|"], int(round(abs(cum[-1] - r["cs"]))))
                lines = []; k = 0
                for j, m in enumerate(h):
                    if m["role"] != "agent" or m.get("actor") != "strong model": continue
                    k += 1
                    reply = h[j + 1]["content"].split(" Guideline:")[0] if j + 1 < len(h) and h[j + 1]["role"] == "user" else None
                    lines.append(T.fmt_round(k, m["content"], reply, actor="strong model"))
                assert k == nb, f"{r['tid']}: strong rounds before the report {k} != {nb}"
                wk = [m["content"].strip() for m in h if m.get("actor") == "weak model" and m["content"].strip().startswith("FINISH")]
                prepared = wk[-1][:T.DECISION_CUT] if wk else "no final answer (stopped without one)"
                user = (f"{task_text}\nTranscript so far:\n" + "\n".join(lines) + f"\nRound {nb + 1} — weak model has prepared: {prepared}"
                        + "\nThis step is: report" + TAIL1_REPORT)
                assert "completedCorrect" not in user and "completedIncorrect" not in user
                q = int(x["status"] == "completedCorrect")
                r["ro"] = {"router": 1, "round": nb + 1, "stype": "report (after the strong model's order)", "opts": ["W", "S"],
                           "sys": SYS1_REPORT, "user": user, "cs_order": cum[nb - 1], "u_rep": units(7.0, x["usage"]), "q_em": q, "q_len": q}
                c[f"{sp} report after the strong model's order"] += 1
            # v2.0 (M1-M3): which single step of the strong model stands behind "S" at each decision stage
            r["s_seq"] = [KIND.get(T.stage_type(a), "x") for _, a, _ in T.walk(SOWN[idx])]
            r["s_cum"] = T.weak_costs_by_round(SOWN[idx], tok, params_b=72.0)
            c["max |strong cost by round - table| (all instances)"] = max(c["max |strong cost by round - table| (all instances)"], int(round(abs(r["s_cum"][-1] - r["cs"]))))
            ww = T.walk(WOWN[idx])
            def strong_from(nb):                              # the stored steps of the strong model from step nb on, if usable
                ks = r["s_seq"][nb:]
                return nb if (ks == ["F"] or (ks == ["P", "F"] and r["ro"] is not None)) else None
            def settle(n, nb, label):
                n["sfrom"] = nb
                if "S" not in n["opts"]: return
                if nb is None: n["opts"] = [o_ for o_ in n["opts"] if o_ != "S"]; c[f"{sp} decision stage, strong step NOT offered: {label}"] += 1
                else: c[f"{sp} decision stage, strong step offered: {label}"] += 1
            for s in st:
                if s["router"] != 2 or len(s["opts"]) == 1: continue
                if s["stype"] == "no decision": settle(s, None, "weak model reached no decision (M3)"); continue
                before = [(a_, rp) for k_, a_, rp in ww if k_ < s["round"]]
                if not before: settle(s, strong_from(0), "no lookup before it" if strong_from(0) is not None else "no lookup before it, strong model's first step is not a decision")
                elif len(before) == 1 and before[0][1] and before[0][1].startswith("Here is the response") and r["s_seq"][:1] == ["G"]:
                    settle(s, strong_from(1), "after one answered weak lookup (approximation A2)" if strong_from(1) is not None else "after one answered weak lookup, no single stored step")
                else: settle(s, None, "after rejected or several weak lookups (M2)")
            if r["b"]:
                if r["b"]["stype"] == "no decision": settle(r["b"], None, "after the strong lookup the weak model reached no decision (M3)")
                else:
                    nb = strong_from(1) if (LO[idx]["strong_same_first_turn"] and r["s_seq"][:1] == ["G"]) else None
                    settle(r["b"], nb, "after the strong lookup" if nb is not None else "after the strong lookup, strong model's next step is not a decision (M2)")
                c["max |stored strong lookup cost - first step of its own attempt|"] = max(c["max |stored strong lookup cost - first step of its own attempt|"], int(round(abs(LO[idx]["units_S_lookup"] - r["s_cum"][0]))))
            if r["high"] and not any("H" in n_["opts"] for n_ in ([s for s in st if s["router"] == 2] + ([r["b"]] if r["b"] else []))):
                c[f"{sp} high-risk instance with no stage that offers the doctor"] += 1
            if doctor_completes and r.get("rstage"):         # v1.5: AI -> Human -> Human - the doctor's decision ends the task
                r["rstage"] = None; c[f"{sp} doctor completes the task (no report after the doctor)"] += 1
            # v1.4 ablations: one router's choice removed
            if fix_router1:                                   # Router 1 has no choice: the weak model does every lookup and writes every report
                if r["lk"]: st[0]["opts"] = ["W"]; r["lk"] = False; r["b"] = None
                if r.get("rstage"): r["rstage"]["opts"] = ["W"]
                if r["ro"]: r["ro"]["opts"] = ["W"]
            if fix_router2:                                   # Router 2 has no choice: doctor on a high-risk decision, strong model otherwise
                fixed = ["H"] if r["high"] else ["S"]
                for s in st:
                    if s["router"] == 2 and len(s["opts"]) > 1: s["opts"] = list(fixed)
                if r["b"]: r["b"]["opts"] = list(fixed)
    return c


def node(r, key):
    return r["b"] if key == "b" else (r["ro"] if key == "ro" else (r["rstage"] if key == "r" else r["stages"][key]))


def nodes_of(r):
    ks = [si for si, s in enumerate(r["stages"]) if len(s["opts"]) > 1]
    return ks + [k for k in ("b", "ro", "r") if node_exists(r, k) and len(node(r, k)["opts"]) > 1]


def node_exists(r, key):
    return (r["b"] if key == "b" else (r["ro"] if key == "ro" else r.get("rstage"))) is not None


def apply_weak_cost_factor(rows, f, lookup_out):
    """v2.5, cost by price per token. Every cost of the weak model is multiplied by f = (weak price / 7B) / (strong price / 72B);
    the strong model's costs stay as they are. A cost in units is tokens x model size, so after this every ratio of costs
    (a route against the strong attempt, against always-escalate) is the ratio of the prices paid. The weak model is charged
    in five places of the tree: the whole weak attempt (cw), the weak attempt up to a stage (cw_t), the weak report after the
    strong model's order (u_rep), the weak report after the doctor (units_W), and inside b['pre'], which also holds the strong
    model's first lookup (units_S_lookup, not scaled)."""
    LO = {int(k): v for k, v in json.load(open(lookup_out)).items()}
    n = 0
    for split in rows.values():
        for r in split:
            assert "_weak_cost_factor" not in r, f"{r['tid']}: the weak-cost factor was applied twice"
            r["_weak_cost_factor"] = f; n += 1
            r["cw"] *= f
            for s in r["stages"]: s["cw_t"] *= f
            if r.get("ro"): r["ro"]["u_rep"] *= f
            if r.get("rstage"): r["rstage"]["units_W"] *= f
            if r.get("b"): r["b"]["pre"] = f * r["b"]["pre"] - (f - 1.0) * LO[r["idx"]]["units_S_lookup"]
    return n


def tree(r):
    """Every path of the instance under the design, as (path, leaf); path = list of (node key, action) over the
    nodes that offer a choice. A node with a single option (a fixed router, v1.4) is followed but not listed."""
    st = r["stages"]; qe, ql = r["q_em"], r["q_len"]
    add = lambda p, key, a: (p + [(key, a)]) if len(node(r, key)["opts"]) > 1 else p

    def decision(prefix, key, pre, lookup, weak_branch):
        out = []
        for a in node(r, key)["opts"]:
            p = add(prefix, key, a)
            if a == "W":
                out += weak_branch(p)
            elif a == "S":                                   # v2.0 (M1): ONE step of the strong model, charged as that step
                nb = node(r, key)["sfrom"]; assert nb is not None, f"{r['tid']}: strong step offered without a stored step"
                cum = r["s_cum"]; step = lambda j: cum[j] - (cum[j - 1] if j else 0.0)
                if r["s_seq"][nb:] == ["F"]:                 # the strong model's step is the final answer: the task ends
                    out.append((p, leaf(qe["S"], ql["S"], pre + step(nb), False, lookup, "S", None)))
                else:                                        # its step is an order: next stage = report, weak first, Router 1
                    o = r["ro"]; assert r["s_seq"][nb:] == ["P", "F"] and o is not None
                    for a2 in o["opts"]:
                        c2 = pre + step(nb) + o["u_rep"]     # strong order + the weak model's report attempt
                        out.append((add(p, "ro", a2), leaf(o["q_em"], o["q_len"], c2, False, lookup, "S", "W") if a2 == "W"
                                    else leaf(qe["S"], ql["S"], c2 + step(nb + 1), False, lookup, "S", "S")))
            else:                                            # H: the doctor takes the decision, then the report
                assert a == "H" and r["high"]
                if r.get("rstage"):
                    rs_ = r["rstage"]
                    for a2 in rs_["opts"]:
                        out.append((add(p, "r", a2), leaf(qe["H" + a2], ql["H" + a2], pre + rs_["units_W"] + (rs_["units_S"] if a2 == "S" else 0.0), True, lookup, "H", a2)))   # v2.0 (M4)
                else:
                    out.append((p, leaf(T.Q_H, T.Q_H, pre, True, lookup, "H", None)))
        return out

    def weak_from(prefix, si, lookup):
        while si < len(st) and st[si]["opts"] == ["W"]: si += 1         # held stages: the weak model carries on, no node
        if si == len(st):
            return [(prefix, leaf(qe["W"], ql["W"], r["cw"], False, lookup, "W", None))]
        s = st[si]; assert s["router"] == 2, f"{r['tid']}: unexpected choice at a lookup after the first"
        return decision(prefix, si, s["cw_t"], lookup, lambda p: weak_from(p, si + 1, lookup))

    if not r["lk"]:
        return weak_from([], 0, None)
    b = r["b"]
    return (weak_from([(0, "W")], 1, "W")
            + decision([(0, "S")], "b", b["pre"], "S", lambda p: [(p, leaf(b["q_em"], b["q_len"], b["pre"], False, "S", "W", None))]))


def route_kind(r, lf):                                     # v2.4: the kind of route a failure rate is counted over
    return (r["task"], lf["lookup"], lf["dec"], lf["rep"])


def expected_failure_table(train_rows, ruler):
    """v2.4 (--expected-failure): for every high-risk training instance and every route that stays with a model,
    the failure rate of the same kind of route on the OTHER high-risk training instances of the same task.
    Returns {tid: {route kind: rate}}. A route kind no other instance has keeps the instance's own outcome."""
    fails = collections.defaultdict(dict)                  # route kind -> {tid: 1 if that route failed on the instance}
    for r in train_rows:
        if not r["high"]: continue
        for _, lf in tree(r):
            if lf["doctor"]: continue
            q = lf["q_len"] if ruler == "lenient" else lf["q_em"]
            fails[route_kind(r, lf)][r["tid"]] = 0 if q else 1
    table = collections.defaultdict(dict)
    for kind, by_tid in fails.items():
        for tid, own in by_tid.items():
            others = [f for t, f in by_tid.items() if t != tid]
            table[tid][kind] = (sum(others) / len(others)) if others else float(own)
    return dict(table), {" | ".join(str(x) for x in k): f"{sum(v.values())} of {len(v)}" for k, v in sorted(fails.items(), key=str)}


def R_of(r, lf, ruler=None, rho_for_grad=None, pf=None, lowpen=None):
    q = lf["q_len"] if (ruler or T.RULER) == "lenient" else lf["q_em"]
    R = T.reward(r, q, lf["cost"], "HW" if (lf["doctor"] and lf["rep"]) else ("H" if lf["doctor"] else "S"), rho_for_grad=rho_for_grad)
    if pf is not None and r["high"] and not lf["doctor"] and r["tid"] in pf:      # v2.4: expected failure term (training only)
        rho = r["rho"] if rho_for_grad is None else min(r["rho"], rho_for_grad)   # the failure price T.reward uses
        if q == 0: R += T.LAMBDA_T * rho                                          # take out T.reward's own-outcome term
        R -= T.LAMBDA_T * rho * pf[r["tid"]][route_kind(r, lf)]                   # put in price x failure rate of the route kind
    if PENALTY_REF == "escalate" and not lf["doctor"]:     # v1.6: T's penalty max(0, x - 1) is replaced by max(0, x - x_escalate),
        x = lf["cost"] / r["cs"]                           # x_escalate = (weak attempt + strong attempt) / strong attempt
        R += T.hinge(x) - max(0.0, x - (r["cw"] + r["cs"]) / r["cs"])
    if lowpen is not None and not r["high"] and q == 0:    # v2.6 (training only): a wrong low-risk answer costs lowpen points more
        R -= lowpen
    return R


def fixed_policy_leaf(r, lk, low, tier, rep):
    """The leaf reached when Router 1 answers `lk` at the first lookup and `rep` at a report, and Router 2 answers
    `low` (low risk) or `tier` (high risk) at a decision."""
    for path, lf in tree(r):
        ok = True
        for key, a in path:
            n = node(r, key)
            want = (rep if key in ("ro", "r") else (lk if n["router"] == 1 else (tier if r["high"] else low)))
            if want not in n["opts"]: want = "S" if "S" in n["opts"] else "W"      # v2.0: the strong step is not offered at every stage
            ok = ok and a == want
        if ok: return lf
    raise AssertionError(f"{r['tid']}: no path for policy {(lk, low, tier, rep)}")


def anchors(rs):
    out = {}
    for lk, low, tier, rep in itertools.product("WS", "WS", "WSH", "WS"):
        out[(lk, low, tier, rep)] = sum(R_of(r, fixed_policy_leaf(r, lk, low, tier, rep)) for r in rs) / len(rs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--price", choices=["lower", "central", "operating"], default="operating")
    ap.add_argument("--failure-cost", type=float, default=None, dest="failure_cost",
                    help="override: failure cost C_F in SGD on every high-risk task. Default (v1.2, Jonathan 9 Dec 19:08): the price file's "
                         "--price setting, 'operating' = the original cost (event SGD 13,000 -> C_F about SGD 657 / 661 per failed decision)")
    ap.add_argument("--ruler", choices=["em", "lenient"], default="lenient")
    ap.add_argument("--rho-cap", type=float, default=None, dest="rho_cap")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--baseline", type=float, default=None, help="bar: best fixed policy on validation (printed by --dry-run)")
    ap.add_argument("--seed", type=int, default=T.SEED)
    ap.add_argument("--beta", type=float, default=T.BETA)
    ap.add_argument("--no-human", action="store_true", dest="no_human",
                    help="v1.3: all-AI version of the design - no doctor option anywhere and no failure price (T's --no-human): "
                         "Router 1 first lookup + report after an order, Router 2 weak / strong at every decision")
    ap.add_argument("--fix-router1", action="store_true", dest="fix_router1",
                    help="v1.4 ablation: Router 1's choice removed - the weak model does every lookup and writes every report")
    ap.add_argument("--fix-router2", action="store_true", dest="fix_router2",
                    help="v1.4 ablation: Router 2's choice removed - the doctor takes every high-risk decision, the strong model every other")
    ap.add_argument("--doctor-completes", action="store_true", dest="doctor_completes",
                    help="v1.5: AI -> Human -> Human - the doctor's decision ends the task; no report stage after the doctor")
    ap.add_argument("--unpriced", action="store_true",
                    help="v1.5: without failure and human costs - the Training 5b reward form (T.UNPRICED), no prices in the reward")
    ap.add_argument("--penalty-ref", choices=["strong", "escalate"], default="strong", dest="penalty_ref",
                    help="v1.6 correction 1: where the cost penalty starts - above the strong model alone (registered) or above always-escalate")
    ap.add_argument("--lookup-outcomes", choices=["v1", "v2"], default="v1", dest="lookup_outcomes",
                    help="v1.6 correction 2: v2 = the weak model continues after a strong lookup with the hand-over text")
    ap.add_argument("--one-router", action="store_true", dest="one_router",
                    help="v2.1: one adapter answers every stage (lookup, decision, report); same prompts, tree and reward")
    ap.add_argument("--grpo", action="store_true", help="v2.2: GRPO (Reward) - sampled routes, mean-baseline advantage - instead of All-Paths (Reward)")
    ap.add_argument("--G", type=int, default=8, help="v2.2: routes sampled per training instance with --grpo")
    ap.add_argument("--expected-failure", action="store_true", dest="expected_failure",
                    help="v2.4: training reward prices a high-risk decision kept with a model by the failure rate of that kind of route on the other training instances of the task")
    ap.add_argument("--price-weak", type=float, default=None, dest="price_weak",
                    help="v2.5: USD per million tokens of the weak model (7B). With --price-strong: cost by price per token in the reward, the bar and every reported cost. Default: cost by model size, as before")
    ap.add_argument("--price-strong", type=float, default=None, dest="price_strong", help="v2.5: USD per million tokens of the strong model (72B)")
    ap.add_argument("--low-risk-penalty", type=float, default=None, dest="low_risk_penalty",
                    help="v2.6: reward points taken off a wrong answer on a low-risk instance, in the training reward only")
    ap.add_argument("--lam", type=float, default=T.LAMBDA,
                    help="v2.7: the cost weight of the reward (default 0.10, the registered value)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run")
    a = ap.parse_args()
    assert 0 < a.lam <= 1.0, "--lam: the cost weight must be above 0 and at most 1"
    T.LAMBDA = a.lam                                   # v2.7: T.reward reads T.LAMBDA when it is called; set before any reward is computed
    print(f"[design] cost weight of the reward (LAMBDA): {T.LAMBDA}" + ("" if abs(T.LAMBDA - 0.10) < 1e-12 else "   <- v2.7 option --lam"), flush=True)
    assert (a.price_weak is None) == (a.price_strong is None), "--price-weak and --price-strong go together"
    WEAK_COST_FACTOR = None if a.price_weak is None else (a.price_weak / 7.0) / (a.price_strong / 72.0)
    assert not (a.one_router and a.fix_router1), "--one-router trains the single router on every stage"
    assert not a.fix_router2, "v2.0: --fix-router2 is not defined under the routing method (the strong step is not offered at every decision stage)"
    assert not (a.no_human and (a.doctor_completes or a.unpriced)), "--no-human has no doctor: --doctor-completes / --unpriced do not apply"
    assert not (a.unpriced and (a.failure_cost is not None or a.rho_cap is not None)), "--unpriced uses no price"
    assert not (a.expected_failure and (a.unpriced or a.no_human)), "--expected-failure needs the failure price: not with --unpriced / --no-human"
    T.RULER = a.ruler; T.HANDOVER_B = True; T.UNPRICED = a.unpriced
    global LOOKUP_OUT, PENALTY_REF
    PENALTY_REF = a.penalty_ref; LOOKUP_OUT = f"{RUNS}/lookup_outcomes_{a.lookup_outcomes}.json"
    print(f"[design] cost penalty starts above: {'always-escalate (correction 1)' if PENALTY_REF == 'escalate' else 'the strong model alone (registered)'} | lookup outcomes: {LOOKUP_OUT}", flush=True)

    inputs = {"script": os.path.abspath(__file__), "base_trainer": os.path.abspath(T.__file__), "weak": T.WEAK, "strong": T.STRONG,
              "data": T.DATA, "table": T.TABLE, "tau": T.TAU, "prices": T.PRICES, "tier_outcomes": T.TIER_OUT_B, "lookup_outcomes": LOOKUP_OUT}
    if os.path.exists(REPORT_AFTER_ORDER): inputs["report_after_order"] = REPORT_AFTER_ORDER
    hashes = {k: T.sha256(p) for k, p in inputs.items()}
    print(VERSION, flush=True); print("[design hashes] " + json.dumps({k: v[:12] for k, v in hashes.items()}), flush=True)

    rho, C_H, C_F = T.load_prices(a.price)
    if a.failure_cost is not None:
        C_F = {task: float(a.failure_cost) for task in C_F}; rho = {task: a.failure_cost / C_H[task] for task in C_H}
    print(f"[design prices] failure cost per failed AI decision C_F={ {k: round(v, 2) for k, v in C_F.items()} } SGD "
          f"({'override' if a.failure_cost is not None else 'price file, setting ' + a.price}): rho={ {k: round(v, 3) for k, v in rho.items()} }  doctor cost C_H={C_H}", flush=True)
    rows = T.build_rows(rho, C_H, C_F, True, router2_only=True, report_stage=True, ruler=a.ruler, no_human=a.no_human)
    counts = extend_rows(rows, need_report_after_order=not a.dry_run, fix_router1=a.fix_router1, fix_router2=a.fix_router2, doctor_completes=a.doctor_completes)
    if WEAK_COST_FACTOR is not None:
        n_scaled = apply_weak_cost_factor(rows, WEAK_COST_FACTOR, LOOKUP_OUT)
        print(f"[design] cost by PRICE per token: weak {a.price_weak} and strong {a.price_strong} USD per million tokens -> every cost of the weak model x {WEAK_COST_FACTOR:.4f} "
              f"(strong / weak price ratio {a.price_strong / a.price_weak:.2f}; by model size {72.0 / 7.0:.2f}) on {n_scaled} instances", flush=True)
    if a.doctor_completes:
        assert not any(r.get("rstage") for rs in rows.values() for r in rs), "--doctor-completes: a report after the doctor survived"
        print("[design] --doctor-completes: AI -> Human -> Human - the doctor's decision ends the task", flush=True)
    if a.unpriced:
        print("[design] --unpriced: reward without failure and human costs (Training 5b form); the prices above are NOT used in the reward", flush=True)
    if a.no_human:
        assert not any(r["high"] or r.get("rstage") for rs in rows.values() for r in rs), "--no-human: a doctor option survived"
        print("[design] --no-human: no doctor option and no failure price on any instance (all-AI version of the design)", flush=True)
    print("[design] " + json.dumps(dict(sorted(counts.items())), indent=1), flush=True)
    n_paths = 0
    for sp in ("train", "val"):
        for r in rows[sp]:
            tr = tree(r); n_paths += len(tr)
            assert len({tuple(p) for p, _ in tr}) == len(tr), f"{r['tid']}: duplicate path"
            for p, lf in tr:
                R_of(r, lf); R_of(r, lf, "em"); R_of(r, lf, "lenient")
                for key, act in p: assert act in node(r, key)["opts"]
    print(f"[design] path self-test: {n_paths} paths over {sum(len(rows[sp]) for sp in ('train', 'val'))} train + validation instances", flush=True)
    PF, PF_COUNTS = (expected_failure_table(rows["train"], a.ruler) if a.expected_failure else (None, None))
    if a.expected_failure:
        print("[design] --expected-failure: failed of n high-risk training instances, by task | lookup | decision | report (scoring: "
              + a.ruler + "): " + json.dumps(PF_COUNTS), flush=True)
        for r in rows["train"]:
            if r["high"]:
                for _, lf in tree(r):
                    if not lf["doctor"]: assert 0.0 <= PF[r["tid"]][route_kind(r, lf)] <= 1.0
        mean_R = collections.defaultdict(lambda: [0.0, 0.0, 0])   # route kind -> [sum of reward as v2.2, sum with --expected-failure, n]
        for r in rows["train"]:
            if r["high"]:
                for _, lf in tree(r):
                    m = mean_R[route_kind(r, lf)]
                    m[0] += R_of(r, lf, rho_for_grad=a.rho_cap); m[1] += R_of(r, lf, rho_for_grad=a.rho_cap, pf=PF); m[2] += 1
        for kind, (s0, s1, n) in sorted(mean_R.items(), key=str):
            print(f"[design] --expected-failure: mean training reward, {' | '.join(str(x) for x in kind)} (n={n}): as v2.2 {s0 / n:+.3f} -> with the option {s1 / n:+.3f}", flush=True)

    if a.low_risk_penalty is not None:                      # v2.6: what the option changes, by task type and route (low-risk training instances)
        assert a.low_risk_penalty >= 0, "--low-risk-penalty is a number of points taken off, not negative"
        mean_L = collections.defaultdict(lambda: [0.0, 0.0, 0])
        for r in rows["train"]:
            if not r["high"]:
                for _, lf in tree(r):
                    m = mean_L[route_kind(r, lf)]
                    m[0] += R_of(r, lf, rho_for_grad=a.rho_cap, pf=PF); m[1] += R_of(r, lf, rho_for_grad=a.rho_cap, pf=PF, lowpen=a.low_risk_penalty); m[2] += 1
        for kind, (s0, s1, n) in sorted(mean_L.items(), key=str):
            print(f"[design] --low-risk-penalty {a.low_risk_penalty}: mean training reward, {' | '.join(str(x) for x in kind)} (n={n}): as v2.5 {s0 / n:+.3f} -> with the option {s1 / n:+.3f}", flush=True)

    if a.dry_run:
        if not counts["report_after_order_file"]:
            print("[dry-run] NOTE: experiment 2's outcomes are not on disk yet - the report after the strong model's order is absent "
                  "from this dry run; training refuses to start without it.", flush=True)
        shown = set()
        def show(tag, n):
            if tag in shown or n is None: return
            shown.add(tag); print(f"\n########## {tag} ##########\n[system] {n['sys']}\n[user]\n{n['user'] if len(n['user']) < 2600 else n['user'][:900] + ' ... ' + n['user'][-1500:]}", flush=True)
        for r in rows["val"] + rows["train"]:
            if r["lk"]:
                show("ROUTER 1 - first lookup", r["stages"][0])
                show("ROUTER 2 - decision after the strong model's lookup, " + ("HIGH risk" if r["high"] else "low risk"), r["b"])
            show("ROUTER 1 - report after the doctor's decision", r.get("rstage"))
            show("ROUTER 1 - report after the strong model's order", r["ro"])
            d2 = next((s for s in r["stages"] if s["router"] == 2 and len(s["opts"]) > 1), None)
            show("ROUTER 2 - decision after the weak model's own lookups, " + ("HIGH risk" if r["high"] else "low risk"), d2)
        for sp in ("train", "val"):
            A = anchors(rows[sp]); top = sorted(A.items(), key=lambda kv: -kv[1])
            print(f"\n[anchors] {sp}: fixed policies (first lookup, low-risk decision, high-risk decision, report) -> mean reward", flush=True)
            for k, v in top[:6]: print(f"   {k}: {v:+.4f}")
            print(f"   always-weak {A[('W','W','W','W')]:+.4f} | T6b-like (W, S, H, W) {A[('W','S','H','W')]:+.4f} | best fixed policy {top[0][0]} = {top[0][1]:+.4f}"
                  + ("   <- --baseline = this value (validation)" if sp == "val" else ""), flush=True)
        # v2.0: every route of the method by task type (train + validation), for validation of the path tree
        NAME = lambda k: "lookup" if k == 0 else ("report-after-order" if k == "ro" else ("report-after-doctor" if k == "r" else "decision"))
        WHO = {"W": "weak", "S": "strong", "H": "doctor"}
        agg = collections.defaultdict(lambda: [0, 0, 0, 0.0, 0.0])
        for r in rows["train"] + rows["val"]:
            for p, lf in tree(r):
                g = agg[(r["task"], " > ".join(f"{NAME(k)}: {WHO[c]}" for k, c in p) or "(no choice: the weak model does the task)")]
                g[0] += 1; g[1] += lf["q_em"]; g[2] += lf["q_len"]; g[3] += lf["cost"]; g[4] += R_of(r, lf)
        print("\n[routes by task type, train + validation] task | route (choices only) | instances | correct exact | lenient | mean AI cost | mean reward", flush=True)
        for (task, route), g in sorted(agg.items(), key=lambda kv: (int(str(kv[0][0]).replace("task", "")), kv[0][1])):
            print(f"   {task} | {route} | {g[0]} | {g[1]:g} | {g[2]:g} | {g[3] / g[0]:.0f} | {g[4] / g[0]:+.3f}")
        ex = next((r for r in rows["val"] if (r["lk"] or a.fix_router1) and (r["high"] or a.no_human) and r["task"] in ("task5", 5)), rows["val"][0])
        print(f"\n[paths of {ex['tid']}] (path | exact | lenient | AI cost | reward)")
        for p, lf in tree(ex):
            print("   " + " ".join(f"{k}:{c}" for k, c in p) + f" | {lf['q_em']} | {lf['q_len']} | {lf['cost']:.1f} | {R_of(ex, lf):+.4f}")
        print("\n[dry-run] OK — nothing written", flush=True)
        return

    # ---------------------------------------------------------------- training (All-Paths (Reward), as T) --------
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel, PeftConfig, get_peft_model, LoraConfig
    if a.outdir is None:
        a.outdir = f"{RUNS}/" + ("onerouter_method_" if a.one_router else "tworouter_method_") + ("nohuman" if a.no_human else ("unpriced" if a.unpriced else (f"cf{a.failure_cost:g}" if a.failure_cost is not None else a.price))) + ("_doctorcompletes" if a.doctor_completes else "") + ("_penesc" if a.penalty_ref == "escalate" else "") + ("_lookupv2" if a.lookup_outcomes == "v2" else "") + ("_fixR1" if a.fix_router1 else "") + ("_fixR2" if a.fix_router2 else "") + ("_expfail" if a.expected_failure else "") + f"_{a.ruler}_s{a.seed}"
    if a.smoke: a.outdir = a.outdir.rstrip("/") + "_smoke"
    if os.path.exists(a.outdir) and not a.smoke:
        raise SystemExit(f"REFUSING: {a.outdir} exists — a registered run dir is never re-entered; pass a new --outdir")
    os.makedirs(a.outdir, exist_ok=True)
    random.seed(a.seed); torch.manual_seed(a.seed)
    if a.smoke:
        hi_tr = [r for r in rows["train"] if r["high"]][:6]
        rows["train"] = hi_tr + [r for r in rows["train"] if not r["high"]][:14]; rows["val"] = rows["val"][:30]
        eval_every, max_steps = 2, 6
    else:
        eval_every, max_steps = T.EVAL_EVERY, None
    print(f"recipe=All-Paths(Reward)  train={len(rows['train'])}  val={len(rows['val'])}  epochs={a.epochs}  seed={a.seed}", flush=True)

    tok = AutoTokenizer.from_pretrained(T.MODEL)
    def one_id(s):
        ids = tok.encode(s, add_special_tokens=False); assert len(ids) == 1, (s, ids); return ids[0]
    idx_of = {"W": one_id("W"), "S": one_id("S"), "H": one_id("H")}
    base = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.float16, device_map="cuda")
    cfg = PeftConfig.from_pretrained(T.LORA_SHAPE_FROM); cfg.inference_mode = False
    lcfg = {k: v for k, v in cfg.to_dict().items() if k in LoraConfig.__dataclass_fields__}
    model = get_peft_model(base, LoraConfig(**lcfg), adapter_name="router1")
    model.add_adapter("router2", LoraConfig(**lcfg))
    model.gradient_checkpointing_enable(); model.enable_input_require_grads(); model.config.use_cache = False
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in params: p.requires_grad_(True)
    print(f"two fresh routers: trainable params = {sum(p.numel() for p in params):,}" + ("  | --one-router: only the first adapter is used and updated (half of these parameters)" if a.one_router else ""), flush=True)
    opt = torch.optim.AdamW(params, lr=T.LR)

    def logprobs(n):
        model.set_adapter("router1" if a.one_router else f"router{n['router']}")      # v2.1: one adapter for every stage
        for p in params: p.requires_grad_(True)
        msgs = [{"role": "system", "content": n["sys"]}, {"role": "user", "content": n["user"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids): ids = ids["input_ids"]
        out = model(input_ids=ids.to("cuda"), logits_to_keep=1).logits[0, -1]
        return torch.log_softmax(torch.stack([out[idx_of[c]] for c in n["opts"]]), 0)

    def all_lps(r): return {k: logprobs(node(r, k)) for k in nodes_of(r)}

    def greedy_leaf(r, lps):
        g = {k: node(r, k)["opts"][int(lp.argmax())] for k, lp in lps.items()}
        hit = [(p, lf) for p, lf in tree(r) if all(g[k] == c for k, c in p)]
        assert len(hit) == 1, f"{r['tid']}: {len(hit)} greedy paths"
        return hit[0]

    def evaluate(vrows):
        model.eval(); n = len(vrows); c = collections.Counter(); tot_r = tot_cost = 0.0
        esc = sum(r["cw"] + r["cs"] for r in vrows); pw = {1: [], 2: []}
        with torch.no_grad():
            for r in vrows:
                lps = all_lps(r); p, lf = greedy_leaf(r, lps)
                for k, lp in lps.items(): pw[node(r, k)["router"]].append(float(lp[0].exp()))
                tot_r += R_of(r, lf); tot_cost += lf["cost"]; c["em"] += lf["q_em"]; c["len"] += lf["q_len"]
                if lf["lookup"]: c["lookup_" + lf["lookup"]] += 1
                if lf["rep"]: c[("report_after_doctor_" if lf["doctor"] else "report_after_order_") + lf["rep"]] += 1
                c["dec_" + lf["dec"] + ("_high" if r["high"] else "_low")] += 1
                if r["high"]:
                    c["tier_n"] += 1; c["tier_em"] += lf["q_em"]; c["tier_len"] += lf["q_len"]
                    if lf["doctor"]: c["doctor_sgd_x100"] += int(round(100 * r["C_H"]))
                    elif not (lf["q_len"] if T.RULER == "lenient" else lf["q_em"]): c["tier_failed_ai"] += 1; c["failure_sgd_x100"] += int(round(100 * r["C_F"]))
        model.train()
        return {"val_meanR_delivered": round(tot_r / n, 4), "val_acc_em": round(c["em"] / n, 4), "val_acc_lenient": round(c["len"] / n, 4),
                "val_mean_ai_cost": round(tot_cost / n, 1), "val_cost_pct_always_escalate": round(100 * tot_cost / esc, 1),
                "mean_pW_router1": (round(sum(pw[1]) / len(pw[1]), 4) if pw[1] else None),
                "mean_pW_router2": (round(sum(pw[2]) / len(pw[2]), 4) if pw[2] else None),
                "first_lookup": {"weak": c["lookup_W"], "strong": c["lookup_S"]},
                "decision_low": {"weak": c["dec_W_low"], "strong": c["dec_S_low"]},
                "decision_high": {"weak": c["dec_W_high"], "strong": c["dec_S_high"], "doctor": c["dec_H_high"]},
                "report_after_doctor": {"weak": c["report_after_doctor_W"], "strong": c["report_after_doctor_S"]},
                "report_after_order": {"weak": c["report_after_order_W"], "strong": c["report_after_order_S"]},
                "high_tier": {"n": c["tier_n"], "correct_em": c["tier_em"], "correct_lenient": c["tier_len"], "failed_ai_decisions": c["tier_failed_ai"],
                              "doctor_cost_sgd": c["doctor_sgd_x100"] / 100, "failure_cost_sgd": c["failure_sgd_x100"] / 100}}

    ev0 = evaluate(rows["val"])
    print(json.dumps({"step": 0, "FRESH_START_EVAL": True, **ev0, "baseline": a.baseline}), flush=True)
    snap = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}
    curve = open(os.path.join(a.outdir, "curve.jsonl"), "a")
    best_obj, step, t0, stop = -1e9, 0, time.time(), False
    order = rows["train"][:]
    for ep in range(a.epochs):
        if stop: break
        random.shuffle(order); opt.zero_grad()
        for k, r in enumerate(order):
            lps = all_lps(r)
            if not lps: continue
            J = 0.0
            if a.grpo:                                            # v2.2: GRPO (Reward), Amendment A1 (advantage = R - group mean)
                routes = [(sum(lps[key][node(r, key)["opts"].index(c)] for key, c in path), R_of(r, lf, rho_for_grad=a.rho_cap, pf=PF, lowpen=a.low_risk_penalty)) for path, lf in tree(r)]
                draws = random.choices(routes, weights=[float(torch.exp(lp_.detach())) for lp_, _ in routes], k=a.G)
                mu = sum(R_ for _, R_ in draws) / a.G
                for lp_, R_ in draws:
                    if R_ != mu: J = J + (R_ - mu) * lp_ / a.G
            else:
              for path, lf in tree(r):                            # J(r) = sum over paths of prod p * R   (as T)
                logpi = sum(lps[key][node(r, key)["opts"].index(c)] for key, c in path)
                J = J + torch.exp(logpi) * R_of(r, lf, rho_for_grad=a.rho_cap, pf=PF, lowpen=a.low_risk_penalty)
            ent_l = [-(lp.exp() * lp).sum() for lp in lps.values()]
            loss = (-J - a.beta * sum(ent_l) / len(ent_l)) / T.ACCUM
            if not torch.isfinite(loss):
                print(f"skipped non-finite loss (epoch {ep}, row {k})", flush=True); continue
            loss.backward()
            if (k + 1) % T.ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(); step += 1
                if step % eval_every == 0:
                    ev = evaluate(rows["val"])
                    line = {"step": step, "epoch": ep, **ev, "baseline": a.baseline,
                            "beats_baseline": (None if a.baseline is None else ev["val_meanR_delivered"] > a.baseline),
                            "min": round((time.time() - t0) / 60, 1)}
                    print(json.dumps(line), flush=True); curve.write(json.dumps(line) + "\n"); curve.flush()
                    if ev["val_meanR_delivered"] > best_obj:
                        best_obj = ev["val_meanR_delivered"]; model.save_pretrained(os.path.join(a.outdir, "best_adapter"))
                if max_steps and step >= max_steps: stop = True; break
    model.save_pretrained(os.path.join(a.outdir, "last_adapter"))
    dn = {"router1": 0.0, "router2": 0.0}
    for n, p in model.named_parameters():
        if "lora_" in n: dn["router1" if ".router1." in n else "router2"] += float((p.detach() - snap[n]).norm() ** 2)
    dn = {k: round(v ** 0.5, 6) for k, v in dn.items()}
    print(json.dumps({"UPDATE_CHECK": True, "steps": step, "param_change_norm": dn}), flush=True)
    assert (dn["router1"] == 0) == a.fix_router1 and (dn["router2"] == 0) == (a.fix_router2 or a.one_router), f"router updates do not match the fixed routers: {dn}"

    del model; torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.float16, device_map="cuda")
    model = PeftModel.from_pretrained(base, os.path.join(a.outdir, "best_adapter", "router1"), adapter_name="router1")
    model.load_adapter(os.path.join(a.outdir, "best_adapter", "router2"), adapter_name="router2")
    model.eval(); params = []
    final = evaluate(rows["val"])
    manifest = {"stage": "tworouter_design", "version": VERSION, "inputs": inputs, "sha256": hashes, "counts": dict(counts),
                "one_router": a.one_router, "no_human": a.no_human, "doctor_completes": a.doctor_completes, "unpriced": a.unpriced, "penalty_ref": a.penalty_ref, "lookup_outcomes": a.lookup_outcomes, "fix_router1": a.fix_router1, "fix_router2": a.fix_router2, "failure_cost_sgd": a.failure_cost, "rho_by_task": rho, "C_H_by_task": C_H, "C_F_by_task": C_F, "ruler": a.ruler,
                "lambda": T.LAMBDA, "lambda_t": T.LAMBDA_T, "tau_gate": T.TAU_GATE, "rho_cap_in_gradient": a.rho_cap, "low_risk_penalty_in_gradient": a.low_risk_penalty,
                "expected_failure_in_gradient": a.expected_failure, "expected_failure_counts": PF_COUNTS,
                "cost_measure": "price per token" if WEAK_COST_FACTOR is not None else "model size", "price_weak_usd_per_million": a.price_weak,
                "price_strong_usd_per_million": a.price_strong, "weak_cost_factor": WEAK_COST_FACTOR,
                "design": "Router 1 = first lookup (W/S) and every report (W/S); Router 2 = decision stage (W/S; W/S/H when high-risk); weak model first; upstream result passed on",
                "prompts": {"router1_lookup_sys": SYS1_LOOKUP, "router1_lookup_tail": TAIL1_LOOKUP, "router1_report_sys": SYS1_REPORT,
                            "router1_report_tail": TAIL1_REPORT, "router2_sys_low": T.SYS2_LOW.replace(OLD_S, NEW_S),
                            "router2_sys_high": T.SYS2_HIGH.replace(OLD_S, NEW_S), "router2_tail_low": T.TAIL2_LOW, "router2_tail_high": T.TAIL2_HIGH},
                "objective": (f"GRPO (Reward), A1: G={a.G} sampled routes per instance, advantage = reward - group mean, plus entropy beta" if a.grpo else "All-Paths (Reward): expected reward over all paths of the instance, plus entropy beta"), "grpo": a.grpo, "G": (a.G if a.grpo else None),
                "base_model": T.MODEL, "lora_shape_from": T.LORA_SHAPE_FROM, "lr": T.LR, "epochs": a.epochs, "accum": T.ACCUM,
                "seed": a.seed, "beta": a.beta, "smoke": a.smoke, "kill_baseline": a.baseline, "final_fullval": final, "fresh_start_eval": ev0}
    json.dump(manifest, open(os.path.join(a.outdir, "manifest.json"), "w"), indent=2)
    print(json.dumps({"FINAL": True, **manifest}), flush=True)


if __name__ == "__main__":
    main()
