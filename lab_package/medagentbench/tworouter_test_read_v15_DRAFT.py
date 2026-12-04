#!/usr/bin/env python3
# =============================================================================
# tworouter_test_read.py — VERSION: v1.5 2026-12-04 (DRAFT for Jonathan's review; NOT yet run)
# v1.5: doctor rate read from the run's manifest (trainer v0.9.6 --doctor-rate): sets T.DOCTOR_K and the SGD doctor cost.
# v1.3: reads trainer v0.9.4 runs — --router2-only / --report-stage / --ruler come from the run's manifest; options per
#   stage (stage["opts"]); the report after the doctor is routed (terminals HW / HS = doctor decided, weak / strong model
#   wrote the report); accuracy reported under BOTH rulers (EM and lenient); tier tallies count every doctor path.
# The ONE declared held-out read for a two-router configuration (MedAgentBench, test split, 150 instances).
#
# What it does (pure lookups after the router forwards; no training, no sampling):
#   1. Loads the trained adapters (best_adapter/router1, best_adapter/router2) of ONE run directory.
#   2. Rebuilds the stage rows with the SAME code as the trainer (imports tworouter_trainer: prompts, build_messages,
#      build_rows, outcome, reward) for the requested split, with the run's own mode flags read from its manifest
#      (no_human / unpriced / price / cap_decision_amendment / rho_cap) — the read cannot be run under a different
#      reward or gate than the run was trained with.
#   3. Greedy decision at every stage (K = 1), exactly as the trainer's evaluate(); per-instance and per-stage scores
#      written to <rundir>/<split>_read_scores.jsonl and <rundir>/<split>_read_stage_scores.jsonl.
#   4. Prints the board line: accuracy (AI-only and with the doctor), AI cost as % of always-escalate (board
#      convention c_w + c_s) and with hand-offs charged at the strong cost (k = 1), deliveries / escalations /
#      hand-offs by task type, tier tallies, anchors on the same instances (always-W, always-S at call 1,
#      always-escalate after the whole attempt, oracle over paths), and a PAIRED comparison against a one-router test
#      read if --compare-scores points at its per-instance file (e.g. training1_router/test_scores.jsonl with the
#      declared theta): per-instance correctness and cost, McNemar on accuracy, mean cost difference.
#
# THREE CHECKS:
#   (1) hashes: script, trainer module, adapters (adapter_model.safetensors of both routers), table, tau, prices.
#   (2) --split val MUST reproduce the run's final_fullval exactly (val_meanR_delivered / val_acc_ai_only /
#       val_cost_pct_always_escalate from manifest.json) — asserted; the read refuses to continue otherwise.
#   (3) guard: <rundir>/test_read_manifest.json exists -> REFUSING (the single read has happened). --split val never
#       writes that file.
#
# Usage (lab):
#   python3 tworouter_test_read.py --rundir /mnt/hdd/jonathan/runs/mab/tworouter_nohuman_v08 --split val
#   python3 tworouter_test_read.py --rundir /mnt/hdd/jonathan/runs/mab/tworouter_nohuman_v08 --split test \
#           --compare-scores /mnt/hdd/jonathan/runs/mab/training1_router/test_scores.jsonl --compare-theta <theta>
# =============================================================================
import os, sys, json, argparse, hashlib, collections, math
import torch

VERSION = "tworouter_test_read v1.5 2026-12-04 (v1.5: doctor rate read from the manifest; v1.4: failure-cost override read from the manifest; v0.9.4 runs: router2-only, report stage after the doctor, EM and lenient; v1.2 comparison kept)"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_trainer as T


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--compare-scores", default=None, dest="compare_scores",
                    help="one-router per-instance test scores (jsonl with tid and pW) for a paired comparison")
    ap.add_argument("--compare-theta", type=float, default=None, dest="compare_theta",
                    help="two-way one-router run (Training 1): deliver iff pDeliver >= theta")
    ap.add_argument("--compare-theta-h", type=float, default=None, dest="compare_theta_h",
                    help="three-way one-router run (Training 5/6): H iff pHuman >= theta_h (tier only); else deliver iff pDeliver >= pEscalate")
    ap.add_argument("--compare-expect", default=None, dest="compare_expect",
                    help="'acc,handoffs' the one-router read reported (e.g. 76.00,27): the reconstruction must reproduce them or the comparison is withheld")
    ap.add_argument("--from-scores", action="store_true", dest="from_scores",
                    help="post-processing only: rebuild tallies, paired test and manifest from <split>_read_scores.jsonl already on disk "
                         "(no model forward; used 29 Nov after the comparison step crashed on a key name AFTER the read had completed)")
    a = ap.parse_args()

    man = json.load(open(os.path.join(a.rundir, "manifest.json")))
    guard = os.path.join(a.rundir, "test_read_manifest.json")
    if a.split == "test" and os.path.exists(guard):
        raise SystemExit(f"REFUSING TO RUN: {guard} already exists — the single test read has already happened.")

    # ---- the run's own configuration, from its manifest (never from the command line) -------------------------
    no_human = bool(man.get("no_human", False)); unpriced = bool(man.get("unpriced", False))
    price = man.get("price_setting", "operating"); cap_decision = bool(man.get("cap_decision_amendment", True))
    T.UNPRICED = unpriced
    router2_only = bool(man.get("router2_only", False)); report_stage = bool(man.get("report_stage", False)); ruler = man.get("ruler", "em")
    T.RULER = ruler
    assert man["prompts"]["router1_sys"] == T.SYS1 and man["prompts"]["router2_sys_high"] == T.SYS2_HIGH \
        and man["prompts"]["router2_sys_low"] == T.SYS2_LOW, "prompt text in the trainer module differs from the run's manifest"
    assert man["reply_cut"] == T.REPLY_CUT and man["tau_gate"] == T.TAU_GATE

    inputs = {"script": os.path.abspath(__file__), "trainer_module": os.path.abspath(T.__file__),
              "router1_adapter": os.path.join(a.rundir, "best_adapter", "router1", "adapter_model.safetensors"),
              "router2_adapter": os.path.join(a.rundir, "best_adapter", "router2", "adapter_model.safetensors"),
              "table": T.TABLE, "tau": T.TAU, "prices": T.PRICES, "weak": T.WEAK}
    if report_stage or ruler != "em": inputs["tier_outcomes"] = T.TIER_OUT
    hashes = {k: sha256(p) for k, p in inputs.items()}
    print("[test_read hashes] " + json.dumps(hashes, indent=1), flush=True)
    for k in ("weak", "table", "tau", "prices"):
        assert hashes[k] == man["sha256"][k], f"{k} differs from the file the run was trained on"

    rho, C_H, C_F = T.load_prices(price)
    fc = man.get("failure_cost_override_sgd")                    # v1.4: the run's own failure cost (price sweep)
    if fc is not None:
        C_F = {task: float(fc) for task in C_F}; rho = {task: fc / C_H[task] for task in C_H}
    dr = man.get("doctor_rate_sgd_per_h")                        # v1.5: the run's own doctor rate (human-cost sweep)
    if dr is not None:
        T.DOCTOR_K = float(dr) / T.REF_DOCTOR_RATE
        C_H = {task: v * T.DOCTOR_K for task, v in C_H.items()}
    rows = T.build_rows(rho, C_H, C_F, cap_decision, splits=(a.split,), no_human=no_human, router2_only=router2_only,
                        report_stage=report_stage, ruler=ruler)[a.split]
    assert len(rows) == (150 if a.split == "test" else 60), len(rows)

    if a.from_scores:
        per = [json.loads(l) for l in open(os.path.join(a.rundir, f"{a.split}_read_scores.jsonl"))]
        assert [p["tid"] for p in per] == [r["tid"] for r in rows], "scores file does not match the split"
        print(f"[from-scores] {len(per)} per-instance decisions read from disk; no model forward", flush=True)
        return finish(a, man, rows, per, C_H, C_F, inputs, hashes, guard)

    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(T.MODEL)
    def one_id(s):
        ids = tok.encode(s, add_special_tokens=False); assert len(ids) == 1, (s, ids); return ids[0]
    idW, idS, idH = one_id("W"), one_id("S"), one_id("H")
    base = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.float16, device_map="cuda")
    model = PeftModel.from_pretrained(base, os.path.join(a.rundir, "best_adapter", "router1"), adapter_name="router1")
    model.load_adapter(os.path.join(a.rundir, "best_adapter", "router2"), adapter_name="router2")
    model.eval()
    ACT = ["W", "S", "H"]

    def logprobs(stage, high):
        if len(stage["opts"]) == 1: return torch.zeros(1, device="cuda")          # Router 1 held at W (--router2-only)
        model.set_adapter(f"router{stage['router']}")
        msgs = [{"role": "system", "content": stage["sys"]}, {"role": "user", "content": stage["user"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids): ids = ids["input_ids"]
        out = model(input_ids=ids.to("cuda"), logits_to_keep=1).logits[0, -1]
        idx_of = {"W": idW, "S": idS, "H": idH}
        return torch.log_softmax(torch.stack([out[idx_of[c]] for c in stage["opts"]]), 0)

    # ---- greedy read ------------------------------------------------------------------------------------------
    per = []; stage_lines = []
    with torch.no_grad():
        for r in rows:
            lps = [logprobs(s, r["high"]) for s in r["stages"]]
            lp_r = logprobs(r["rstage"], r["high"]) if r.get("rstage") else None
            path = []
            for si, lp in enumerate(lps):
                c = r["stages"][si]["opts"][int(lp.argmax())]; path.append((si, c))
                if c == "H" and r.get("rstage"): path.append(("r", r["rstage"]["opts"][int(lp_r.argmax())]))
                if c != "W": break
            q, cost, term = T.outcome(r, path)
            Rp = T.reward(r, q, cost, term)
            q_em = T.outcome(r, path, "em")[0]; q_len = T.outcome(r, path, "lenient")[0]
            si, c = [x for x in path if x[0] != "r"][-1]; st = r["stages"][si]
            per.append({"idx": r["idx"], "tid": r["tid"], "task": r["task"], "high": r["high"], "tau": r["tau"],
                        "qw": r["qw"], "qs": r["qs"], "cw": r["cw"], "cs": r["cs"],
                        "path": "".join(x for _, x in path), "terminal": term, "stop_stage": si + 1,
                        "stop_router": st["router"], "stop_stype": st["stype"],
                        "q": q, "q_em": q_em, "q_lenient": q_len, "ai_cost": round(cost, 2), "x": round(cost / r["cs"], 4), "Rprime": round(Rp, 4)})
            for si2, (s, lp) in enumerate(zip(r["stages"], lps)):
                pr = dict(zip(s["opts"], lp.exp().tolist()))
                stage_lines.append({"idx": r["idx"], "tid": r["tid"], "stage": si2, "router": s["router"], "round": s["round"],
                                    "stype": s["stype"], "high": r["high"], "pW": round(pr["W"], 6),
                                    "pS": (round(pr["S"], 6) if "S" in pr else None), "pH": (round(pr["H"], 6) if "H" in pr else None)})
            if lp_r is not None:
                pr = dict(zip(r["rstage"]["opts"], lp_r.exp().tolist()))
                stage_lines.append({"idx": r["idx"], "tid": r["tid"], "stage": "report", "router": 2, "round": r["rstage"]["round"],
                                    "stype": r["rstage"]["stype"], "high": r["high"], "pW": round(pr["W"], 6), "pS": round(pr["S"], 6), "pH": None})
    with open(os.path.join(a.rundir, f"{a.split}_read_scores.jsonl"), "w") as f:
        for p in per: f.write(json.dumps(p) + "\n")
    with open(os.path.join(a.rundir, f"{a.split}_read_stage_scores.jsonl"), "w") as f:
        for p in stage_lines: f.write(json.dumps(p) + "\n")

    return finish(a, man, rows, per, C_H, C_F, inputs, hashes, guard)


def finish(a, man, rows, per, C_H, C_F, inputs, hashes, guard):
    # ---- tallies (board conventions) --------------------------------------------------------------------------
    n = len(per)
    esc_cost = sum(r["cw"] + r["cs"] for r in rows)                      # always-escalate, board convention
    ai_cost = sum(p["ai_cost"] for p in per)
    DOC = ("H", "HW", "HS")                                               # every path with a doctor stage
    k1_extra = sum(r["cs"] for p, r in zip(per, rows) if p["terminal"] in DOC)
    acc_all = sum(p["q"] for p in per); acc_ai = sum(p["q"] for p in per if p["terminal"] not in DOC)
    acc_em = sum(p.get("q_em", p["q"]) for p in per); acc_len = sum(p.get("q_lenient", p["q"]) for p in per)
    term = collections.Counter(p["terminal"] for p in per)
    by_type = {t: collections.Counter(p["terminal"] for p in per if p["task"] == t) for t in sorted({p["task"] for p in per}, key=lambda s: int(s[4:]))}
    hi = [p for p in per if p["high"]]
    tier = {"n": len(hi), "deliver": sum(p["terminal"] == "W" for p in hi), "escalate": sum(p["terminal"] == "S" for p in hi),
            "to_doctor": sum(p["terminal"] in DOC for p in hi),
            "report_by_weak": sum(p["terminal"] == "HW" for p in hi), "report_by_strong": sum(p["terminal"] == "HS" for p in hi),
            "acc_em": sum(p.get("q_em", p["q"]) for p in hi), "acc_lenient": sum(p.get("q_lenient", p["q"]) for p in hi),
            "report_wrong_after_doctor_em": sum(1 for p in hi if p["terminal"] in ("HW", "HS") and p.get("q_em", p["q"]) == 0),
            "report_wrong_after_doctor_lenient": sum(1 for p in hi if p["terminal"] in ("HW", "HS") and p.get("q_lenient", p["q"]) == 0),
            "model_failed": sum(1 for p in hi if p["terminal"] not in DOC and p["q"] == 0),
            "human_cost_sgd": round(sum(C_H.get(p["task"], 0.0) for p in hi if p["terminal"] in DOC), 2),
            "failure_cost_sgd": round(sum(C_F.get(p["task"], 0.0) for p in hi if p["terminal"] not in DOC and p["q"] == 0), 2)}
    def anchor(kind):
        acc = cost = rs = 0.0
        for r in rows:
            if kind == "W": q, c = r["qw"], r["cw"]
            elif kind == "S1": q, c = r["qs"], r["stages"][0]["cw_t"] + r["cs"]
            else: q, c = r["qs"], r["cw"] + r["cs"]
            acc += q; cost += c; rs += T.reward(r, q, c, "W" if kind == "W" else "S")
        return {"acc_pct": round(100 * acc / n, 2), "cost_pct_always_escalate": round(100 * cost / esc_cost, 1), "mean_Rprime": round(rs / n, 4)}
    oracle = 0.0
    for r in rows:
        oracle += max(T.reward(r, *T.outcome(r, path)) for path in T.all_paths_r(r))
    result = {"split": a.split, "n": n,
              "acc_pct_ai_only": round(100 * acc_ai / n, 2), "acc_pct_with_doctor": round(100 * acc_all / n, 2),
              "acc_pct_em": round(100 * acc_em / n, 2), "acc_pct_lenient": round(100 * acc_len / n, 2),
              "mean_ai_cost": round(ai_cost / n, 1), "cost_pct_always_escalate": round(100 * ai_cost / esc_cost, 1),
              "cost_pct_handoffs_at_strong_cost": round(100 * (ai_cost + k1_extra) / esc_cost, 1),
              "mean_Rprime": round(sum(p["Rprime"] for p in per) / n, 4),
              "terminal": dict(term), "by_type": {t: dict(c) for t, c in by_type.items()}, "high_tier": tier,
              "anchors": {"always_W": anchor("W"), "always_S_at_call_1": anchor("S1"), "always_escalate_after_attempt": anchor("S"),
                          "oracle_over_paths_mean_Rprime": round(oracle / n, 4),
                          "oracle_acc_pct": round(100 * sum(max(r["qw"], r["qs"]) for r in rows) / n, 2)}}
    print(json.dumps({"READ": True, **result}, indent=1), flush=True)

    # ---- check (2): val must reproduce the run's own final evaluation ------------------------------------------
    if a.split == "val":
        fv = man["final_fullval"]
        got = (result["mean_Rprime"], result["acc_pct_ai_only"] / 100, result["cost_pct_always_escalate"])
        exp = (fv["val_meanR_delivered"], fv["val_acc_ai_only"], fv["val_cost_pct_always_escalate"])
        ok = abs(got[0] - exp[0]) < 1e-3 and abs(got[1] - exp[1]) < 1e-3 and abs(got[2] - exp[2]) < 0.05
        print(json.dumps({"VAL_REPRODUCTION": ok, "got": got, "expected_from_manifest": exp}), flush=True)
        assert ok, "validation read does not reproduce the run's final evaluation — do not read the test"
        return

    # ---- paired comparison against a one-router read (same 150 instances) --------------------------------------
    cmp = None
    if a.compare_scores:
        assert (a.compare_theta is not None) != (a.compare_theta_h is not None), "give --compare-theta (two-way) or --compare-theta-h (three-way)"
        one = {json.loads(l)["tid"]: json.loads(l) for l in open(a.compare_scores)}
        b = c = 0; dcost = []; one_acc = 0; one_h = 0
        for p, r in zip(per, rows):
            o = one[p["tid"]]; pd = o.get("pDeliver", o.get("pW")); ph = o.get("pHuman")
            if a.compare_theta_h is not None and r["high"] and ph is not None and ph >= a.compare_theta_h:
                q1, c1 = 1, r["cw"] + r["cs"]; one_h += 1                      # k = 1 convention: hand-off charged at the strong cost
            else:
                deliver = (pd >= a.compare_theta) if a.compare_theta is not None else (pd >= o.get("pEscalate", 1 - pd))
                q1 = r["qw"] if deliver else r["qs"]; c1 = r["cw"] if deliver else r["cw"] + r["cs"]
            one_acc += q1
            if p["q"] == 1 and q1 == 0: b += 1
            if p["q"] == 0 and q1 == 1: c += 1
            dcost.append(p["ai_cost"] - c1)
        recon = {"one_router_acc_pct_reconstructed": round(100 * one_acc / n, 2), "one_router_handoffs_reconstructed": one_h}
        print(json.dumps({"ONE_ROUTER_RECONSTRUCTION": recon}), flush=True)
        if a.compare_expect:
            ea, eh = a.compare_expect.split(","); 
            assert abs(float(ea) - recon["one_router_acc_pct_reconstructed"]) < 0.01 and int(eh) == one_h, \
                f"one-router rule reconstruction does not reproduce its read ({a.compare_expect}); comparison withheld"
        # exact McNemar (two-sided binomial on discordant pairs)
        m = b + c; k = min(b, c)
        pval = (sum(math.comb(m, i) for i in range(0, k + 1)) * 2 / 2 ** m) if m else 1.0
        cmp = {"one_router_scores": a.compare_scores, "theta": a.compare_theta, "theta_h": a.compare_theta_h, **recon,
               "two_better_only": b, "one_better_only": c, "mcnemar_exact_p": round(min(1.0, pval), 4),
               "mean_cost_diff_units_two_minus_one": round(sum(dcost) / n, 1)}
        print(json.dumps({"PAIRED_VS_ONE_ROUTER": cmp}, indent=1), flush=True)

    manifest = {"version": VERSION, "rundir": a.rundir, "run_version": man["version"], "run_sha256": man["sha256"],
                "inputs": inputs, "sha256": hashes,
                "mode": {"no_human": bool(man.get("no_human", False)), "unpriced": bool(man.get("unpriced", False)),
                         "price": man.get("price_setting", "operating"), "cap_decision": bool(man.get("cap_decision_amendment", True)),
                         "router2_only": bool(man.get("router2_only", False)), "report_stage": bool(man.get("report_stage", False)),
                         "ruler": man.get("ruler", "em")},
                "from_scores": bool(a.from_scores), "decision_rule": "greedy argmax at every stage (K=1)",
                "result": result, "paired_vs_one_router": cmp}
    json.dump(manifest, open(guard, "w"), indent=2)
    print(json.dumps({"TEST_READ": True, "manifest": guard}), flush=True)


if __name__ == "__main__":
    main()
