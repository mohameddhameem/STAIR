#!/usr/bin/env python3
# =============================================================================
# tworouter_method_test_read_v22_DRAFT.py — v2.2 DRAFT 2026-12-12 (for Jonathan's three checks; NOT yet run)
# v2.2 = v2.1 reading runs of tworouter_method_trainer_v22_DRAFT.py (adds --grpo to training only; the read is unchanged: stage-level path tree).
# v2.1 = v2.0 reading runs of tworouter_method_trainer_v21_DRAFT.py: adds --one-router (one adapter answers every stage), checked against the manifest.
# v2.0 = v1.4 reading runs of tworouter_method_trainer_v20_DRAFT.py (routing method: at most two executions per stage).
# v1.4 = v1.3 reading runs of tworouter_design_trainer_v16_DRAFT.py: adds --penalty-ref and --lookup-outcomes, checked against the manifest.
# v1.3 = v1.2 (left unchanged for the runs in progress) reading runs of tworouter_design_trainer_v15_DRAFT.py:
#   adds --doctor-completes and --unpriced, both checked against the training manifest.
# The ONE held-out read of an experiment 3 run (tworouter_design_trainer_DRAFT.py): the two trained routers decide
# greedily on the 150 held-out instances; outcomes are the stored ones, exactly as in training (module D, unchanged).
# Guards: refuses if the run has no manifest, if validation did not beat the declared bar, if the prices / ruler in the
#   manifest differ from this read's, or if this run has been read before (test_read_manifest.json exists).
# Writes into the run folder: test_read_manifest.json and test_scores.jsonl (one line per instance: the choice at each
#   stage, exact and lenient correctness, AI cost) — the by-task table is built from that file.
# USAGE:  <slr-env python> tworouter_design_test_read_DRAFT.py --run-dir <run folder> [--dry-run]
#   --dry-run: builds the held-out rows and every path, prints the counts; no model, writes nothing, needs no run folder.
# =============================================================================
import os, sys, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_method_trainer_v22_DRAFT as D
from tworouter_method_trainer_v25_DRAFT import apply_weak_cost_factor   # v2.4: the same function the trainer applies
T = D.T
VERSION = "tworouter_method_test_read v2.4 DRAFT 2026-12-17 (v2.3 + --price-weak / --price-strong, checked against the manifest; v2.2 + --report-below-bar)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=None, dest="run_dir")
    ap.add_argument("--price", choices=["lower", "central", "operating"], default="operating")
    ap.add_argument("--failure-cost", type=float, default=None, dest="failure_cost")
    ap.add_argument("--ruler", choices=["em", "lenient"], default="lenient")
    ap.add_argument("--no-human", action="store_true", dest="no_human", help="v1.1: read of an all-AI (--no-human) training run")
    ap.add_argument("--fix-router1", action="store_true", dest="fix_router1")
    ap.add_argument("--fix-router2", action="store_true", dest="fix_router2")
    ap.add_argument("--doctor-completes", action="store_true", dest="doctor_completes")
    ap.add_argument("--unpriced", action="store_true")
    ap.add_argument("--penalty-ref", choices=["strong", "escalate"], default="strong", dest="penalty_ref")
    ap.add_argument("--lookup-outcomes", choices=["v1", "v2"], default="v1", dest="lookup_outcomes")
    ap.add_argument("--one-router", action="store_true", dest="one_router")
    ap.add_argument("--report-below-bar", action="store_true", dest="report_below_bar",
                    help="v2.3 (Jonathan, 15 Dec 2026): read a run whose validation did NOT beat its bar; the result is marked as such. "
                         "Still one read per router; every such run is reported, none is selected")
    ap.add_argument("--price-weak", type=float, default=None, dest="price_weak", help="v2.4: as in training (USD per million tokens of the weak model)")
    ap.add_argument("--price-strong", type=float, default=None, dest="price_strong", help="v2.4: as in training (USD per million tokens of the strong model)")
    ap.add_argument("--dry-run", action="store_true", dest="dry_run")
    a = ap.parse_args()
    T.RULER = a.ruler; T.HANDOVER_B = True; T.UNPRICED = a.unpriced
    D.PENALTY_REF = a.penalty_ref; D.LOOKUP_OUT = f"{D.RUNS}/lookup_outcomes_{a.lookup_outcomes}.json"
    man = None
    if not a.dry_run:
        assert a.run_dir, "--run-dir is required"
        mp = os.path.join(a.run_dir, "manifest.json"); out_m = os.path.join(a.run_dir, "test_read_manifest.json")
        if os.path.exists(out_m): raise SystemExit(f"REFUSING: {out_m} exists — this router has had its one held-out read")
        if not os.path.exists(mp): raise SystemExit(f"REFUSING: {mp} missing — no finished training")
        man = json.load(open(mp))
        if man.get("smoke"): raise SystemExit("REFUSING: this is a smoke run")
        bar, v = man.get("kill_baseline"), man["final_fullval"]["val_meanR_delivered"]
        below_bar = bar is None or not v > bar
        if below_bar and not a.report_below_bar: raise SystemExit(f"REFUSING: validation {v} did not beat the declared bar {bar} — no held-out read")
        if a.report_below_bar and not below_bar: raise SystemExit(f"REFUSING: --report-below-bar is only for a run below its bar; validation {v} beat the bar {bar}")
        if below_bar: print(f"[below bar] validation {v} did not beat the bar {bar}; read under --report-below-bar and marked", flush=True)
        assert man["ruler"] == a.ruler and man["failure_cost_sgd"] == a.failure_cost and bool(man.get("no_human")) == a.no_human and bool(man.get("fix_router1")) == a.fix_router1 and bool(man.get("fix_router2")) == a.fix_router2 and bool(man.get("doctor_completes")) == a.doctor_completes and bool(man.get("unpriced")) == a.unpriced and man.get("penalty_ref", "strong") == a.penalty_ref and man.get("lookup_outcomes", "v1") == a.lookup_outcomes, "ruler / failure cost / --no-human / fixed router / --doctor-completes / --unpriced differ from the training run"
        assert bool(man.get("one_router")) == a.one_router, "--one-router differs from the training manifest"
        assert man.get("price_weak_usd_per_million") == a.price_weak and man.get("price_strong_usd_per_million") == a.price_strong, "--price-weak / --price-strong differ from the training manifest"
        print(f"{VERSION} | run {a.run_dir} | validation {v} > bar {bar}", flush=True)

    rho, C_H, C_F = T.load_prices(a.price)
    if a.failure_cost is not None:
        C_F = {t: float(a.failure_cost) for t in C_F}; rho = {t: a.failure_cost / C_H[t] for t in C_H}
    if man: assert all(abs(man["rho_by_task"][t] - rho[t]) < 1e-9 for t in rho), "prices differ from the training run"
    rows = T.build_rows(rho, C_H, C_F, True, splits=("test",), router2_only=True, report_stage=True, ruler=a.ruler, no_human=a.no_human)
    counts = D.extend_rows(rows, need_report_after_order=not a.dry_run, fix_router1=a.fix_router1, fix_router2=a.fix_router2, doctor_completes=a.doctor_completes)
    assert (a.price_weak is None) == (a.price_strong is None), "--price-weak and --price-strong go together"
    if a.price_weak is not None:   # v2.4: cost by price per token, exactly as in training
        f = (a.price_weak / 7.0) / (a.price_strong / 72.0)
        if man: assert abs(man["weak_cost_factor"] - f) < 1e-12, "the weak-cost factor differs from the training manifest"
        apply_weak_cost_factor(rows, f, D.LOOKUP_OUT)
        print(f"[held-out] cost by PRICE per token: weak {a.price_weak}, strong {a.price_strong} USD per million tokens -> every cost of the weak model x {f:.4f}", flush=True)
    test = rows["test"]; assert len(test) == 150, len(test)
    print("[held-out] " + json.dumps(dict(sorted(counts.items())), indent=1), flush=True)
    n_paths = sum(len(D.tree(r)) for r in test)
    A = D.anchors(test); best = max(A.items(), key=lambda kv: kv[1])
    print(f"[held-out] {n_paths} paths over 150 instances; high-risk {sum(r['high'] for r in test)}", flush=True)
    if a.dry_run:
        print("[dry-run] no router, no reference numbers printed for held-out; OK — nothing written", flush=True); return

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(T.MODEL)
    def one_id(s):
        ids = tok.encode(s, add_special_tokens=False); assert len(ids) == 1; return ids[0]
    idx_of = {c: one_id(c) for c in "WSH"}
    base = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.float16, device_map="cuda")
    model = PeftModel.from_pretrained(base, os.path.join(a.run_dir, "best_adapter", "router1"), adapter_name="router1")
    model.load_adapter(os.path.join(a.run_dir, "best_adapter", "router2"), adapter_name="router2"); model.eval()

    def probs(n):
        model.set_adapter("router1" if a.one_router else f"router{n['router']}")
        msgs = [{"role": "system", "content": n["sys"]}, {"role": "user", "content": n["user"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids): ids = ids["input_ids"]
        out = model(input_ids=ids.to("cuda"), logits_to_keep=1).logits[0, -1]
        return torch.softmax(torch.stack([out[idx_of[c]] for c in n["opts"]]), 0).tolist()

    c = collections.Counter(); tot_r = tot_cost = 0.0; esc = sum(r["cw"] + r["cs"] for r in test); lines = []
    with torch.no_grad():
        for r in test:
            pr = {k: probs(D.node(r, k)) for k in D.nodes_of(r)}
            g = {k: D.node(r, k)["opts"][max(range(len(p)), key=p.__getitem__)] for k, p in pr.items()}
            hit = [(p, lf) for p, lf in D.tree(r) if all(g[k] == ch for k, ch in p)]
            assert len(hit) == 1, f"{r['tid']}: {len(hit)} greedy paths"
            path, lf = hit[0]; q_train = lf["q_len"] if a.ruler == "lenient" else lf["q_em"]
            tot_r += D.R_of(r, lf); tot_cost += lf["cost"]; c["em"] += lf["q_em"]; c["len"] += lf["q_len"]
            if lf["lookup"]: c["lookup_" + lf["lookup"]] += 1
            if lf["rep"]: c[("report_after_doctor_" if lf["doctor"] else "report_after_order_") + lf["rep"]] += 1
            c["dec_" + lf["dec"] + ("_high" if r["high"] else "_low")] += 1
            if r["high"]:
                c["tier_n"] += 1; c["tier_em"] += lf["q_em"]; c["tier_len"] += lf["q_len"]
                if lf["doctor"]: c["doctor_x100"] += int(round(100 * r["C_H"]))
                elif not q_train: c["tier_failed_ai"] += 1; c["failure_x100"] += int(round(100 * r["C_F"]))
            lines.append({"idx": r["idx"], "tid": r["tid"], "task": r["task"], "high": r["high"], "path": [[str(k), ch] for k, ch in path],
                          "first_lookup": lf["lookup"], "decision": lf["dec"], "report": lf["rep"], "doctor": lf["doctor"],
                          "q_em": lf["q_em"], "q_len": lf["q_len"], "ai_cost": round(lf["cost"], 2),
                          "probs": {str(k): [round(x, 4) for x in p] for k, p in pr.items()}})
    res = {"acc_pct_em": round(100 * c["em"] / 150, 2), "acc_pct_lenient": round(100 * c["len"] / 150, 2),
           "cost_pct_always_escalate": round(100 * tot_cost / esc, 1), "mean_ai_cost": round(tot_cost / 150, 1), "meanR": round(tot_r / 150, 4),
           "first_lookup": {"weak": c["lookup_W"], "strong": c["lookup_S"]},
           "decision_low": {"weak": c["dec_W_low"], "strong": c["dec_S_low"]},
           "decision_high": {"weak": c["dec_W_high"], "strong": c["dec_S_high"], "doctor": c["dec_H_high"]},
           "report_after_doctor": {"weak": c["report_after_doctor_W"], "strong": c["report_after_doctor_S"]},
           "report_after_order": {"weak": c["report_after_order_W"], "strong": c["report_after_order_S"]},
           "high_tier": {"n": c["tier_n"], "correct_em": c["tier_em"], "correct_lenient": c["tier_len"], "failed_ai_decisions": c["tier_failed_ai"],
                         "doctor_cost_sgd": c["doctor_x100"] / 100, "failure_cost_sgd": c["failure_x100"] / 100},
           "best_fixed_policy_on_held_out": {"policy": list(best[0]), "meanR": round(best[1], 4)}}
    with open(os.path.join(a.run_dir, "test_scores.jsonl"), "w") as f:
        for ln in lines: f.write(json.dumps(ln) + "\n")
    json.dump({"version": VERSION, "cost_measure": "price per token" if a.price_weak is not None else "model size", "price_weak_usd_per_million": a.price_weak, "price_strong_usd_per_million": a.price_strong, "below_bar_read": bool(a.report_below_bar), "run_dir": a.run_dir, "trainer_version": man["version"], "script_sha": T.sha256(os.path.abspath(__file__)),
               "ruler": a.ruler, "one_router": a.one_router, "no_human": a.no_human, "fix_router1": a.fix_router1, "fix_router2": a.fix_router2, "doctor_completes": a.doctor_completes, "unpriced": a.unpriced, "penalty_ref": a.penalty_ref, "lookup_outcomes": a.lookup_outcomes, "price": a.price, "failure_cost_sgd": a.failure_cost, "results": res}, open(out_m, "w"), indent=2)
    h = res["high_tier"]
    print(f"HELD-OUT ({'one read, VALIDATION BELOW ITS BAR' if a.report_below_bar else 'one read'}): exact {res['acc_pct_em']} % | lenient {res['acc_pct_lenient']} % | AI cost {res['cost_pct_always_escalate']} % of always-escalate | "
          f"first lookup: weak {c['lookup_W']}, strong {c['lookup_S']} | high-risk decisions: doctor {c['dec_H_high']} of {h['n']}, weak {c['dec_W_high']}, strong {c['dec_S_high']}, "
          f"failed AI decisions {h['failed_ai_decisions']}, doctor SGD {h['doctor_cost_sgd']}, tier correct exact {h['correct_em']} / lenient {h['correct_lenient']} | "
          f"reports after the doctor: weak {c['report_after_doctor_W']}, strong {c['report_after_doctor_S']}; after an order: weak {c['report_after_order_W']}, strong {c['report_after_order_S']}", flush=True)


if __name__ == "__main__":
    main()
