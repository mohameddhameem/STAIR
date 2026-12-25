#!/usr/bin/env python3
# =============================================================================
# cost_tables_price_v3_DRAFT.py — v3.0 DRAFT 2026-12-25 (for Jonathan's line-by-line validation; NOT yet run)
# v3.0 = v2.0 (sha 202098328acf) with ONE change: the Together AI prices 0.30 / 1.20 / 0.10 (decided 23 Dec with Prof. Pan)
#   in place of the Fireworks prices 0.20 / 0.90 / 0.10. Runs trained with other prices (the 17 Dec runs) are refused by the
#   existing check. Everything else is v2.0:
# v2.0 = v1.0 + (1) Fireworks prices 0.20 / 0.90 / 0.10 (decided 17 Dec); (2) runs trained with the cost by price are read:
#   their stored cost is weak part x weak_cost_factor + strong part, and that is what is checked; (3) TABLE lines in the
#   reporting format of 18 Dec: accuracy @ FLOP cost (with router) / price (with router), % of always strong, router at
#   stages with a choice, one line per run and the mean over the runs of a scenario (name without the seed).
# READ-ONLY re-costing of finished MedAgentBench held-out reads. No model, no GPU, no router decision:
#   the route of every held-out instance is taken from the run's stored test_scores.jsonl, and the outcomes and
#   costs are the stored ones, built by the registered trainer module (tworouter_method_trainer_v22, unchanged).
# What it computes, for each run and for the fixed policies, on the same 150 held-out instances:
#   1. the AI cost split into the weak model's part and the strong model's part (units -> tokens),
#   2. the router's own calls and tokens (a: stages where the router had a choice, as evaluated;
#      b: every stage the route passes, as in deployment),
#   3. the cost by model size (today's units) and by price per token, without and with the router,
#      as % of always escalate (weak attempt + strong attempt, today's 100 %) and as % of always strong alone.
# Guards: refuses if the output folder exists; refuses a run with no held-out read; never writes into a run folder;
#   asserts that the re-built cost of every instance equals the stored one and that the split adds up.
# USAGE:  <slr-env python> cost_tables_price_v3_DRAFT.py --dry-run
#         <slr-env python> cost_tables_price_v3_DRAFT.py --out <new folder> --run-dir <run> [--run-dir <run> ...]
#   --dry-run: fixed policies only (always weak, always strong, always escalate); writes nothing.
# =============================================================================
import os, sys, re, json, csv, copy, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_method_trainer_v22_DRAFT as D
T = D.T
from stair_common import cost as C

VERSION = "cost_tables_price v3.0 DRAFT 2026-12-25"
PARAMS = {"weak": 7.0, "strong": 72.0, "router": 1.5}        # billions of parameters (Qwen2.5-7B, -72B, -1.5B)
PRICE = {"weak": 0.30, "strong": 1.20, "router": 0.10}       # USD per million tokens, input = output: Together AI prices (decided 23 Dec)


def tokens(units, model):
    """Tokens (input + output) behind a cost in units: the inverse of cost.units for one model."""
    return units * C.UNIT_GFLOPS / (2 * PARAMS[model])


def usd(tok, model):
    return tok * PRICE[model] / 1e6


def rows_for(man):
    """The 150 held-out rows, built exactly as the held-out read builds them, with the options of the training manifest."""
    T.RULER = man["ruler"]; T.HANDOVER_B = True; T.UNPRICED = bool(man.get("unpriced"))
    D.PENALTY_REF = man.get("penalty_ref", "strong"); D.LOOKUP_OUT = f"{D.RUNS}/lookup_outcomes_{man.get('lookup_outcomes', 'v1')}.json"
    rho, C_H, C_F = T.load_prices("operating")
    if man.get("failure_cost_sgd") is not None:
        C_F = {t: float(man["failure_cost_sgd"]) for t in C_F}; rho = {t: man["failure_cost_sgd"] / C_H[t] for t in C_H}
    rows = T.build_rows(rho, C_H, C_F, True, splits=("test",), router2_only=True, report_stage=True, ruler=man["ruler"], no_human=bool(man.get("no_human")))
    D.extend_rows(rows, need_report_after_order=True, fix_router1=bool(man.get("fix_router1")), fix_router2=bool(man.get("fix_router2")),
                  doctor_completes=bool(man.get("doctor_completes")))
    test = rows["test"]; assert len(test) == 150, len(test)
    return test


def weak_only(r, LO):
    """A copy of the row in which every execution of the strong model costs 0, so that the cost of a route in the
    copy is the weak model's part of that route. The three places where the strong model is charged in D.tree:
    its stored steps (s_cum), its report after the doctor (units_S) and its first lookup (inside b['pre'])."""
    z = copy.deepcopy(r)
    z["s_cum"] = [0.0] * len(z["s_cum"])
    if z.get("rstage") and "units_S" in z["rstage"]: z["rstage"]["units_S"] = 0.0
    if z["b"]: z["b"]["pre"] = z["b"]["pre"] - LO[z["idx"]]["units_S_lookup"]
    return z


def leaf_of(r, path):
    """The leaf of the stored route: path is the list of [node key, choice] written by the held-out read."""
    hit = [lf for p, lf in D.tree(r) if [[str(k), ch] for k, ch in p] == path]
    assert len(hit) == 1, f"{r['tid']}: {len(hit)} routes match the stored path {path}"
    return hit[0]


def node_key(k):
    return int(k) if k.isdigit() else k


def stages_on_route(r, path, lf):
    """Every router stage the route passes, including the stages where only one option was offered (the router
    would still be called there in deployment). Follows D.tree: first lookup escalated -> stage 0, then node b;
    otherwise the stages in order up to the decision stage where the strong model or the doctor was chosen;
    then the report stage, if the route has one."""
    st = r["stages"]
    if r["lk"] and path and path[0] == ["0", "S"]:
        nodes = [st[0], r["b"]]
    else:
        stop = [int(k) for k, ch in path if k.isdigit() and ch != "W"]
        nodes = st[: stop[0] + 1] if stop else list(st)
    if lf["rep"] is not None:
        nodes.append(r["rstage"] if lf["doctor"] else r["ro"])
    assert all(n is not None for n in nodes), f"{r['tid']}: a stage on the route is missing"
    return nodes


def router_tokens(tok, n):
    """Input tokens of one router call (system + user in the chat template, as the held-out read sends it)."""
    ids = tok.apply_chat_template([{"role": "system", "content": n["sys"]}, {"role": "user", "content": n["user"]}], add_generation_prompt=True)
    if not isinstance(ids, list): ids = ids["input_ids"]
    return len(ids)


def report(name, uw, us, r_calls, r_in, base):
    """One line per policy: cost by model size and by price, without and with the router, against both references.
    uw, us: units of the weak and the strong model; r_calls, r_in: router calls and input tokens (each call writes 1 token)."""
    tw, ts, tr = tokens(uw, "weak"), tokens(us, "strong"), r_in + r_calls
    size, size_r = uw + us, uw + us + C.units(PARAMS["router"], r_in, r_calls)
    price, price_r = usd(tw, "weak") + usd(ts, "strong"), usd(tw, "weak") + usd(ts, "strong") + usd(tr, "router")
    pct = lambda x, ref: round(100 * x / ref, 1)
    out = {"policy": name, "units_weak": round(uw, 1), "units_strong": round(us, 1), "tokens_weak": round(tw), "tokens_strong": round(ts),
           "router_calls": r_calls, "router_tokens": tr,
           "size_pct_always_escalate": pct(size, base["size_esc"]), "size_pct_always_escalate_with_router": pct(size_r, base["size_esc"]),
           "size_pct_always_strong": pct(size, base["size_strong"]), "size_pct_always_strong_with_router": pct(size_r, base["size_strong"]),
           "price_pct_always_escalate": pct(price, base["price_esc"]), "price_pct_always_escalate_with_router": pct(price_r, base["price_esc"]),
           "price_pct_always_strong": pct(price, base["price_strong"]), "price_pct_always_strong_with_router": pct(price_r, base["price_strong"]),
           "usd_per_instance": round(price / 150, 6), "usd_per_instance_with_router": round(price_r / 150, 6)}
    print("RESULT " + json.dumps(out), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", action="append", default=[], dest="run_dirs")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", dest="dry_run")
    a = ap.parse_args()
    print(f"{VERSION} | script sha {T.sha256(os.path.abspath(__file__))[:12]} | prices {PRICE} | read-only", flush=True)
    if not a.dry_run:
        assert a.out and a.run_dirs, "--out and at least one --run-dir are required (or --dry-run)"
        if os.path.exists(a.out): raise SystemExit(f"REFUSING: {a.out} exists — pass a new --out")
        for d in a.run_dirs:
            assert os.path.abspath(a.out) != os.path.abspath(d) and not os.path.abspath(a.out).startswith(os.path.abspath(d) + os.sep), "--out must not be inside a run folder"
            for f in ("manifest.json", "test_read_manifest.json", "test_scores.jsonl"):
                if not os.path.exists(os.path.join(d, f)): raise SystemExit(f"REFUSING: {d}/{f} missing — no finished held-out read")

    # ---- fixed policies on the 150 held-out instances (the references) ----------------------------------------
    test = rows_for({"ruler": "em"})
    cw, cs = sum(r["cw"] for r in test), sum(r["cs"] for r in test)
    base = {"size_esc": cw + cs, "size_strong": cs,
            "price_esc": usd(tokens(cw, "weak"), "weak") + usd(tokens(cs, "strong"), "strong"), "price_strong": usd(tokens(cs, "strong"), "strong")}
    print(f"[references] mean units per instance: weak attempt {cw / 150:.1f}, strong attempt {cs / 150:.1f}, always escalate {(cw + cs) / 150:.1f}", flush=True)
    results = [report("always weak", cw, 0.0, 0, 0, base), report("always strong", 0.0, cs, 0, 0, base), report("always escalate (weak attempt + strong attempt)", cw, cs, 0, 0, base)]
    if a.dry_run:
        print("[dry-run] fixed policies only; nothing written", flush=True); return

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.MODEL)              # the router's tokenizer, as in the held-out read
    lines = []; cache = {}
    for d in a.run_dirs:
        man = json.load(open(os.path.join(d, "manifest.json"))); name = os.path.basename(d.rstrip("/"))
        key = json.dumps([man["ruler"], bool(man.get("no_human")), bool(man.get("doctor_completes")), bool(man.get("fix_router1")), bool(man.get("fix_router2")),
                          bool(man.get("unpriced")), man.get("lookup_outcomes", "v1"), man.get("failure_cost_sgd")])
        if key not in cache:
            rows = rows_for(man); cache[key] = (rows, {int(k): v for k, v in json.load(open(D.LOOKUP_OUT)).items()})
        rows, LO = cache[key]; by_idx = {r["idx"]: r for r in rows}
        assert abs(sum(r["cw"] for r in rows) - cw) < 1e-6 and abs(sum(r["cs"] for r in rows) - cs) < 1e-6, "the references differ between runs"
        scores = [json.loads(x) for x in open(os.path.join(d, "test_scores.jsonl"))]; assert len(scores) == 150, len(scores)
        f = float(man.get("weak_cost_factor") or 1.0)        # v2.0: 1 = trained with the cost by model size; else trained with the cost by price
        if f != 1.0:
            assert (man["price_weak_usd_per_million"], man["price_strong_usd_per_million"]) == (PRICE["weak"], PRICE["strong"]), f"{name}: trained with other prices than {PRICE}"
            assert abs(f - (PRICE["weak"] / PARAMS["weak"]) / (PRICE["strong"] / PARAMS["strong"])) < 1e-9, f"{name}: weak cost factor {f} does not follow from the prices"
        uw = us = 0.0; ca = ta = cb = tb = em = 0
        for s in scores:
            r = by_idx[s["idx"]]; lf = leaf_of(r, s["path"]); w = leaf_of(weak_only(r, LO), s["path"])["cost"]; strong = lf["cost"] - w
            assert abs(f * w + strong - s["ai_cost"]) < 0.006, f"{s['tid']}: re-built cost {f * w + strong:.3f} (weak part x {f:.4f} + strong part) != stored {s['ai_cost']}"
            used_strong = "S" in (lf["lookup"], lf["dec"], lf["rep"])
            assert strong > -1e-6 and (strong > 1e-6) == used_strong, f"{s['tid']}: strong part {strong:.4f} but strong model used = {used_strong}"
            a_nodes = [D.node(r, node_key(k)) for k, _ in s["path"]]; b_nodes = stages_on_route(r, s["path"], lf)
            assert all(any(n is m for m in b_nodes) for n in a_nodes), f"{s['tid']}: a stage with a choice is not on the route"
            ia, ib = sum(router_tokens(tok, n) for n in a_nodes), sum(router_tokens(tok, n) for n in b_nodes)
            uw += w; us += strong; ca += len(a_nodes); ta += ia; cb += len(b_nodes); tb += ib; em += s["q_em"]
            lines.append({"run": name, "idx": s["idx"], "tid": s["tid"], "task": s["task"], "high": int(s["high"]), "path": json.dumps(s["path"]),
                          "first_lookup": lf["lookup"], "decision": lf["dec"], "report": lf["rep"], "q_em": s["q_em"],
                          "units_total": round(lf["cost"], 2), "units_weak": round(w, 2), "units_strong": round(strong, 2),
                          "tokens_weak": round(tokens(w, "weak")), "tokens_strong": round(tokens(strong, "strong")),
                          "router_calls_with_choice": len(a_nodes), "router_tokens_with_choice": ia + len(a_nodes),
                          "router_calls_every_stage": len(b_nodes), "router_tokens_every_stage": ib + len(b_nodes)})
        print(f"[{name}] exact {100 * em / 150:.2f} % | trained with the cost by {'price' if f != 1.0 else 'model size'} | router calls: with a choice {ca}, every stage {cb}", flush=True)
        for label, rc, ri in (("router at stages with a choice", ca, ta), ("router at every stage", cb, tb)):
            x = report(f"{name} | {label}", uw, us, rc, ri, base); x["exact_pct"] = round(100 * em / 150, 2); results.append(x)
            x["run"] = name; x["router_charged"] = label; x["trained_with_cost_by"] = "price" if f != 1.0 else "model size"

    # ---- v2.0: reporting format of 18 Dec: accuracy @ FLOP cost (with router) / price (with router), % of always strong ----
    table = [x for x in results if x.get("router_charged") == "router at stages with a choice"]; groups = {}
    print("TABLE | accuracy @ FLOP cost (with router) / price (with router), % of always strong | always strong: 54.00 @ 100 / 100 is the reference", flush=True)
    for x in table:
        print(f"TABLE | {x['run']} | {x['exact_pct']:.2f} @ {x['size_pct_always_strong_with_router']:.1f} / {x['price_pct_always_strong_with_router']:.1f}", flush=True)
        groups.setdefault(re.sub(r"_s\d+$", "", x["run"]), []).append(x)
    for g, xs in groups.items():
        m = lambda k: sum(x[k] for x in xs) / len(xs)
        print(f"TABLE MEAN of {len(xs)} | {g} | {m('exact_pct'):.2f} @ {m('size_pct_always_strong_with_router'):.1f} / {m('price_pct_always_strong_with_router'):.1f}"
              f" | range: accuracy {min(x['exact_pct'] for x in xs):.2f}-{max(x['exact_pct'] for x in xs):.2f}", flush=True)

    os.makedirs(a.out)
    json.dump({"version": VERSION, "script_sha": T.sha256(os.path.abspath(__file__)), "prices_usd_per_million": PRICE, "params_b": PARAMS,
               "run_dirs": a.run_dirs, "results": results}, open(os.path.join(a.out, "cost_tables.json"), "w"), indent=2)
    with open(os.path.join(a.out, "cost_by_instance.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(lines[0].keys())); wr.writeheader(); wr.writerows(lines)
    print(f"written: {a.out}/cost_tables.json and cost_by_instance.csv ({len(lines)} rows)", flush=True)


if __name__ == "__main__":
    main()
