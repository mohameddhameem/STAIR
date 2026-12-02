#!/usr/bin/env python3
# tworouter_continuation_cost.py v1.0 (2 Dec 2026) — READ-ONLY, no model calls. Accuracy and cost of the two doctor
# patterns on the 30 high-risk TEST instances (tasks 5 and 9), from stored episodes only:
#   AI -> Human -> Human  (terminal hand-off, Training 5b/6b semantics): the weak model runs to the trainer's first
#       decision stage (Router 2); the doctor takes that stage and everything after; the instance counts correct
#       (doctor assumed to apply the guideline). AI cost = weak cost through that stage (trainer's c_w,t).
#   AI -> Human -> AI     (continuation, Run B): the weak model runs to the doctor's stage of
#       tworouter_doctor_continuations (task 9: its round-1 order attempt, so 0 weak rounds before the doctor;
#       task 5: the end of the attempt); the doctor decides; a model continues. AI cost = weak cost before the doctor
#       + the continuation calls (tokens as recorded by vLLM, AgentTTS units, 7B or 72B). Correct = refsol (strict).
# Doctor cost = C_H per task from tier_prices_v1_computed.json (same doctor price in both patterns: the doctor makes
# the same decision; the report stage is not priced separately). Always-escalate on the same 30 = sum(c_w + c_s).
# USAGE: python3 tworouter_continuation_cost.py
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_trainer as T
from tworouter_doctor_stage import walk, decision_kind
from stair_common import cost as C

RUNS = {"weak": ("/mnt/hdd/jonathan/runs/mab/doctor_continuations_v01/overall.json", 7.0),
        "strong": ("/mnt/hdd/jonathan/runs/mab/doctor_continuations_strong_test/overall.json", 72.0)}

def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(T.WEAK_TOK)
    rho, C_H, C_F = T.load_prices("operating")
    rows = T.build_rows(rho, C_H, C_F, cap_decision=True, splits=("test",), tok=tok)["test"]
    hi = {r["idx"]: r for r in rows if r["high"]}
    assert len(hi) == 30, len(hi)
    W = T.load_episodes(T.WEAK)
    cont = {k: {x["index"]: x for x in json.load(open(p))["custom"]["raw_results"]} for k, (p, _) in RUNS.items()}
    esc = sum(r["cw"] + r["cs"] for r in hi.values())
    out = collections.defaultdict(lambda: collections.Counter())
    lines = []
    for i, r in sorted(hi.items()):
        task = r["task"]
        dec = [s for s in r["stages"] if s["router"] == 2][0]           # trainer's first decision stage
        term_ai = dec["cw_t"]
        cum = T.weak_costs_by_round(W[i], tok)
        k = next((k for k, act, _ in walk(W[i]) if decision_kind(act)), None)
        pre = (cum[k - 2] if k and k > 1 else 0.0) if k else cum[-1]   # weak cost before the doctor's stage
        for pat, ai, ok in [("AI -> Human -> Human", term_ai, 1)]:
            for g in (task, "all"):
                o = out[(pat, g)]; o["n"] += 1; o["correct"] += ok; o["ai"] += ai; o["sgd"] += r["C_H"]; o["stages_ai"] += dec["round"]
        row = [r["tid"], task, f"term AI {term_ai:.1f} (to round {dec['round']}, {dec['stype']})", f"pre {pre:.1f}"]
        for name, (p, params) in RUNS.items():
            c = cont[name].get(i)
            if c is None: continue
            post = sum(C.units(params, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)) for u in c["usage"])
            ok = int(c["status"] == "completedCorrect"); pat = f"AI -> Human -> AI ({name} after)"
            for g in (task, "all"):
                o = out[(pat, g)]; o["n"] += 1; o["correct"] += ok; o["ai"] += pre + post; o["sgd"] += r["C_H"]
                o["stages_ai"] += (k - 1 if k else len(cum)) + c["continuation_rounds"]
            row.append(f"{name}: post {post:.1f} ok {ok}")
        lines.append(" | ".join(row))
    print("per instance:"); [print("  " + l) for l in lines]
    print(f"\nalways-escalate AI cost on these 30 = {esc:.1f} units")
    print("pattern | group | n | accuracy | AI cost (units) | AI cost % of always-escalate | doctor SGD | mean AI stages")
    for (pat, g), o in sorted(out.items(), key=lambda x: (x[0][1] != "all", x[0][1], x[0][0])):
        e = esc if g == "all" else sum(r["cw"] + r["cs"] for r in hi.values() if r["task"] == g)
        print(f"  {pat} | {g} | {o['n']} | {100*o['correct']/o['n']:.1f} % | {o['ai']:.1f} | {100*o['ai']/e:.1f} % | {o['sgd']:.2f} | {o['stages_ai']/o['n']:.1f}")

if __name__ == "__main__":
    main()
