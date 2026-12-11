#!/usr/bin/env python3
# tworouter_lookup_outcomes_v2.py v2.0 (11 Dec 2026) = v1.0 with ONE change: the weak model's continuation after the strong
# lookup is read from lookup_branches_form_v01 (hand-over text: guideline + answer form; correction 2 of 11 Dec); the strong
# lookups are still those of lookup_branches_v01. Writes lookup_outcomes_v2.json. Original header follows.
# tworouter_lookup_outcomes.py v1.0 (9 Dec 2026) — READ-ONLY on the runs, no model calls. Builds the table the
# both-routers trainer reads for the NEW choice of the lookup router (Jonathan's rule, 8 Dec): weak model first; the
# lookup router keeps its lookup or escalates THAT lookup to the strong model; the strong model's result is the input
# to the next stage; the weak model goes first again.
# Source: lookup_branches_v01 (run 8-9 Dec, generator sha 5e0440c39de2), the variant in which the strong model does NOT
# receive the weak model's failed attempt, FIRST lookup only (round 1) — both restrictions follow the 9 Dec outcomes.
# Per instance with a lookup it records:
#   strong_action / strong_reply  the strong model's lookup and the record system's reply (what the next stage receives)
#   units_S_lookup                AI cost of that one strong turn (AgentTTS units, tokens recorded by vLLM)
#   weak_prepared                 what the weak model then prepares (its decision or final answer) — shown to Router 2
#   units_W_cont                  AI cost of the weak model's continuation
#   q_em / q_len                  whether the weak model's finished task is correct (exact; lenient on the high-risk tier,
#                                 same rule as tworouter_tier_outcomes.py)
#   strong_same_first_turn        True when the strong model's lookup equals the first turn of its own stored attempt —
#                                 then "lookup by strong, decision by strong" IS the always-strong attempt (no new run)
# Writes runs/mab/lookup_outcomes_v1.json (refuses to overwrite). Prints train and validation counts only.
# Needs the FHIR server (lenient re-scoring on the tier). USAGE: <slr-env python> tworouter_lookup_outcomes.py
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tworouter_doctor_continuations import load_refsol, Msg, Res, FHIR, DATA
from tworouter_doctor_stage import gold
from stair_common import score, cost as C

MAB = "/mnt/hdd/jonathan/medagentbench"; RUNS = "/mnt/hdd/jonathan/runs/mab"
BR = f"{RUNS}/lookup_branches_v01"; BRW = f"{RUNS}/lookup_branches_form_v01"; OUT = f"{RUNS}/lookup_outcomes_v2.json"
STRONG = f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"
TABLE = f"{RUNS}/training1_table.json"

def units(params_b, usage):
    us = usage if isinstance(usage, list) else [usage]
    return round(sum(C.units(params_b, u.get("prompt_tokens", 0), u.get("completion_tokens", 0)) for u in us if u), 3)

def main():
    assert not os.path.exists(OUT), f"{OUT} exists - refusing to overwrite"
    utils, refsol = load_refsol()
    data = json.load(open(DATA)); case = {c["id"]: c for c in data}
    split = {t["idx"]: t["split"] for t in json.load(open(TABLE))}
    strong_own = {r["index"]: r for r in json.load(open(STRONG))["custom"]["raw_results"]}
    S = {r["index"]: r for r in map(json.loads, open(f"{BR}/strong.jsonl")) if r["round"] == 1}
    W = {r["index"]: r for r in map(json.loads, open(f"{BRW}/weak.jsonl")) if r["round"] == 1}
    out = {}; c = collections.Counter()
    assert set(W) == {i for i in S if S[i]["kind"].startswith("lookup")}, "the weak pass with hand-over is not complete"
    for i in sorted(S):
        s = S[i]; sp = split[i]; cid = data[i]["id"]; task = int(cid.split("_")[0][4:]); high = task in (5, 9)
        assert s["kind"].startswith("lookup"), f"{cid}: strong turn at round 1 is '{s['kind']}'"
        w = W[i]; h = w["history"]
        k = next(j for j, m in enumerate(h) if m.get("actor") == "strong model")       # the strong model's lookup
        cont = [m for m in h[k + 2:] if m["role"] == "agent"]                          # the weak model's turns after it
        own_first = next((m["content"] for m in strong_own[i]["history"] if m["role"] == "agent"), None)
        em = int(w["status"] == "completedCorrect"); ln = em
        if high and not em and w.get("result") is not None:
            lv, _, _ = gold(task, case[cid]["eval_MRN"], FHIR)
            if lv is not None and score.lenient(w["result"], [str(lv)]):
                ln = int(refsol.__dict__[f"task{task}"](case[cid], Res([Msg(m["role"], m["content"]) for m in h], json.dumps([lv])), FHIR) is True)
        out[i] = {"tid": cid, "split": sp, "strong_action": s["action"], "strong_reply": s["reply"], "strong_kind": s["kind"],
                  "units_S_lookup": units(72.0, s["usage"]), "weak_prepared": (cont[0]["content"] if cont else None),
                  "weak_turns": len(cont), "weak_status": w["status"], "units_W_cont": units(7.0, w["usage"]),
                  "q_em": em, "q_len": ln, "strong_same_first_turn": (own_first is not None and own_first.strip() == s["action"].strip())}
        if sp != "test":
            c["n"] += 1; c["em"] += em; c["len"] += ln; c["same_first"] += out[i]["strong_same_first_turn"]
            c["answered"] += s["kind"] == "lookup answered"; c["one_turn"] += len(cont) == 1
            c["prepared_FINISH"] += bool(cont) and cont[0]["content"].strip().startswith("FINISH")
            c["prepared_POST"] += bool(cont) and cont[0]["content"].strip().startswith("POST")
    json.dump(out, open(OUT, "w"), indent=1)
    n_test = sum(1 for v in out.values() if v["split"] == "test")
    print(f"tworouter_lookup_outcomes v2.0 (weak continuation with hand-over) | instances with a first lookup: {len(out)} (train+validation {c['n']}, held-out {n_test} - not summarised)")
    print(f"train+validation: strong lookup answered {c['answered']} of {c['n']} | same as the first turn of the strong model's own attempt {c['same_first']} of {c['n']}")
    print(f"train+validation: weak model then prepares FINISH {c['prepared_FINISH']} / POST {c['prepared_POST']} | finishes in one turn {c['one_turn']} | correct exact {c['em']} / lenient {c['len']} of {c['n']}")
    ul = [v["units_S_lookup"] for v in out.values() if v["split"] != "test"]; uw = [v["units_W_cont"] for v in out.values() if v["split"] != "test"]
    print(f"train+validation: mean cost of the strong lookup {sum(ul)/len(ul):.1f} units | of the weak continuation {sum(uw)/len(uw):.1f} units")
    print(f"wrote {OUT}")

if __name__ == "__main__":
    main()
