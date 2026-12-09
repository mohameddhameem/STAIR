#!/usr/bin/env python3
# tworouter_tier_outcomes.py v1.0 (2 Dec 2026) — READ-ONLY, no model calls. Builds the high-risk outcome table that
# trainer v0.9.2 reads for AI -> doctor -> AI: for each of the 60 high-risk instances (tasks 5 and 9, all splits),
# EM and lenient correctness of
#   qw   : the weak model's own episode            qs   : the strong model's own episode
#   cw_r : the weak model's report after the doctor (continuation, doctor at the trainer's decision stage)
#   cs_r : the strong model's report after the doctor
# and the AI cost of each continuation in AgentTTS units (tokens recorded by vLLM). EM = the stored refsol status.
# Lenient = the HotpotQA standard ruler (stair_common.score.lenient, unchanged): where the final answer matches the
# ground-truth value, refsol re-scores the episode with the answer replaced by "[value]" (order part still checked by
# refsol). Same rule as tworouter_lenient_rescore.py v1.0. Needs the FHIR server.
# Writes runs/mab/tier_outcomes_v1.json.
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tworouter_doctor_continuations import load_refsol, Msg, Res, FHIR, DATA
from tworouter_doctor_stage import gold
from stair_common import score, cost as C

MAB = "/mnt/hdd/jonathan/medagentbench"; RUNS = "/mnt/hdd/jonathan/runs/mab"
OWN = {"qw": (f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json", None),
       "qs": (f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json", None)}
# continuation sources per (report model, task): list of run files, merged by instance index
CONT = {("cw_r", 5): [f"{RUNS}/doctor_continuations_v01/overall.json"],                       # weak, task 5, all 30 (doctor at end)
        ("cw_r", 9): [f"{RUNS}/doctor_continuations_weak_t9trainer/overall.json"],            # weak, task 9, doctor at trainer stage
        ("cs_r", 5): [f"{RUNS}/doctor_continuations_strong_test/overall.json",                # strong, task 5 test 15
                      f"{RUNS}/doctor_continuations_strong_t5calibval/overall.json"],         # strong, task 5 calib/val 15
        ("cs_r", 9): [f"{RUNS}/doctor_continuations_strong_t9trainer/overall.json"]}          # strong, task 9, doctor at trainer stage
PARAMS = {"cw_r": 7.0, "cs_r": 72.0}
# v1.1 (9 Dec 2026): --handover-b builds the same table from the NEW hand-over runs (upstream result + guideline + answer
# form; held-out 30 run 8 Dec, train+validation 30 run 9 Dec) and writes tier_outcomes_v2_handoverB.json. The clean
# hand-over does not depend on the round at which the doctor steps in, so the doctor round is recorded as None.
HANDOVER_B = "--handover-b" in sys.argv
if HANDOVER_B:
    CONT = {(k, t): [f"{RUNS}/doctor_handover_guideform_{w}_test/overall.json", f"{RUNS}/doctor_handover_guideform_{w}_calibval/overall.json"]
            for k, w in (("cw_r", "weak"), ("cs_r", "strong")) for t in (5, 9)}
OUTFILE = f"{RUNS}/tier_outcomes_v2_handoverB.json" if HANDOVER_B else f"{RUNS}/tier_outcomes_v1.json"

def main():
    utils, refsol = load_refsol()
    data = json.load(open(DATA)); case = {c["id"]: c for c in data}
    own = {k: {r["index"]: r for r in json.load(open(p))["custom"]["raw_results"]} for k, (p, _) in OWN.items()}
    cont = {}
    for (key, task), files in CONT.items():
        for f in files:
            for r in json.load(open(f))["custom"]["raw_results"]:
                if (r["index"] < 240) == (task == 5): cont[(key, r["index"])] = r
    def em_len(rec, task, cid, lv):
        em = rec["status"] == "completedCorrect"; ln = em; ans = rec.get("result")
        if not em and ans is not None and lv is not None and score.lenient(ans, [str(lv)]):
            hist = [Msg(m["role"], m["content"]) for m in rec["history"]]
            ln = refsol.__dict__[f"task{task}"](case[cid], Res(hist, json.dumps([lv])), FHIR) is True
        return int(em), int(ln)
    out = {}
    for i in list(range(120, 150)) + list(range(240, 270)):
        task = 5 if i < 240 else 9; cid = data[i]["id"]
        lv, _, _ = gold(task, case[cid]["eval_MRN"], FHIR)
        row = {"tid": cid, "task": task, "lab_value": lv}
        for k in ("qw", "qs"):
            row[k + "_em"], row[k + "_len"] = em_len(own[k][i], task, cid, lv)
        for k in ("cw_r", "cs_r"):
            rec = cont.get((k, i))
            assert rec is not None, f"missing continuation {k} for {cid}"
            row[k + "_em"], row[k + "_len"] = em_len(rec, task, cid, lv)
            row[k + "_units"] = round(sum(C.units(PARAMS[k], u.get("prompt_tokens", 0), u.get("completion_tokens", 0)) for u in rec["usage"]), 3)
            row[k + "_doctor_round"] = None if HANDOVER_B else rec.get("doctor_round")
        out[i] = row
    assert not (HANDOVER_B and os.path.exists(OUTFILE)), f"{OUTFILE} exists - refusing to overwrite"
    json.dump(out, open(OUTFILE, "w"), indent=1)
    for t in (5, 9):
        rs = [v for v in out.values() if v["task"] == t]
        print(f"task {t} (60 tier, all splits, n={len(rs)}): " + "  ".join(
            f"{k} EM {sum(v[k+'_em'] for v in rs)}/len {sum(v[k+'_len'] for v in rs)}" for k in ("qw", "qs", "cw_r", "cs_r")))
    print(f"wrote {OUTFILE}")

if __name__ == "__main__":
    main()
