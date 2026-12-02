#!/usr/bin/env python3
# tworouter_lenient_rescore.py v1.0 (2 Dec 2026) — READ-ONLY, no model calls. Strict vs lenient accuracy on the 30
# high-risk TEST instances (tasks 5 and 9). DESCRIPTIVE, declared after the answers were seen (2 Dec 13:2x).
#   strict  = the stored refsol status (exact: FINISH([value]) or FINISH([])).
#   lenient = the HotpotQA standard ruler, unchanged (stair_common.score.lenient = lenient_match_agenttts.LEN,
#             certified 13 Oct): if the final answer matches the ground-truth value under that ruler, the episode is
#             re-scored by the authors' refsol with the answer replaced by the clean "[value]" — so the ORDER part is
#             still checked by refsol exactly as before; only the wording of the final answer is forgiven.
#             Ground truth value = refsol's reference (the latest lab value; none -> -1, where refsol already accepts []).
# Records scored: AI -> doctor -> AI (strong after; weak after) and the models' own episodes with no doctor
# (always-weak, always-strong on the same 30), so every row gets the same leniency. Needs the FHIR server (refsol
# re-reads the lab value). Writes runs/mab/tworouter_lenient_rescore_02Dec2026.json.
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tworouter_doctor_continuations import load_refsol, Msg, Res, FHIR, DATA
from tworouter_doctor_stage import gold
from stair_common import score

MAB = "/mnt/hdd/jonathan/medagentbench"
TABLE = "/mnt/hdd/jonathan/runs/mab/training1_table.json"
SOURCES = {
    "AI -> doctor -> AI (strong after)": "/mnt/hdd/jonathan/runs/mab/doctor_continuations_strong_test/overall.json",
    "AI -> doctor -> AI (weak after)":   "/mnt/hdd/jonathan/runs/mab/doctor_continuations_v01/overall.json",
    "always-strong (no doctor)":         f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json",
    "always-weak (no doctor)":           f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json",
}

def main():
    utils, refsol = load_refsol()
    data = json.load(open(DATA)); case = {c["id"]: c for c in data}
    split = {t["idx"]: t["split"] for t in json.load(open(TABLE))}
    idxs = [i for i in list(range(120, 150)) + list(range(240, 270)) if split[i] == "test"]
    assert len(idxs) == 30
    out, per = {}, []
    for name, path in SOURCES.items():
        R = {r["index"]: r for r in json.load(open(path))["custom"]["raw_results"]}
        c = collections.Counter()
        for i in idxs:
            r = R[i]; cid = data[i]["id"]; task = 5 if i < 240 else 9
            strict = r["status"] == "completedCorrect"
            lv, _, _ = gold(task, case[cid]["eval_MRN"], FHIR)
            ans = r.get("result")
            clean = None
            if ans is not None and lv is not None and score.lenient(ans, [str(lv)]):
                clean = json.dumps([lv])   # no value (lv None): refsol already accepts any answer without a POST — nothing to forgive
            lenient = strict
            if not strict and clean is not None:
                hist = [Msg(m["role"], m["content"]) for m in r["history"]]
                try: lenient = refsol.__dict__[f"task{task}"](case[cid], Res(hist, clean), FHIR) is True
                except Exception as e: print(f"refsol error {name} {cid}: {e}")
            c[f"task{task}_strict"] += strict; c[f"task{task}_lenient"] += lenient
            per.append({"source": name, "id": cid, "lab_value": lv, "strict": strict, "lenient": lenient, "answer": ans})
        out[name] = dict(c)
    print("source | task 5 strict / lenient (of 15) | task 9 strict / lenient (of 15) | all strict / lenient (of 30)")
    for name, c in out.items():
        s5, l5, s9, l9 = c["task5_strict"], c["task5_lenient"], c["task9_strict"], c["task9_lenient"]
        print(f"  {name} | {s5} / {l5} | {s9} / {l9} | {s5+s9} ({100*(s5+s9)/30:.1f} %) / {l5+l9} ({100*(l5+l9)/30:.1f} %)")
    print("\nchanged by lenient (strict wrong -> lenient right):")
    for p in per:
        if p["lenient"] and not p["strict"]: print(f"  {p['source']} | {p['id']} | {p['lab_value']} | {repr(p['answer'])[:110]}")
    json.dump({"summary": out, "per_instance": per}, open("/mnt/hdd/jonathan/runs/mab/tworouter_lenient_rescore_02Dec2026.json", "w"), indent=1)

if __name__ == "__main__":
    main()
