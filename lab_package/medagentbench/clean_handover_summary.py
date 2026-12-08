#!/usr/bin/env python3
# clean_handover_summary.py v1.0 (8 Dec 2026) - READ-ONLY. Counts for the clean hand-over runs (doctor decided, a model
# finishes the task from a short hand-over). Exact = the benchmark's checker (stored status). No model calls, no FHIR.
# USAGE: python3 lab_package/medagentbench/clean_handover_summary.py
import json, os, collections
R = "/mnt/hdd/jonathan/runs/mab"
RUNS = (("weak model, guideline only", "doctor_handover_guide_weak_test"), ("weak model, guideline + answer form", "doctor_handover_guideform_weak_test"),
        ("strong model, guideline only", "doctor_handover_guide_strong_test"), ("strong model, guideline + answer form", "doctor_handover_guideform_strong_test"))
for name, d in RUNS:
    p = f"{R}/{d}/overall.json"
    if not os.path.exists(p): print(f"== {name}: not run yet ({d})"); continue
    J = json.load(open(p)); rs = J["custom"]["raw_results"]; m = J.get("manifest", {})
    print(f"\n== {name}: n={len(rs)} | script sha {m.get('sha')} | handover {m.get('handover')} | answer form stated: {bool(m.get('handover_form'))} | model {m.get('model')}")
    for task, lo in ((5, "magnesium"), (9, "potassium")):
        t = [r for r in rs if (r["index"] < 240) == (task == 5)]
        st = collections.Counter(r["status"] for r in t)
        ok = sum(r["status"] == "completedCorrect" for r in t)
        rounds = [r.get("continuation_rounds", 0) for r in t]
        print(f"   task {task} ({lo}): exact correct {ok} of {len(t)} | statuses {dict(st)} | rounds after the doctor: mean {sum(rounds)/max(1,len(rounds)):.1f}, max {max(rounds) if rounds else 0}")
        for r in t:
            if r["status"] != "completedCorrect": print(f"      wrong: {r['id']} value {r.get('lab_value')} decision {r.get('doctor_decision')} | {r['status']} | answer {str(r.get('result'))[:90]!r}")
