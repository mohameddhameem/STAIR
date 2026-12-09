#!/usr/bin/env python3
# sweep_summary.py v1.0 (4 Dec 2026) - READ-ONLY. One validation summary line per run of the failure-cost sweep and
# the two extra seeds, taken from the result files inside each run folder (not from the .log files). No model calls,
# no held-out test access. USAGE: python3 lab_package/medagentbench/sweep_summary.py
import json, glob, os
R = "/mnt/hdd/jonathan/runs/mab"
RUNS = ["aida_unpriced_s18", "aida_unpriced_s19"] + ["aida_cf%s" % p for p in (10, 25, 50, 100, 250, 500, 5000, 15000)]
RUNS += ["aida_cf50_s18", "aida_cf50_s19", "aida_cf500_s18", "aida_cf500_s19"]   # 8 Dec: more seeds of the priced router
RUNS += ["aida_cf25_s18", "aida_cf25_s19"]   # 9 Dec: seeds just below the switch
RUNS += ["aida_hoB_cf50_s17", "aida_hoB_cf50_s18", "aida_hoB_cf50_s19"]   # 9 Dec: new hand-over for the report after the doctor
RUNS += ["aida_hoB_cf%s_s17" % p for p in (10, 25, 100, 500)]   # 9 Dec: failure costs rerun with the upstream result passed on
for n in RUNS:
    d = os.path.join(R, n)
    if not os.path.isdir(d):
        print(n, "| folder missing"); continue
    f = src = None
    for p in sorted(glob.glob(d + "/*.json")):
        try:
            j = json.load(open(p))
        except Exception:
            continue
        if isinstance(j, dict) and "final_fullval" in j:
            f, src = j["final_fullval"], os.path.basename(p)
    if f is None:
        print(n, "| no result file with final_fullval; folder holds:", sorted(os.listdir(d))); continue
    h = f["high_tier"]
    print(n, "| file", src, "| R", f["val_meanR_delivered"], "| EM", round(100 * f["val_acc_em"], 2),
          "| lenient", round(100 * f["val_acc_lenient"], 2), "| AI cost %", f["val_cost_pct_always_escalate"],
          "| doctor", h["to_doctor"], "of", h["n"], "| AI failed", h["fail_with_no_human"],
          "| doctor SGD", h["human_cost_sgd"], "| failure SGD", h["failure_cost_sgd"],
          "| terminals", f["terminal"], "| reports", f["reports_after_doctor"])
