#!/usr/bin/env python3
# sweep_test_summary.py v1.0 (4 Dec 2026) - READ-ONLY. One line per router from the test_read_manifest.json that the
# single held-out read wrote. Does not read the test set. USAGE: python3 lab_package/medagentbench/sweep_test_summary.py
import json, os
R = "/mnt/hdd/jonathan/runs/mab"
RUNS = ["aida_unpriced_s18", "aida_unpriced_s19"] + ["aida_cf%s" % p for p in (10, 25, 50, 100, 250, 500, 5000, 15000)]
RUNS += ["aida_cf50_s18", "aida_cf50_s19", "aida_cf500_s18", "aida_cf500_s19"]   # 8 Dec: more seeds of the priced router
RUNS += ["aida_cf25_s18", "aida_cf25_s19"]   # 9 Dec: seeds just below the switch
RUNS += ["aida_hoB_cf50_s17", "aida_hoB_cf50_s18", "aida_hoB_cf50_s19"]   # 9 Dec: new hand-over for the report after the doctor
RUNS += ["aida_hoB_cf%s_s17" % p for p in (10, 25, 100, 500)]   # 9 Dec: failure costs rerun with the upstream result passed on
for n in RUNS:
    p = os.path.join(R, n, "test_read_manifest.json")
    if not os.path.exists(p):
        print(n, "| no held-out read yet"); continue
    r = json.load(open(p))["result"]; h = r["high_tier"]
    print(n, "| n", r["n"], "| EM", r["acc_pct_em"], "| lenient", r["acc_pct_lenient"], "| AI cost %", r["cost_pct_always_escalate"],
          "| R", r["mean_Rprime"], "| doctor", h["to_doctor"], "of", h["n"], "| AI failed", h["model_failed"],
          "| doctor SGD", h["human_cost_sgd"], "| failure SGD", h["failure_cost_sgd"],
          "| tier EM", h["acc_em"], "| tier lenient", h["acc_lenient"],
          "| reports weak", h["report_by_weak"], "strong", h["report_by_strong"],
          "| terminals", r["terminal"], "| by task", {k: v for k, v in r["by_type"].items() if k in ("task5", "task9")})
