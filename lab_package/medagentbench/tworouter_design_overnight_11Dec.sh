#!/bin/bash
# tworouter_design_overnight_11Dec.sh (11 Dec 2026) — experiment 3, overnight VALIDATION-ONLY variants.
# Waits for the beta 0.1 rerun (tmux exp3b). If that rerun beat the bar and took its held-out read, nothing more is run.
# Otherwise trains three variants, one after another, each in its own folder, and NEVER reads held-out
# (the read script is not called here). The variant to read is chosen on validation afterwards and declared first.
#   V1: --beta 0.1 --rho-cap 15            (penalty capped inside training only; reported at the full price)
#   V2: --beta 0.1 --epochs 120
#   V3: --beta 0.1 --rho-cap 15 --epochs 120
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
T=lab_package/medagentbench/tworouter_design_trainer_DRAFT.py; R=/mnt/hdd/jonathan/runs/mab; BAR=0.2492
echo "$(date +%H:%M) overnight queue started | trainer sha $(sha256sum $T | cut -c1-12) | bar $BAR | validation only"
while tmux has-session -t exp3b 2>/dev/null; do sleep 30; done
echo "$(date +%H:%M) rerun finished:"; tail -4 $R/tworouter_design_run_11Dec.log | cut -c1-300
if grep -q "^HELD-OUT" $R/tworouter_design_run_11Dec.log; then echo "the rerun beat the bar and was read - no variants run"; exit 0; fi
run() { N=$1; shift
  if [ -e $R/$N ]; then echo "$R/$N exists - skipped"; return; fi
  $PY $T --baseline $BAR --seed 17 --outdir $R/$N "$@" > $R/$N.log 2>&1; echo "$(date +%H:%M) $N training exit=$?"
  python3 - $R/$N/manifest.json $BAR <<'PYEOF'
import json, sys, os
if not os.path.exists(sys.argv[1]): print("  no manifest - see the run's log"); sys.exit(0)
f = json.load(open(sys.argv[1]))["final_fullval"]; bar = float(sys.argv[2])
print("  validation reward", f["val_meanR_delivered"], "(bar", bar, ")", "BAR_MET" if f["val_meanR_delivered"] > bar else "bar not met",
      "| exact", f["val_acc_em"], "lenient", f["val_acc_lenient"], "| AI cost %", f["val_cost_pct_always_escalate"])
print("  first lookup", f["first_lookup"], "| low", f["decision_low"], "| high", f["decision_high"], "| failed AI", f["high_tier"]["failed_ai_decisions"])
PYEOF
}
run tworouter_design_operating_lenient_beta0.1_cap15_s17 --beta 0.1 --rho-cap 15
run tworouter_design_operating_lenient_beta0.1_ep120_s17 --beta 0.1 --epochs 120
run tworouter_design_operating_lenient_beta0.1_cap15_ep120_s17 --beta 0.1 --rho-cap 15 --epochs 120
echo "$(date +%H:%M) overnight queue finished - held-out NOT read for any variant"
