#!/bin/bash
# tworouter_design_run_nohuman_11Dec.sh (11 Dec 2026) — experiment 3b, ALL-AI VERSION OF THE DESIGN (--no-human --ruler em: no doctor option, no failure price; --beta third argument): two routers under the design (Router 1 lookups + report,
# Router 2 decision), human escalation, original (operating) price. Trains one seed, then the ONE held-out read if and
# only if validation beats the declared bar. Trainer and read refuse to re-enter a run folder / to read twice.
#   bash lab_package/medagentbench/tworouter_design_run_nohuman_11Dec.sh <seed> <bar> <beta>   (run inside tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
T=lab_package/medagentbench/tworouter_design_trainer_DRAFT.py; RD=lab_package/medagentbench/tworouter_design_test_read_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; S=${1:?seed}; BAR=${2:?bar from the dry run}; B=${3:?beta}; N=tworouter_design_nohuman_em_beta${B}_s$S
echo "trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | bar $BAR | beta $B | run $N"
if [ -e $R/$N ]; then echo "$R/$N exists - nothing run"; exit 1; fi
if pgrep -u $USER -f "[v]llm serve|[t]raining6_|[t]worouter_trainer" > /dev/null; then echo "one of our runs or model servers is still going - stop"; exit 1; fi
$PY $T --no-human --ruler em --baseline $BAR --beta $B --seed $S --outdir $R/$N > $R/$N.log 2>&1
echo "$(date +%H:%M) $N training exit=$?"
if [ ! -f $R/$N/manifest.json ]; then echo "no finished training - last lines of the trainer log:"; tail -5 $R/$N.log | cut -c1-400; exit 1; fi
python3 - $R/$N/manifest.json $BAR <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1])); f = m["final_fullval"]; bar = float(sys.argv[2])
print("validation:", {k: f[k] for k in ("val_meanR_delivered", "val_acc_em", "val_acc_lenient", "val_cost_pct_always_escalate")})
print("  first lookup", f["first_lookup"], "| low-risk decisions", f["decision_low"], "| high-risk decisions", f["decision_high"])
print("  reports after the doctor", f["report_after_doctor"], "| after an order", f["report_after_order"], "| high tier", f["high_tier"])
print("BAR_MET" if f["val_meanR_delivered"] > bar else "BAR_NOT_MET - no held-out read")
PYEOF
$PY $RD --no-human --ruler em --run-dir $R/$N > $R/${N}_testread.log 2>&1
echo "$(date +%H:%M) $N held-out read exit=$?"
grep -E "^HELD-OUT|REFUSING" $R/${N}_testread.log | cut -c1-900
