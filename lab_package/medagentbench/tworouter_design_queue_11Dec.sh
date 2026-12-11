#!/bin/bash
# tworouter_design_queue_11Dec.sh (11 Dec 2026) — ONE waiting list for the remaining two-router experiments.
# Baseline (Jonathan, 11 Dec 08:16): our routing method is kept in every run; only the router training changes.
# Three lanes run side by side (each training uses about 7 GB of GPU memory); inside a lane the runs are sequential.
#   Lane A  Router 1's choice removed (weak model does every lookup and report), doctor, original price: seeds 17, 18, 19
#   Lane B  Router 1's choice removed, no doctor (seed 17); Router 2's choice removed, doctor (seed 17);
#           full method (both routers trained), doctor, seeds 18 and 19
#   Lane C  full method retrained, seed 17, VALIDATION ONLY: penalty cap 15; 120 epochs; both
# Every run: bar = best fixed policy on validation, read from that configuration's own dry run (rule declared in the
# registration); training; then the ONE held-out read only if validation beats the bar (the read script refuses
# otherwise). Lane C never reads held-out. A run whose folder exists is skipped. New trainer options are smoke-tested
# first; if a smoke fails, the runs that need that option are skipped.
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
T=lab_package/medagentbench/tworouter_design_trainer_DRAFT.py; RD=lab_package/medagentbench/tworouter_design_test_read_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1
echo "$(date +%H:%M) queue started | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

bar() { $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | read or valonly | amount subtracted from the bar | options shared by trainer and read | trainer-only options
  local N=$1 MODE=$2 OFF=$3 SHARED=$4 EXTRA=$5 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  BAR=$(python3 -c "print(round($BAR - $OFF, 4))")
  echo "$(date +%H:%M) $N start | bar $BAR | $MODE | $SHARED $EXTRA"
  $PY $T $SHARED $EXTRA --beta $B --baseline $BAR --outdir $R/$N > $R/$N.log 2>&1
  echo "$(date +%H:%M) $N training exit=$?"
  if [ ! -f $R/$N/manifest.json ]; then echo "$N no finished training:"; tail -3 $R/$N.log | cut -c1-300; return; fi
  python3 - $R/$N/manifest.json $BAR $N <<'PYEOF'
import json, sys
f = json.load(open(sys.argv[1]))["final_fullval"]; bar = float(sys.argv[2])
print(sys.argv[3], "validation: reward", f["val_meanR_delivered"], "(bar", bar, ")", "BAR_MET" if f["val_meanR_delivered"] > bar else "BAR_NOT_MET",
      "| exact", f["val_acc_em"], "lenient", f["val_acc_lenient"], "| AI cost %", f["val_cost_pct_always_escalate"],
      "| first lookup", f["first_lookup"], "| low", f["decision_low"], "| high", f["decision_high"], "| failed AI", f["high_tier"]["failed_ai_decisions"])
PYEOF
  if [ $MODE = read ]; then
    $PY $RD $SHARED --run-dir $R/$N > $R/${N}_testread.log 2>&1
    echo "$N $(grep -E '^HELD-OUT|REFUSING' $R/${N}_testread.log | cut -c1-700)"
  else echo "$N validation only - held-out NOT read"; fi
}

smoke() { if $PY $T "$@" --beta $B --baseline 0 --smoke 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK: $*"; return 0; else echo "$(date +%H:%M) SMOKE FAILED: $*"; return 1; fi; }
smoke --fix-router1; S1=$?
smoke --fix-router2; S2=$?

( [ $S1 = 0 ] && for S in 17 18 19; do job tworouter_design_operating_fixR1_lenient_beta${B}_s$S read 0 "--fix-router1" "--seed $S"; done ) &
( [ $S1 = 0 ] && job tworouter_design_nohuman_fixR1_em_beta${B}_s17 read 0 "--fix-router1 --no-human --ruler em" "--seed 17"
  [ $S2 = 0 ] && job tworouter_design_operating_fixR2_lenient_beta${B}_s17 read 0.01 "--fix-router2" "--seed 17"
  for S in 18 19; do job tworouter_design_operating_lenient_beta${B}_s$S read 0 "" "--seed $S"; done ) &
( job tworouter_design_operating_lenient_beta${B}_cap15_s17 valonly 0 "" "--seed 17 --rho-cap 15"
  job tworouter_design_operating_lenient_beta${B}_ep120_s17 valonly 0 "" "--seed 17 --epochs 120"
  job tworouter_design_operating_lenient_beta${B}_cap15_ep120_s17 valonly 0 "" "--seed 17 --rho-cap 15 --epochs 120" ) &
wait
echo "$(date +%H:%M) queue finished"
