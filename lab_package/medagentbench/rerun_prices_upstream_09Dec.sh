#!/bin/bash
# rerun_prices_upstream_09Dec.sh (9 Dec 2026) — follow-up 3 rerun: the failure-cost sweep with the UPSTREAM RESULT passed
# to the report stage (trainer v0.9.7 DRAFT --handover-b; test read v1.6 DRAFT; both through the three checks 9 Dec).
#   bash lab_package/medagentbench/rerun_prices_upstream_09Dec.sh "10 500"     -> failure costs SGD 10 then 500, seed 17
# Per price: (1) dry run -> the fair bar for THAT price (best fixed AI -> doctor -> AI policy on validation), printed;
# (2) training; (3) if the bar is met and validation reproduces: the single held-out read.
# A run whose folder already exists is skipped BEFORE anything is written. Run in tmux.
cd /mnt/hdd/jonathan/STAIR
export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
PY=/mnt/hdd/jonathan/slr-env/bin/python; T=lab_package/medagentbench/tworouter_trainer_v097_DRAFT.py; TR=lab_package/medagentbench/tworouter_test_read_v16_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab
echo "trainer sha $(sha256sum $T | cut -c1-12) | test read sha $(sha256sum $TR | cut -c1-12)"
for CF in $1; do
  N=aida_hoB_cf${CF}_s17
  if [ -e $R/$N ]; then echo "$N  SKIPPED - run folder exists"; continue; fi
  COMMON="--price operating --failure-cost $CF --router2-only --report-stage --ruler lenient --beta 0.1 --handover-b"
  BAR=$($PY $T $COMMON --dry-run 2>&1 | grep "anchors AI->doctor->AI\] val" | sed -n 's/.*best fixed policy = \([+-][0-9.]*\).*/\1/p')
  if [ -z "$BAR" ]; then echo "$N  no bar from the dry run - not trained"; continue; fi
  echo "$(date +%H:%M) $N  fair bar (validation) = $BAR"
  $PY $T $COMMON --seed 17 --outdir $R/$N > $R/$N.log 2>&1; echo "$(date +%H:%M) $N training exit=$?"
  if [ ! -f $R/$N/manifest.json ]; then echo "$N  no finished training - see $R/$N.log"; tail -3 $R/$N.log; continue; fi
  python3 -c "import json,sys; m=json.load(open(sys.argv[1]))['final_fullval']; print('validation:', {k: m[k] for k in ('val_meanR_delivered','val_acc_em','val_cost_pct_always_escalate')})" $R/$N/manifest.json
  OK=$(python3 -c "import json,sys; print(int(json.load(open(sys.argv[1]))['final_fullval']['val_meanR_delivered'] >= float(sys.argv[2])))" $R/$N/manifest.json $BAR)
  if [ "$OK" != "1" ]; then echo "$N  validation bar $BAR not met - no held-out read"; continue; fi
  V=$($PY $TR --rundir $R/$N --split val 2>&1 | grep VAL_REPRODUCTION)
  if echo "$V" | grep -q '"VAL_REPRODUCTION": true'; then
    $PY $TR --rundir $R/$N --split test > $R/${N}_testread.log 2>&1; echo "$(date +%H:%M) $N  held-out read exit=$?"
  else echo "$N  not read - validation check gave: ${V:-no result}"; fi
done
python3 lab_package/medagentbench/sweep_test_summary.py | grep "hoB"
