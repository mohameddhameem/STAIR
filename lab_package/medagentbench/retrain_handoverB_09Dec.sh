#!/bin/bash
# retrain_handoverB_09Dec.sh (9 Dec 2026) — follow-up 2: the decision-stage router retrained with the NEW hand-over for
# the report after the doctor (trainer v0.9.7 DRAFT --handover-b; test read v1.6 DRAFT). Failure cost SGD 50.
#   bash lab_package/medagentbench/retrain_handoverB_09Dec.sh "17"        -> seed 17: train, then (bar met + validation
#        reproduced) the single held-out read.   "18 19" for the further seeds.
# A run whose folder already exists is skipped BEFORE anything is written. Run in tmux.
cd /mnt/hdd/jonathan/STAIR
export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
PY=/mnt/hdd/jonathan/slr-env/bin/python; T=lab_package/medagentbench/tworouter_trainer_v097_DRAFT.py; TR=lab_package/medagentbench/tworouter_test_read_v16_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; COMMON="--price operating --failure-cost 50 --router2-only --report-stage --ruler lenient --beta 0.1 --handover-b"; BAR=0.2063
echo "trainer sha $(sha256sum $T | cut -c1-12) | test read sha $(sha256sum $TR | cut -c1-12) | bar $BAR"
for S in ${1:-17}; do
  N=aida_hoB_cf50_s${S}
  if [ -e $R/$N ]; then echo "$N  SKIPPED - run folder exists"; continue; fi
  $PY $T $COMMON --seed $S --outdir $R/$N > $R/$N.log 2>&1; echo "$(date +%H:%M) $N training exit=$?"
  if [ ! -f $R/$N/manifest.json ]; then echo "$N  no finished training - see $R/$N.log"; tail -3 $R/$N.log; continue; fi
  python3 -c "import json,sys; m=json.load(open(sys.argv[1]))['final_fullval']; print('validation:', {k: m[k] for k in m if 'mean' in k or 'acc' in k or 'cost' in k})" $R/$N/manifest.json
  OK=$(python3 -c "import json,sys; print(int(json.load(open(sys.argv[1]))['final_fullval']['val_meanR_delivered'] >= float(sys.argv[2])))" $R/$N/manifest.json $BAR)
  if [ "$OK" != "1" ]; then echo "$N  validation bar $BAR not met - no held-out read"; continue; fi
  V=$($PY $TR --rundir $R/$N --split val 2>&1 | grep VAL_REPRODUCTION)
  if echo "$V" | grep -q '"VAL_REPRODUCTION": true'; then
    $PY $TR --rundir $R/$N --split test > $R/${N}_testread.log 2>&1; echo "$(date +%H:%M) $N  held-out read exit=$?"
  else echo "$N  not read - validation check gave: ${V:-no result}"; fi
done
python3 lab_package/medagentbench/sweep_test_summary.py | grep "hoB"
