#!/bin/bash
# sweep_failure_cost_03Dec.sh — AI -> doctor -> AI router, failure-cost sweep (registered 2 Dec 2026). Run in tmux.
#   ./sweep_failure_cost_03Dec.sh stability   -> one short uncapped run at SGD 15,000 (8 epochs)
#   ./sweep_failure_cost_03Dec.sh seeds       -> seeds 18 and 19 of the no-failure-price run
#   ./sweep_failure_cost_03Dec.sh sweep       -> the registered price list, 40 epochs each, uncapped
cd /mnt/hdd/jonathan/STAIR
export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
PY=/mnt/hdd/jonathan/slr-env/bin/python; T=lab_package/medagentbench/tworouter_trainer.py; R=/mnt/hdd/jonathan/runs/mab
COMMON="--router2-only --report-stage --ruler lenient --beta 0.1"
echo "sha $(sha256sum $T | cut -c1-12)"
case "$1" in
 stability)
   $PY $T --price operating --failure-cost 15000 $COMMON --epochs 8 --outdir $R/aida_cf15000_stability > $R/aida_cf15000_stability.log 2>&1; echo "stability exit=$?";;
 seeds)
   for S in 18 19; do
     $PY $T --unpriced $COMMON --seed $S --outdir $R/aida_unpriced_s$S > $R/aida_unpriced_s$S.log 2>&1; echo "unpriced seed $S exit=$?"; done;;
 sweep)
   for CF in $PRICES; do
     $PY $T --price operating --failure-cost $CF --dry-run $COMMON 2>&1 | grep "anchors AI->doctor->AI\] val"
     $PY $T --price operating --failure-cost $CF $COMMON --outdir $R/aida_cf$CF > $R/aida_cf$CF.log 2>&1; echo "failure cost $CF exit=$?"; done;;
 *) echo "usage: $0 stability|seeds|sweep   (sweep reads the price list from \$PRICES)";;
esac
