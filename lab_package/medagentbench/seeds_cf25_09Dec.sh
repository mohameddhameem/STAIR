#!/bin/bash
# seeds_cf25_09Dec.sh (9 Dec 2026) — seeds 18 and 19 at failure cost SGD 25 (just below the switch; seed 17 exists).
# Copy of seeds_priced_08Dec.sh with the price list changed to 25 only. Same settings as the failure-cost sweep (trainer v0.9.5).
#   bash lab_package/medagentbench/seeds_cf25_09Dec.sh train   -> the four trainings, one after the other
#   bash lab_package/medagentbench/seeds_cf25_09Dec.sh read     -> for each finished run whose validation reward
#        meets the bar: validation reproduction, then the single held-out read (never a second read)
# A run whose folder already exists is skipped BEFORE anything is written. Run in tmux.
cd /mnt/hdd/jonathan/STAIR
export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
PY=/mnt/hdd/jonathan/slr-env/bin/python; T=lab_package/medagentbench/tworouter_trainer.py; TR=lab_package/medagentbench/tworouter_test_read.py
R=/mnt/hdd/jonathan/runs/mab; COMMON="--router2-only --report-stage --ruler lenient --beta 0.1"; BAR=0.1007
echo "trainer sha $(sha256sum $T | cut -c1-12) | test read sha $(sha256sum $TR | cut -c1-12)"
case "$1" in
 train)
   for CF in 25; do for S in 18 19; do
     N=aida_cf${CF}_s${S}
     if [ -e $R/$N ]; then echo "$N  SKIPPED - run folder exists"; continue; fi
     $PY $T --price operating --failure-cost $CF $COMMON --seed $S --outdir $R/$N > $R/$N.log 2>&1; echo "$(date +%H:%M) $N exit=$?"
   done; done;;
 read)
   for CF in 25; do for S in 18 19; do
     N=aida_cf${CF}_s${S}
     if [ ! -f $R/$N/manifest.json ]; then echo "$N  no finished training"; continue; fi
     if [ -f $R/$N/test_read_manifest.json ]; then echo "$N  already read"; continue; fi
     OK=$(python3 -c "import json,sys; print(int(json.load(open(sys.argv[1]))['final_fullval']['val_meanR_delivered'] >= float(sys.argv[2])))" $R/$N/manifest.json $BAR)
     if [ "$OK" != "1" ]; then echo "$N  validation bar not met - no held-out read"; continue; fi
     V=$($PY $TR --rundir $R/$N --split val 2>&1 | grep VAL_REPRODUCTION)
     if echo "$V" | grep -q '"VAL_REPRODUCTION": true'; then
       $PY $TR --rundir $R/$N --split test > $R/${N}_testread.log 2>&1; echo "$(date +%H:%M) $N  held-out read exit=$?"
     else echo "$N  not read - validation check gave: ${V:-no result}"; fi
   done; done;;
 *) echo "usage: $0 train|read";;
esac
