#!/bin/bash
# sweep_reads_wait.sh (4 Dec 2026) — waits for GPU memory, then takes the single held-out read for each of the ten
# sweep routers. Checks every 5 minutes. For each router that has no held-out read yet: if at least NEED MiB of GPU
# memory is free, repeat the validation check and, ONLY if it reproduces, take the one held-out read.
# A router that already has test_read_manifest.json is never touched again. Stops when all ten are read.
# Run in tmux:  bash lab_package/medagentbench/sweep_reads_wait.sh
cd /mnt/hdd/jonathan/STAIR
export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
PY=/mnt/hdd/jonathan/slr-env/bin/python; T=lab_package/medagentbench/tworouter_test_read.py; R=/mnt/hdd/jonathan/runs/mab
RUNS="aida_unpriced_s18 aida_unpriced_s19 aida_cf10 aida_cf25 aida_cf50 aida_cf100 aida_cf250 aida_cf500 aida_cf5000 aida_cf15000"
NEED=6000
echo "sha $(sha256sum $T | cut -c1-12)"
while true; do
  LEFT=0
  for N in $RUNS; do
    [ -f $R/$N/test_read_manifest.json ] && continue
    LEFT=$((LEFT+1))
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "$FREE" -lt "$NEED" ]; then continue; fi
    V=$($PY $T --rundir $R/$N --split val 2>&1 | grep VAL_REPRODUCTION)
    if echo "$V" | grep -q '"VAL_REPRODUCTION": true'; then
      $PY $T --rundir $R/$N --split test > $R/${N}_testread.log 2>&1; echo "$(date +%H:%M) $N  held-out read exit=$?"
    else echo "$(date +%H:%M) $N  not read - validation check gave: ${V:-no result (see GPU memory)}"; fi
  done
  [ "$LEFT" -eq 0 ] && { echo "$(date +%H:%M) all ten routers have their held-out read"; break; }
  echo "$(date +%H:%M) waiting - $LEFT router(s) left, GPU free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB (need $NEED)"
  sleep 300
done
