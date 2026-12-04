#!/bin/bash
# sweep_reads_04Dec.sh — validation reproduction, then the single held-out read, for the ten routers of the
# failure-cost sweep (registered 4 Dec 2026). Run in tmux.
#   ./sweep_reads_04Dec.sh val    -> validation reproduction for all ten (no held-out access); prints one line each
#   ./sweep_reads_04Dec.sh test   -> for each router: validation reproduction again, and ONLY if it reproduces,
#                                    the one held-out read (test read v1.4 writes its guard file; a second read is refused)
cd /mnt/hdd/jonathan/STAIR
export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
PY=/mnt/hdd/jonathan/slr-env/bin/python; T=lab_package/medagentbench/tworouter_test_read.py; R=/mnt/hdd/jonathan/runs/mab
RUNS="aida_unpriced_s18 aida_unpriced_s19 aida_cf10 aida_cf25 aida_cf50 aida_cf100 aida_cf250 aida_cf500 aida_cf5000 aida_cf15000"
echo "sha $(sha256sum $T | cut -c1-12)"
case "$1" in
 val)
   for N in $RUNS; do echo -n "$N  "; $PY $T --rundir $R/$N --split val 2>&1 | grep VAL_REPRODUCTION || echo "NO REPRODUCTION LINE"; done;;
 test)
   for N in $RUNS; do
     V=$($PY $T --rundir $R/$N --split val 2>&1 | grep VAL_REPRODUCTION)
     if echo "$V" | grep -q '"VAL_REPRODUCTION": true'; then
       $PY $T --rundir $R/$N --split test > $R/${N}_testread.log 2>&1; echo "$N  held-out read exit=$?"
     else echo "$N  SKIPPED - validation did not reproduce: $V"; fi
   done;;
 *) echo "usage: $0 val|test";;
esac
