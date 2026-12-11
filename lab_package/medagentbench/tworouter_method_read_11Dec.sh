#!/bin/bash
# tworouter_method_read_11Dec.sh (11 Dec 2026) — the ONE held-out read of each corrected-method run (trainer v2.0,
# all AI, seed 17): both routers trained, and decision router only. Read script tworouter_method_test_read_v20_DRAFT.py.
#   bash lab_package/medagentbench/tworouter_method_read_11Dec.sh check   hashes + dry run of both reads (no router loaded, no result)
#   bash lab_package/medagentbench/tworouter_method_read_11Dec.sh read    the two reads (each refuses a second time), then the by-task tables
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; RD=$M/tworouter_method_test_read_v20_DRAFT.py; R=/mnt/hdd/jonathan/runs/mab
echo "$(date +%H:%M) method v2.0 held-out read, $1 | trainer sha $(sha256sum $M/tworouter_method_trainer_v20_DRAFT.py | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12)"
run() {  # name | options
  local N=$1 OPT=$2
  if [ "$MODE" = check ]; then echo "CHECK $N | $OPT | $($PY $RD $OPT --run-dir $R/$N --dry-run 2>&1 | grep -E 'paths over|dry-run\]|REFUS|Error|validation' | cut -c1-260 | tr '\n' ' ')"; return; fi
  $PY $RD $OPT --run-dir $R/$N > $R/${N}_testread.log 2>&1
  echo "$N $(grep -E '^HELD-OUT|REFUSING' $R/${N}_testread.log | cut -c1-700)"
  python3 $M/tworouter_design_by_task.py $R/$N 2>&1 | grep -E "^task" | cut -c1-200
}
MODE=$1; if [ "$MODE" != check ] && [ "$MODE" != read ]; then echo "say check or read"; exit 1; fi
run tworouter_method_nohuman_em_beta0.1_s17 "--no-human --ruler em"
run tworouter_method_nohuman_fixR1_em_beta0.1_s17 "--fix-router1 --no-human --ruler em"
echo "$(date +%H:%M) done"
