#!/bin/bash
# tworouter_method_queue2_11Dec.sh (11 Dec 2026, 21:57) = tworouter_method_queue_11Dec.sh (44e731055da4, never launched) with
#   trainer v2.1 / read v2.1 (v2.0 + --one-router; without the option the behaviour is v2.0's) and Lane D added:
#   Lane D  ONE router under the routing method (one adapter answers every stage): all AI; AI -> Human -> AI with costs;
#           AI -> Human -> Human with costs; AI -> Human -> AI without costs; AI -> Human -> Human without costs (seed 17)
# (original header) waiting list for the remaining rows of the summary table under the
# routing method (trainer v2.0: weak model first, at most two executions per stage, no task restart). Entropy 0.1,
# 40 epochs, registered reward; lenient ruler on the high-risk tier in training, exact reported (all-AI rows: exact).
#   Lane A  both routers trained: AI -> Human -> AI with costs, seeds 17, 18, 19
#   Lane B  both routers trained: AI -> Human -> Human with costs; AI -> Human -> AI without costs; AI -> Human -> Human without costs (seed 17)
#   Lane C  decision router only (ablation): AI -> Human -> AI with costs (seed 17); then both routers trained, all AI, seeds 18 and 19
# Each run: wait for 9 GB of free GPU memory; smoke; bar = best fixed policy on validation from its own dry run; training;
# the ONE held-out read only if validation beats the bar; then the by-task table. A run whose folder exists is skipped.
#   bash lab_package/medagentbench/tworouter_method_queue2_11Dec.sh check  bars + read dry runs of every configuration (no GPU)
#   bash lab_package/medagentbench/tworouter_method_queue2_11Dec.sh run    the three lanes (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v21_DRAFT.py; RD=$M/tworouter_method_test_read_v21_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) method queue $MODE | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

wait_gpu() { for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
bar() { $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | seed | options shared by trainer and read
  local N=$1 SEED=$2 SHARED=$3 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if [ "$MODE" = check ]; then
    echo "CHECK $N | bar $BAR | seed $SEED | ${SHARED:-(no option: AI -> Human -> AI with costs)} | read dry run: $($PY $RD $SHARED --dry-run 2>&1 | grep -E 'paths over|REFUS|Error' | cut -c1-120)"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 12 hours"; return; fi
  rm -rf $R/${N}_smoke
  if $PY $T $SHARED --beta $B --baseline 0 --seed $SEED --smoke --outdir $R/$N 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK: $SHARED"; else echo "$(date +%H:%M) $N SKIPPED - SMOKE FAILED: $SHARED"; return; fi
  echo "$(date +%H:%M) $N start | bar $BAR | $SHARED --seed $SEED"
  $PY $T $SHARED --seed $SEED --beta $B --baseline $BAR --outdir $R/$N > $R/$N.log 2>&1
  echo "$(date +%H:%M) $N training exit=$?"
  if [ ! -f $R/$N/manifest.json ]; then echo "$N no finished training:"; tail -3 $R/$N.log | cut -c1-300; return; fi
  python3 - $R/$N/manifest.json $BAR $N <<'PYEOF'
import json, sys
f = json.load(open(sys.argv[1]))["final_fullval"]; bar = float(sys.argv[2])
print(sys.argv[3], "validation: reward", f["val_meanR_delivered"], "(bar", bar, ")", "BAR_MET" if f["val_meanR_delivered"] > bar else "BAR_NOT_MET",
      "| exact", f["val_acc_em"], "lenient", f["val_acc_lenient"], "| AI cost %", f["val_cost_pct_always_escalate"],
      "| first lookup", f["first_lookup"], "| low", f["decision_low"], "| high", f["decision_high"], "| failed AI", f["high_tier"]["failed_ai_decisions"])
PYEOF
  $PY $RD $SHARED --run-dir $R/$N > $R/${N}_testread.log 2>&1
  echo "$N $(grep -E '^HELD-OUT|REFUSING' $R/${N}_testread.log | cut -c1-700)"
  python3 $M/tworouter_design_by_task.py $R/$N 2>&1 | grep -E "^task" | cut -c1-200 | sed "s/^/   [$N] /"
}

P=tworouter_method
laneA() { job ${P}_operating_lenient_beta${B}_s17 17 ""; job ${P}_operating_lenient_beta${B}_s18 18 ""; job ${P}_operating_lenient_beta${B}_s19 19 ""; }
laneB() { job ${P}_operating_doctorcompletes_lenient_beta${B}_s17 17 "--doctor-completes"; job ${P}_unpriced_lenient_beta${B}_s17 17 "--unpriced"; job ${P}_unpriced_doctorcompletes_lenient_beta${B}_s17 17 "--doctor-completes --unpriced"; }
laneC() { job ${P}_operating_fixR1_lenient_beta${B}_s17 17 "--fix-router1"; job ${P}_nohuman_em_beta${B}_s18 18 "--no-human --ruler em"; job ${P}_nohuman_em_beta${B}_s19 19 "--no-human --ruler em"; }
O=onerouter_method
laneD() { job ${O}_nohuman_em_beta${B}_s17 17 "--one-router --no-human --ruler em"; job ${O}_operating_lenient_beta${B}_s17 17 "--one-router"; job ${O}_operating_doctorcompletes_lenient_beta${B}_s17 17 "--one-router --doctor-completes"; job ${O}_unpriced_lenient_beta${B}_s17 17 "--one-router --unpriced"; job ${O}_unpriced_doctorcompletes_lenient_beta${B}_s17 17 "--one-router --doctor-completes --unpriced"; }
if [ "$MODE" = check ]; then laneD; laneA; laneB; laneC; echo "$(date +%H:%M) method queue check done"; exit 0; fi
laneD & sleep 420; laneA & sleep 420; laneB & sleep 420; laneC & wait
echo "$(date +%H:%M) method queue finished"
