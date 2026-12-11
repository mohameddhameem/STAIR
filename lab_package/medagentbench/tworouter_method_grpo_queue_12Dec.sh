#!/bin/bash
# tworouter_method_grpo_queue_12Dec.sh (12 Dec 2026) — GRPO (Reward) under the routing method, for one router and for
# two routers (Jonathan, 04:28: "can we do GRPO for both one router and two routers?").
# ROUTING LEVEL: stage-level in every run (trainer v2.2 = the path tree of v2.0/v2.1; weak model first at every stage,
# at most two executions per stage). Only the training objective differs from the All-Paths runs of 11-12 Dec:
# G = 8 sampled routes per instance, advantage = reward - group mean (Amendment A1), entropy 0.1, 40 epochs, seed 17.
# Settings confirmed by Jonathan 12 Dec 04:31: as the All-Paths runs, plus on the TWO rows with failure and human costs the
# failure penalty is capped at 15 in the gradient (--rho-cap 15, trainer only; as in the earlier GRPO runs with prices).
# The cap does not change the reward used for the bar, the validation result or the held-out read.
#   Lane 1  ONE router, GRPO: all AI; AI -> Human -> AI with costs; AI -> Human -> Human with costs; AI -> Human -> AI without costs; AI -> Human -> Human without costs
#   Lane 2  TWO routers, GRPO: the same five rows
# Each run: wait for 9 GB of free GPU memory; smoke; bar = best fixed policy on validation from its own dry run; training;
# the ONE held-out read only if validation beats the bar; then the by-task table. A run whose folder exists is skipped.
#   bash lab_package/medagentbench/tworouter_method_grpo_queue_12Dec.sh check   bars + read dry runs (no GPU)
#   bash lab_package/medagentbench/tworouter_method_grpo_queue_12Dec.sh run     the two lanes (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v22_DRAFT.py; RD=$M/tworouter_method_test_read_v22_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) GRPO method queue $MODE | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

wait_gpu() { for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
bar() { $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | seed | options shared by trainer and read | options of the trainer only
  local N=$1 SEED=$2 SHARED=$3 EXTRA=$4 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if [ "$MODE" = check ]; then
    echo "CHECK $N | bar $BAR | seed $SEED | ${SHARED:-(no option: AI -> Human -> AI with costs)} | trainer only: ${EXTRA:-none} | read dry run: $($PY $RD $SHARED --dry-run 2>&1 | grep -E 'paths over|REFUS|Error' | cut -c1-120)"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 12 hours"; return; fi
  rm -rf $R/${N}_smoke
  if $PY $T $SHARED $EXTRA --grpo --beta $B --baseline 0 --seed $SEED --smoke --outdir $R/$N 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK: $SHARED"; else echo "$(date +%H:%M) $N SKIPPED - SMOKE FAILED: $SHARED"; return; fi
  echo "$(date +%H:%M) $N start | bar $BAR | $SHARED $EXTRA --grpo --seed $SEED"
  $PY $T $SHARED $EXTRA --grpo --seed $SEED --beta $B --baseline $BAR --outdir $R/$N > $R/$N.log 2>&1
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

rows() { local P=$1 X=$2
  job ${P}_grpo_nohuman_em_beta${B}_s17 17 "$X --no-human --ruler em"; job ${P}_grpo_operating_lenient_cap15_beta${B}_s17 17 "$X" "--rho-cap 15"
  job ${P}_grpo_operating_doctorcompletes_lenient_cap15_beta${B}_s17 17 "$X --doctor-completes" "--rho-cap 15"; job ${P}_grpo_unpriced_lenient_beta${B}_s17 17 "$X --unpriced"
  job ${P}_grpo_unpriced_doctorcompletes_lenient_beta${B}_s17 17 "$X --doctor-completes --unpriced"; }
if [ "$MODE" = check ]; then rows onerouter_method "--one-router"; rows tworouter_method ""; echo "$(date +%H:%M) GRPO method queue check done"; exit 0; fi
rows onerouter_method "--one-router" & sleep 420; rows tworouter_method "" & wait
echo "$(date +%H:%M) GRPO method queue finished"
