#!/bin/bash
# tworouter_method_exact_queue_13Dec.sh (13 Dec 2026) - the human-escalation rows of slide 3 trained with EXACT MATCH:
# four rows x four columns = 16 cells; 15 runs here (the cell two routers / All-Paths / AI -> Human -> AI with costs
# exists: tworouter_method_operating_emtier_cap15_beta0.1_s17, and is skipped because its folder exists).
# Settings confirmed by Jonathan on 13 Dec 09:03:
#   ROUTING LEVEL:        stage-level in every run (trainer v2.2, unchanged)
#   SCORING IN TRAINING:  exact match (--ruler em, written on every run line)
#   SCORING REPORTED:     exact match; lenient beside it on the high-risk tier
#   COSTS:                failure cost SGD 657 / 661 and doctor cost SGD 4.67 / 7.58 in the "with costs" rows; none in "without costs" (--unpriced)
#   POINT REDUCTION for a failed high-risk decision, in training: limited to 15 in the "with costs" rows (--rho-cap 15,
#                         trainer only); the bar, the validation figures and the held-out read use the real price
#   SEED:                 17 (seeds 18 and 19 of the main cell run from tworouter_method_exacttier_cap15_seeds_13Dec.sh)
# Rows: AI -> Human -> Human (--doctor-completes) and AI -> Human -> AI, each without and with costs.
# Columns: one router (--one-router) or two; GRPO (Reward) (--grpo, trainer only) or All-Paths (Reward).
# Three lanes side by side; each run waits for 9 GB of free GPU memory; smoke; bar from its own dry run; training; the ONE
# held-out read only if validation beats the bar; by-task table. A run whose folder exists is skipped.
#   bash lab_package/medagentbench/tworouter_method_exact_queue_13Dec.sh check   one CHECK line per run (no GPU)
#   bash lab_package/medagentbench/tworouter_method_exact_queue_13Dec.sh run     the three lanes (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v22_DRAFT.py; RD=$M/tworouter_method_test_read_v22_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) exact-match queue $MODE | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

wait_gpu() { for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
bar() { $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | seed | options shared by trainer and read | options of the trainer only
  local N=$1 SEED=$2 SHARED=$3 EXTRA=$4 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if [ "$MODE" = check ]; then
    $PY $T $SHARED --dry-run 2>&1 | grep -E 'design prices|routes by task type|^   (task)?[0-9]+ \|' | cut -c1-260
    echo "CHECK $N | bar $BAR | seed $SEED | ${SHARED:-(no option: AI -> Human -> AI with costs)} | trainer only: ${EXTRA:-none} | read dry run: $($PY $RD $SHARED --dry-run 2>&1 | grep -E 'paths over|REFUS|Error' | cut -c1-120)"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 12 hours"; return; fi
  rm -rf $R/${N}_smoke
  if $PY $T $SHARED $EXTRA --beta $B --baseline 0 --seed $SEED --smoke --outdir $R/$N 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK: $SHARED"; else echo "$(date +%H:%M) $N SKIPPED - SMOKE FAILED: $SHARED"; return; fi
  echo "$(date +%H:%M) $N start | bar $BAR | $SHARED $EXTRA --seed $SEED"
  $PY $T $SHARED $EXTRA --seed $SEED --beta $B --baseline $BAR --outdir $R/$N > $R/$N.log 2>&1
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

rows() {  # name prefix | options of the design (one router or two) | GRPO or All-Paths (trainer only) | tag in the name
  local P=$1 X=$2 G=$3 TAG=$4
  job ${P}_${TAG}unpriced_doctorcompletes_emtier_beta${B}_s17 17 "$X --doctor-completes --unpriced --ruler em" "$G"
  job ${P}_${TAG}operating_doctorcompletes_emtier_cap15_beta${B}_s17 17 "$X --doctor-completes --ruler em" "$G --rho-cap 15"
  job ${P}_${TAG}unpriced_emtier_beta${B}_s17 17 "$X --unpriced --ruler em" "$G"
  job ${P}_${TAG}operating_emtier_cap15_beta${B}_s17 17 "$X --ruler em" "$G --rho-cap 15"
}
lane1() { rows tworouter_method "" "" ""; rows onerouter_method "--one-router" "" ""; }
lane2() { rows onerouter_method "--one-router" "--grpo" "grpo_"; }
lane3() { rows tworouter_method "" "--grpo" "grpo_"; }
if [ "$MODE" = check ]; then lane1; lane2; lane3; echo "$(date +%H:%M) exact-match queue check done"; exit 0; fi
lane1 & sleep 420; lane2 & sleep 420; lane3 & wait
echo "$(date +%H:%M) exact-match queue finished"
