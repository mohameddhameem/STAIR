#!/bin/bash
# tworouter_method_grpo_seeds_15Dec.sh (15 Dec 2026) - SIX runs: seeds 18 and 19 of the three GRPO (Reward), two-router cells
# whose seed-17 runs exist: AI models for all stages (60.67 @ 37.4), AI -> Human -> Human with costs (70.67 @ 33.0, doctor 30,
# 0 failed) and AI -> Human -> AI with costs (70.00 @ 37.5, doctor 15, 6 failed). Jonathan, 15 Dec 19:52: "Let's focus on
# GRPO(two routers)". Nothing differs from the seed-17 runs except the seed, and the read (v2.3; a run below its bar is read
# with --report-below-bar and marked; one read per router). The reward is the CURRENT one (option A is not in this script).
# ROUTING LEVEL: stage-level (trainer v2.2, unchanged). Two routers trained together, GRPO (Reward) (--grpo, trainer only,
# 8 routes per instance), exact-match scoring in training (--ruler em), entropy 0.1, 40 epochs. With costs: SGD 657 / 661,
# doctor SGD 4.67 / 7.58, failure penalty capped at 15 in training only (--rho-cap 15).
# Two lanes side by side (seed 18, seed 19); each run waits for 9 GB of free GPU memory; smoke; bar from its own dry run;
# training; the ONE held-out read; then the by-task table. A run whose folder exists is skipped.
#   bash lab_package/medagentbench/tworouter_method_grpo_seeds_15Dec.sh check   one CHECK line per run (no GPU)
#   bash lab_package/medagentbench/tworouter_method_grpo_seeds_15Dec.sh run     the two lanes (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v22_DRAFT.py; RD=$M/tworouter_method_test_read_v23_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) GRPO seeds $MODE | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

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
  if grep -q 'did not beat the declared bar' $R/${N}_testread.log; then   # validation below its bar: the refused call read nothing; read once, marked
    $PY $RD $SHARED --report-below-bar --run-dir $R/$N > $R/${N}_testread.log 2>&1; fi
  echo "$N $(grep -E '^HELD-OUT|REFUSING' $R/${N}_testread.log | cut -c1-700)"
  python3 $M/tworouter_design_by_task.py $R/$N 2>&1 | grep -E "^task" | cut -c1-200 | sed "s/^/   [$N] /"
}

lane() {  # seed
  job tworouter_method_grpo_nohuman_em_beta${B}_s$1 $1 "--no-human --ruler em" "--grpo"
  job tworouter_method_grpo_operating_doctorcompletes_emtier_cap15_beta${B}_s$1 $1 "--doctor-completes --ruler em" "--grpo --rho-cap 15"
  job tworouter_method_grpo_operating_emtier_cap15_beta${B}_s$1 $1 "--ruler em" "--grpo --rho-cap 15"
}
if [ "$MODE" = check ]; then lane 18; lane 19; echo "$(date +%H:%M) GRPO seeds check done"; exit 0; fi
lane 18 & sleep 420; lane 19 & wait
echo "$(date +%H:%M) GRPO seeds finished"
