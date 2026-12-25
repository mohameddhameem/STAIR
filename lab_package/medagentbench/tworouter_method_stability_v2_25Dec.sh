#!/bin/bash
# tworouter_method_stability_v2_25Dec.sh (25 Dec 2026) - NINE runs: three training settings tested against the unstable
# training of AI -> Human -> AI (25 Dec: the doctor escalation is unlearned in mid-training in 3 of 6 runs, and the low-risk
# decisions move to the weak model while the doctor is learned). Decided by Jonathan, 25 Dec 14:10 and 14:11: "I want to
# test candidate C"; "let's experiment and adjust penalty".
#   Candidate C, penalty 2: a wrong low-risk answer costs 2 points more in training   --low-risk-penalty 2   (trainer v2.6)
#   Candidate C, penalty 5: the same with 5 points                                     --low-risk-penalty 5
#   Candidate B: 16 routes sampled per training instance (now 8)                       --G 16
# Candidate A (limit on the failure penalty 5) was withdrawn at the check of 13:47 and is not in this file.
# One change per candidate; everything else as in the run "grpo_together_expfail_operating_emtier_cap15" of 24 Dec:
# AI -> Human -> AI with costs, Together AI prices 0.30 / 1.20 in the reward, two routers, GRPO (Reward), exact match in
# training, entropy 0.1, 40 epochs, limit 15, expected-failure reward, seeds 17, 18, 19.
# This file is tworouter_method_stability_25Dec.sh (sha 6a839a2d19cc) with these changes and nothing else:
#   1. the trainer is v2.6 (v2.5 plus the option --low-risk-penalty; without the option its behaviour is v2.5's);
#   2. lane(): the three candidates (run names "lowpen2", "lowpen5", "G16");
#   3. check: the table of the low-risk penalty for 2 and 5 in place of the expected-failure tables.
# Held-out read v2.4 (sha 4cf24ae9c524) is UNCHANGED; the penalty is not passed to it (training only).
# Three lanes side by side (seeds 17, 18, 19); in each lane: penalty 2, penalty 5, 16 routes.
#   bash lab_package/medagentbench/tworouter_method_stability_v2_25Dec.sh check   bars, penalty tables, read dry run (no GPU)
#   bash lab_package/medagentbench/tworouter_method_stability_v2_25Dec.sh run     the three lanes (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v26_DRAFT.py; RD=$M/tworouter_method_test_read_v24_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1; P="--price-weak 0.30 --price-strong 1.20"
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) stability runs $MODE | $P | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

wait_gpu() { for i in $(seq 1152); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
bar() { $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | seed | options shared by trainer and read | options of the trainer only
  local N=$1 SEED=$2 SHARED=$3 EXTRA=$4 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if [ "$MODE" = check ]; then
    $PY $T $SHARED --dry-run 2>&1 | grep -E 'design prices|cost by PRICE|routes by task type|^   (task)?[0-9]+ \|' | cut -c1-260
    echo "CHECK $N | bar $BAR | seed $SEED | ${SHARED:-(no option: AI -> Human -> AI with costs)} | trainer only: ${EXTRA:-none} | read dry run: $($PY $RD $SHARED --dry-run 2>&1 | grep -E 'paths over|REFUS|Error' | cut -c1-120)"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 96 hours"; return; fi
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
  job tworouter_method_grpo_together_expfail_operating_emtier_cap15_lowpen2_beta${B}_s$1 $1 "--ruler em $P" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job tworouter_method_grpo_together_expfail_operating_emtier_cap15_lowpen5_beta${B}_s$1 $1 "--ruler em $P" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 5"
  job tworouter_method_grpo_together_expfail_operating_emtier_cap15_G16_beta${B}_s$1 $1 "--ruler em $P" "--grpo --G 16 --rho-cap 15 --expected-failure"
}
if [ "$MODE" = check ]; then
  for X in 2 5; do
    echo "LOW-RISK PENALTY TABLE | --ruler em $P --rho-cap 15 --expected-failure --low-risk-penalty $X"
    $PY $T --ruler em $P --rho-cap 15 --expected-failure --low-risk-penalty $X --dry-run 2>&1 | grep -E 'low-risk-penalty|Error|Traceback|assert' | cut -c1-300
  done
  lane 17; lane 18; lane 19; echo "$(date +%H:%M) stability runs check done"; exit 0; fi
lane 17 & sleep 420; lane 18 & sleep 420; lane 19 & wait
echo "$(date +%H:%M) stability runs finished"
