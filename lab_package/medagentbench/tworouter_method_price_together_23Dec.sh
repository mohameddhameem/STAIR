#!/bin/bash
# tworouter_method_price_together_23Dec.sh (23 Dec 2026) - NINE runs: the method retrained with the cost by PRICE per token in the
# reward, at the TOGETHER AI prices (decided by Jonathan with Prof. Pan, 23 Dec: Together AI for all five models; on
# MedAgentBench: weak Qwen2.5-7B 0.30 and strong Qwen2.5-72B 1.20 USD per million tokens, input = output; router 0.10).
# This file is tworouter_method_price_17Dec.sh (sha fef91b284220) with THREE changes and nothing else:
#   1. the prices: --price-weak 0.30 --price-strong 1.20 (17 Dec: 0.20 and 0.90), so every cost of the weak model is
#      x 2.5714 (17 Dec: x 2.2857); strong / weak price ratio 4.0 (17 Dec: 4.5; by model size 10.3);
#   2. the run names: "grpo_together" in place of "grpo_price", so the 17 Dec runs are neither touched nor skipped over;
#   3. the words "Together AI" in the two status lines.
# Trainer v2.5 (sha 596076c9c22c) and held-out read v2.4 (sha 4cf24ae9c524) are UNCHANGED: they take the prices as options.
# The router's own cost is not in the reward (as before); it is added in the reported cost.
# ROUTING LEVEL: stage-level. Two routers trained together, GRPO (Reward) (--grpo, 8 routes per instance), exact-match
# scoring in training (--ruler em), entropy 0.1, 40 epochs. Rows with costs: SGD 657 / 661, doctor SGD 4.67 / 7.58, failure
# price limited to 15 in training only (--rho-cap 15), expected-failure reward (--expected-failure, option A).
# Read v2.4: one held-out read per router; a run below its bar is read with --report-below-bar and marked.
# Three lanes side by side (seeds 17, 18, 19); in each lane: all AI, then AI -> Human -> AI, then AI -> Human -> Human.
#   bash lab_package/medagentbench/tworouter_method_price_together_23Dec.sh check   price factor, failure rates, bars, read dry run (no GPU)
#   bash lab_package/medagentbench/tworouter_method_price_together_23Dec.sh run     the three lanes (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v25_DRAFT.py; RD=$M/tworouter_method_test_read_v24_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1; P="--price-weak 0.30 --price-strong 1.20"
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) Together AI price runs $MODE | $P | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

wait_gpu() { for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
bar() { $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | seed | options shared by trainer and read | options of the trainer only
  local N=$1 SEED=$2 SHARED=$3 EXTRA=$4 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if [ "$MODE" = check ]; then
    $PY $T $SHARED --dry-run 2>&1 | grep -E 'design prices|cost by PRICE|routes by task type|^   (task)?[0-9]+ \|' | cut -c1-260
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
  job tworouter_method_grpo_together_nohuman_em_beta${B}_s$1 $1 "--no-human --ruler em $P" "--grpo"
  job tworouter_method_grpo_together_expfail_operating_emtier_cap15_beta${B}_s$1 $1 "--ruler em $P" "--grpo --rho-cap 15 --expected-failure"
  job tworouter_method_grpo_together_expfail_operating_doctorcompletes_emtier_cap15_beta${B}_s$1 $1 "--doctor-completes --ruler em $P" "--grpo --rho-cap 15 --expected-failure"
}
if [ "$MODE" = check ]; then
  for X in "--ruler em $P" "--doctor-completes --ruler em $P"; do
    echo "EXPECTED-FAILURE TABLE | $X --rho-cap 15 --expected-failure"
    $PY $T $X --rho-cap 15 --expected-failure --dry-run 2>&1 | grep -E 'cost by PRICE|expected-failure|Error|Traceback|assert' | cut -c1-900
  done
  lane 17; lane 18; lane 19; echo "$(date +%H:%M) Together AI price runs check done"; exit 0; fi
lane 17 & sleep 420; lane 18 & sleep 420; lane 19 & wait
echo "$(date +%H:%M) Together AI price runs finished"
