#!/bin/bash
# tworouter_method_lowpen2_rows_25Dec.sh (25 Dec 2026) - FIFTEEN runs: the other rows of the MedAgentBench table trained with
# the adopted setting, so that the table is like for like. Decided by Jonathan, 25 Dec 20:58: "let's adopt the penalty of 2
# points as the training setting"; "yes, we should have the table like for like".
# The setting: in training only, a wrong answer on a low-risk instance costs 2 points more (--low-risk-penalty 2, trainer v2.6).
# Already trained with it (25 Dec, 14:21 to 15:58): AI -> Human -> AI with Together AI prices, seeds 17, 18, 19.
# The fifteen runs, seeds 17, 18, 19 each:
#   AI -> Human -> AI,    router trained with the FLOP cost
#   AI -> Human -> Human, router trained with the Together AI price, and with the FLOP cost
#   all AI,               router trained with the Together AI price, and with the FLOP cost
# Everything else as in the runs of 15 Dec, 16 Dec and 24 Dec of the same rows: two routers, GRPO (Reward), exact match in
# training, entropy 0.1, 40 epochs; with the doctor: limit 15 and the expected-failure reward.
# This file is tworouter_method_stability_v2_25Dec.sh (sha 1c91fb2e3e79) with these changes and nothing else:
#   1. lane(): the five rows above (run names with "lowpen2");
#   2. check: the penalty table for all AI and for AI -> Human -> Human, task types 2, 5, 8 and 9 only;
#   3. the words "penalty-2 rows" in the three status lines.
# The rows trained with the FLOP cost get no price option; trainer v2.6 and read v2.4 then cost by model size, as the
# trainers v2.2 / v2.4 and the read v2.3 of 15 and 16 Dec did. The check shows this by the bars (16 Dec: +0.3594 and +0.3607).
# Three lanes side by side (seeds 17, 18, 19).
#   bash lab_package/medagentbench/tworouter_method_lowpen2_rows_25Dec.sh check   bars, penalty tables, read dry run (no GPU)
#   bash lab_package/medagentbench/tworouter_method_lowpen2_rows_25Dec.sh run     the three lanes (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v26_DRAFT.py; RD=$M/tworouter_method_test_read_v24_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1; P="--price-weak 0.30 --price-strong 1.20"
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) penalty-2 rows $MODE | $P | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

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
  job tworouter_method_grpo_expfail_operating_emtier_cap15_lowpen2_beta${B}_s$1 $1 "--ruler em" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job tworouter_method_grpo_together_expfail_operating_doctorcompletes_emtier_cap15_lowpen2_beta${B}_s$1 $1 "--doctor-completes --ruler em $P" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job tworouter_method_grpo_expfail_operating_doctorcompletes_emtier_cap15_lowpen2_beta${B}_s$1 $1 "--doctor-completes --ruler em" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job tworouter_method_grpo_together_nohuman_em_lowpen2_beta${B}_s$1 $1 "--no-human --ruler em $P" "--grpo --low-risk-penalty 2"
  job tworouter_method_grpo_nohuman_em_lowpen2_beta${B}_s$1 $1 "--no-human --ruler em" "--grpo --low-risk-penalty 2"
}
if [ "$MODE" = check ]; then
  for X in "--no-human --ruler em $P" "--doctor-completes --ruler em $P --rho-cap 15 --expected-failure"; do
    echo "LOW-RISK PENALTY TABLE | $X --low-risk-penalty 2"
    $PY $T $X --low-risk-penalty 2 --dry-run 2>&1 | grep -E 'low-risk-penalty.*task(2|5|8|9) |Error|Traceback|assert' | cut -c1-300
  done
  lane 17; lane 18; lane 19; echo "$(date +%H:%M) penalty-2 rows check done"; exit 0; fi
lane 17 & sleep 420; lane 18 & sleep 420; lane 19 & wait
echo "$(date +%H:%M) penalty-2 rows finished"
