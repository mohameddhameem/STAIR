#!/bin/bash
# onerouter_method_lowpen2_26Dec.sh (26 Dec 2026) - EIGHTEEN runs: ONE router on MedAgentBench in the adopted setting, so that
# the number of routers (one or two) can be chosen like for like. Decided by Jonathan, 26 Dec 23:27: "For medagentbench, we
# need to select one router or two routers because we have to use GRPO. There is no label."; 23:30: "yes, let's put
# one-router queue."
# ONE router = one adapter answers every stage (lookups, decision, report), option --one-router of trainer v2.6 (in the
# trainer since v2.1; used for the ablation of 17 Dec). The two-router runs it is compared with are those of 25 and 26 Dec.
# The eighteen runs, seeds 17, 18, 19 each, all with the penalty of 2 points (--low-risk-penalty 2):
#   AI -> Human -> AI,    router trained with the Together AI price, and with the FLOP cost
#   AI -> Human -> Human, router trained with the Together AI price, and with the FLOP cost
#   all AI,               router trained with the Together AI price, and with the FLOP cost
# Everything else as in the two-router runs of the same rows: GRPO (Reward), exact match in training, entropy 0.1, 40 epochs;
# with the doctor: limit 15 and the expected-failure reward.
# This file is tworouter_method_lowpen2_rows_25Dec.sh (sha d17216fedf50) with these changes and nothing else:
#   1. lane(): the six rows above, each with --one-router (run names start with "onerouter_method_"); the row
#      AI -> Human -> AI with the Together AI price is added (its two-router runs were in the script of 25 Dec 14:19);
#   2. check: the penalty tables are printed with --one-router;
#   3. the words "one-router runs" in the three status lines.
# Trainer v2.6 (5b0c9a500297) and read v2.4 (4cf24ae9c524) UNCHANGED. The rows trained with the FLOP cost get no price option.
# ROUTING LEVEL: stage-level, one router. SCORING IN TRAINING: exact match. SCORING REPORTED: exact match on the held-out
# test (150), one read per run by the read v2.4; costs in the reporting format are computed afterwards by the re-costing script.
# Three lanes side by side (seeds 17, 18, 19).
#   bash lab_package/medagentbench/onerouter_method_lowpen2_26Dec.sh check   bars, penalty tables, read dry run (no GPU)
#   bash lab_package/medagentbench/onerouter_method_lowpen2_26Dec.sh run     the three lanes (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v26_DRAFT.py; RD=$M/tworouter_method_test_read_v24_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1; P="--price-weak 0.30 --price-strong 1.20"
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) one-router runs $MODE | $P | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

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
  job onerouter_method_grpo_together_expfail_operating_emtier_cap15_lowpen2_beta${B}_s$1 $1 "--one-router --ruler em $P" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job onerouter_method_grpo_expfail_operating_emtier_cap15_lowpen2_beta${B}_s$1 $1 "--one-router --ruler em" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job onerouter_method_grpo_together_expfail_operating_doctorcompletes_emtier_cap15_lowpen2_beta${B}_s$1 $1 "--one-router --doctor-completes --ruler em $P" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job onerouter_method_grpo_expfail_operating_doctorcompletes_emtier_cap15_lowpen2_beta${B}_s$1 $1 "--one-router --doctor-completes --ruler em" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job onerouter_method_grpo_together_nohuman_em_lowpen2_beta${B}_s$1 $1 "--one-router --no-human --ruler em $P" "--grpo --low-risk-penalty 2"
  job onerouter_method_grpo_nohuman_em_lowpen2_beta${B}_s$1 $1 "--one-router --no-human --ruler em" "--grpo --low-risk-penalty 2"
}
if [ "$MODE" = check ]; then
  for X in "--one-router --no-human --ruler em $P" "--one-router --doctor-completes --ruler em $P --rho-cap 15 --expected-failure"; do
    echo "LOW-RISK PENALTY TABLE | $X --low-risk-penalty 2"
    $PY $T $X --low-risk-penalty 2 --dry-run 2>&1 | grep -E 'low-risk-penalty.*task(2|5|8|9) |Error|Traceback|assert' | cut -c1-300
  done
  lane 17; lane 18; lane 19; echo "$(date +%H:%M) one-router runs check done"; exit 0; fi
lane 17 & sleep 420; lane 18 & sleep 420; lane 19 & wait
echo "$(date +%H:%M) one-router runs finished"
