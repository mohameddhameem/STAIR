#!/bin/bash
# tworouter_design_queue3_11Dec.sh (11 Dec 2026) — waiting list for the fourth column of the summary table (Jonathan,
# 11 Dec 10:15): "Two routers - All-Paths (Reward), decision router trained" = Router 1's choice removed (the weak model
# does every lookup and writes every report), Router 2 trained. Our routing method, entropy 0.1, 40 epochs.
#   A  AI models for all stages, seeds 18 and 19 (seed 17 read at 09:07) — same files as seed 17 (trainer v1.4, read v1.2)
#   B  AI -> Human -> Human with costs; AI -> Human -> Human without costs; AI -> Human -> AI without costs, seed 17
#      (trainer v1.5, read v1.3; each option combination is smoke-tested before its run)
# One lane, in sequence. Before each run: wait until 9 GB of GPU memory is free (every 5 minutes, up to 12 hours).
# Bar = best fixed policy on validation from the configuration's own dry run; ONE held-out read only if the bar is met.
# With "check" as the first argument: prints hashes and each configuration's bar from its dry run, then stops (no GPU).
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench
T4=$M/tworouter_design_trainer_DRAFT.py; R2=$M/tworouter_design_test_read_DRAFT.py
T5=$M/tworouter_design_trainer_v15_DRAFT.py; R3=$M/tworouter_design_test_read_v13_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; CHECK=$1
echo "$(date +%H:%M) queue3 ${CHECK:-started} | trainer v1.4 $(sha256sum $T4 | cut -c1-12) read v1.2 $(sha256sum $R2 | cut -c1-12) | trainer v1.5 $(sha256sum $T5 | cut -c1-12) read v1.3 $(sha256sum $R3 | cut -c1-12) | beta $B"

wait_gpu() { for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
bar() { local T=$1; shift; $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | trainer | read | smoke (yes/no) | seed | options shared by trainer and read
  local N=$1 T=$2 RD=$3 SMOKE=$4 SEED=$5 SHARED=$6 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $T $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if [ "$CHECK" = check ]; then
    echo "CHECK $N | bar $BAR | seed $SEED | $SHARED | held-out read dry run: $($PY $RD $SHARED --dry-run 2>&1 | grep -E 'paths over|REFUS|Error' | cut -c1-120)"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 12 hours"; return; fi
  if [ $SMOKE = yes ]; then
    rm -rf $R/${N}_smoke
    if $PY $T $SHARED --beta $B --baseline 0 --seed $SEED --smoke --outdir $R/$N 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK: $SHARED"; else echo "$(date +%H:%M) $N SKIPPED - SMOKE FAILED: $SHARED"; return; fi
  fi
  echo "$(date +%H:%M) $N start | bar $BAR | $SHARED --seed $SEED"
  $PY $T $SHARED --seed $SEED --beta $B --baseline $BAR --outdir $R/$N > $R/$N.log 2>&1
  echo "$(date +%H:%M) $N training exit=$?"
  if [ ! -f $R/$N/manifest.json ]; then echo "$N no finished training:"; tail -3 $R/$N.log | cut -c1-300; return; fi
  python3 - $R/$N/manifest.json $BAR $N <<'PYEOF'
import json, sys
f = json.load(open(sys.argv[1]))["final_fullval"]; bar = float(sys.argv[2])
print(sys.argv[3], "validation: reward", f["val_meanR_delivered"], "(bar", bar, ")", "BAR_MET" if f["val_meanR_delivered"] > bar else "BAR_NOT_MET",
      "| exact", f["val_acc_em"], "lenient", f["val_acc_lenient"], "| AI cost %", f["val_cost_pct_always_escalate"],
      "| low", f["decision_low"], "| high", f["decision_high"], "| failed AI", f["high_tier"]["failed_ai_decisions"])
PYEOF
  $PY $RD $SHARED --run-dir $R/$N > $R/${N}_testread.log 2>&1
  echo "$N $(grep -E '^HELD-OUT|REFUSING' $R/${N}_testread.log | cut -c1-700)"
}

job tworouter_design_operating_doctorcompletes_fixR1_lenient_beta${B}_s17 $T5 $R3 yes 17 "--fix-router1 --doctor-completes"
job tworouter_design_nohuman_fixR1_em_beta${B}_s18 $T4 $R2 no 18 "--fix-router1 --no-human --ruler em"
job tworouter_design_unpriced_doctorcompletes_fixR1_lenient_beta${B}_s17 $T5 $R3 yes 17 "--fix-router1 --doctor-completes --unpriced"
job tworouter_design_nohuman_fixR1_em_beta${B}_s19 $T4 $R2 no 19 "--fix-router1 --no-human --ruler em"
job tworouter_design_unpriced_fixR1_lenient_beta${B}_s17 $T5 $R3 yes 17 "--fix-router1 --unpriced"
echo "$(date +%H:%M) queue3 ${CHECK:-finished}"
