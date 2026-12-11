#!/bin/bash
# tworouter_design_queue2_11Dec.sh (11 Dec 2026) — waiting list for the three Two routers / All-Paths (Reward) cells still
# open in the fixed summary table (Jonathan, 11 Dec). Our routing method, both routers trained, seed 17, entropy 0.1,
# lenient ruler on the high-risk tier — the settings of the full-method run already read; only the row changes:
#   1  AI -> Human -> Human, without failure and human costs   --doctor-completes --unpriced
#   2  AI -> Human -> Human, with failure and human costs      --doctor-completes
#   3  AI -> Human -> AI,    without failure and human costs   --unpriced
# One lane, runs in sequence (the first queue is still using the GPU). Before each run: wait until 9 GB of GPU memory is
# free (checked every 5 minutes, up to 12 hours). Each run: smoke; bar = best fixed policy on validation from that
# row's own dry run; training; the ONE held-out read only if validation beats the bar. A run whose folder exists is skipped.
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
T=lab_package/medagentbench/tworouter_design_trainer_v15_DRAFT.py; RD=lab_package/medagentbench/tworouter_design_test_read_v13_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1
echo "$(date +%H:%M) queue2 started | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

wait_gpu() { for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
bar() { $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | options shared by trainer and read
  local N=$1 SHARED=$2 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 12 hours"; return; fi
  rm -rf $R/${N}_smoke
  if $PY $T $SHARED --beta $B --baseline 0 --seed 17 --smoke --outdir $R/$N 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK: $SHARED"; else echo "$(date +%H:%M) $N SKIPPED - SMOKE FAILED: $SHARED"; return; fi
  echo "$(date +%H:%M) $N start | bar $BAR | $SHARED"
  $PY $T $SHARED --seed 17 --beta $B --baseline $BAR --outdir $R/$N > $R/$N.log 2>&1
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
}

job tworouter_design_unpriced_doctorcompletes_lenient_beta${B}_s17 "--doctor-completes --unpriced"
job tworouter_design_operating_doctorcompletes_lenient_beta${B}_s17 "--doctor-completes"
job tworouter_design_unpriced_lenient_beta${B}_s17 "--unpriced"
echo "$(date +%H:%M) queue2 finished"
