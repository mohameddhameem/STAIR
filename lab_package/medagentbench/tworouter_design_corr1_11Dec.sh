#!/bin/bash
# tworouter_design_corr1_11Dec.sh (11 Dec 2026) — test of CORRECTION 1 on the full method, all-AI row: both routers
# trained, our routing method, the cost penalty starts above always-escalate (--penalty-ref escalate). Lookup outcomes
# v1 (correction 2 was tested at 12:55 and is NOT used). Seed 17, entropy 0.1, 40 epochs. VALIDATION ONLY: the held-out
# test is not read by this script.
#   bash lab_package/medagentbench/tworouter_design_corr1_11Dec.sh check   hashes + dry run (no GPU, writes nothing)
#   bash lab_package/medagentbench/tworouter_design_corr1_11Dec.sh run     smoke, training, validation line (in tmux)
#   bash lab_package/medagentbench/tworouter_design_corr1_11Dec.sh run120  added 13:45: the SAME all-AI full method with the
#        REGISTERED penalty (no correction) trained for 120 epochs instead of 40, validation only - separates "trained too
#        briefly" from "the penalty" (the 120-epoch variant of the doctor row gained 0.028 validation reward at 13:28)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
T=lab_package/medagentbench/tworouter_design_trainer_v16_DRAFT.py; R=/mnt/hdd/jonathan/runs/mab; B=0.1
OPT="--no-human --ruler em --penalty-ref escalate"; N=tworouter_design_nohuman_penesc_em_beta${B}_s17
echo "$(date +%H:%M) correction 1, $1 | trainer v1.6 sha $(sha256sum $T | cut -c1-12) | $OPT"
if [ "$1" = check ]; then
  $PY $T $OPT --dry-run 2>&1 | grep -E "^tworouter_design|\[design\] |path self-test|^\[anchors\]|always-weak|^   \(|^\[paths of|^   [0-9b]:|dry-run\] OK|Traceback|AssertionError" | cut -c1-330
  echo "--- for comparison: the registered penalty (same trainer, no correction) ---"
  $PY $T --no-human --ruler em --dry-run 2>&1 | grep -E "always-weak|^\[paths of|^   [0-9b]:" | cut -c1-330
  exit 0
fi
if [ "$1" = run120 ]; then OPT="--no-human --ruler em --epochs 120"; N=tworouter_design_nohuman_em_beta${B}_ep120_s17
elif [ "$1" != run ]; then echo "say check, run or run120"; exit 1; fi
if [ -e $R/$N ]; then echo "$N exists - stop"; exit 1; fi
BAR=$($PY $T $OPT --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')")
if [ -z "$BAR" ]; then echo "no bar from the dry run - stop"; exit 1; fi
for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && break; sleep 300; done
rm -rf $R/${N}_smoke
if $PY $T $OPT --beta $B --baseline 0 --seed 17 --smoke --outdir $R/$N 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK"; else echo "$(date +%H:%M) SMOKE FAILED - stop"; exit 1; fi
echo "$(date +%H:%M) $N start | bar $BAR"
$PY $T $OPT --seed 17 --beta $B --baseline $BAR --outdir $R/$N > $R/$N.log 2>&1
echo "$(date +%H:%M) $N training exit=$?"
python3 - $R/$N/manifest.json $BAR <<'PYEOF'
import json, sys
f = json.load(open(sys.argv[1]))["final_fullval"]; bar = float(sys.argv[2])
print("VALIDATION: reward", f["val_meanR_delivered"], "(bar", bar, ")", "BAR_MET" if f["val_meanR_delivered"] > bar else "BAR_NOT_MET",
      "| exact", f["val_acc_em"], "lenient", f["val_acc_lenient"], "| AI cost %", f["val_cost_pct_always_escalate"],
      "| first lookup", f["first_lookup"], "| decisions", f["decision_low"], "| reports after an order", f["report_after_order"])
print("validation only - held-out NOT read")
PYEOF
