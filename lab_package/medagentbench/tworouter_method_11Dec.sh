#!/bin/bash
# tworouter_method_11Dec.sh (11 Dec 2026) — the routing method as restated by Jonathan at 15:37 (weak model first at
# every stage, at most two executions per stage, no task restart): trainer tworouter_method_trainer_v20_DRAFT.py v2.0.
# All-AI row first, seed 17, entropy 0.1, 40 epochs, registered reward. VALIDATION ONLY (the held-out test is not read
# by this script; the read is a separate, declared step).
#   bash lab_package/medagentbench/tworouter_method_11Dec.sh check          hashes + dry run of both versions (no GPU)
#   bash lab_package/medagentbench/tworouter_method_11Dec.sh run both       both routers trained
#   bash lab_package/medagentbench/tworouter_method_11Dec.sh run r2only     decision router trained, lookups and reports with the weak model
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
T=lab_package/medagentbench/tworouter_method_trainer_v20_DRAFT.py; RD=lab_package/medagentbench/tworouter_method_test_read_v20_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1
echo "$(date +%H:%M) method v2.0, $1 $2 | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12)"
if [ "$1" = check ]; then
  echo "===== BOTH ROUTERS TRAINED (--no-human --ruler em) ====="
  $PY $T --no-human --ruler em --dry-run > $R/tworouter_method_dryrun_both.txt 2>&1
  grep -E "^tworouter_method|^\[design\]|^ \"|^}|path self-test|^\[routes by task|^   task|^\[anchors\]|always-weak|^   \(|^\[paths of|^   [0-9b]+:|dry-run\] OK|Traceback|Error" $R/tworouter_method_dryrun_both.txt | cut -c1-300
  echo "----- Router 2, system prompt (the one changed phrase is the strong model's part) -----"
  grep -A1 "########## ROUTER 2 - decision after the strong model's lookup, low risk" $R/tworouter_method_dryrun_both.txt | tail -1 | cut -c1-900
  echo; echo "===== DECISION ROUTER TRAINED (--fix-router1 --no-human --ruler em) ====="
  $PY $T --fix-router1 --no-human --ruler em --dry-run 2>&1 | grep -E "path self-test|^\[routes by task|^   task|always-weak|dry-run\] OK|Traceback|Error" | cut -c1-300
  echo "full dry-run text of the first version: $R/tworouter_method_dryrun_both.txt"
  exit 0
fi
if [ "$1" != run ]; then echo "say check, or run both, or run r2only"; exit 1; fi
if [ "$2" = both ]; then OPT="--no-human --ruler em"; N=tworouter_method_nohuman_em_beta${B}_s17
elif [ "$2" = r2only ]; then OPT="--fix-router1 --no-human --ruler em"; N=tworouter_method_nohuman_fixR1_em_beta${B}_s17
else echo "say run both or run r2only"; exit 1; fi
if [ -e $R/$N ]; then echo "$N exists - stop"; exit 1; fi
BAR=$($PY $T $OPT --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')")
if [ -z "$BAR" ]; then echo "no bar from the dry run - stop"; exit 1; fi
for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && break; sleep 300; done
rm -rf $R/${N}_smoke
if $PY $T $OPT --beta $B --baseline 0 --seed 17 --smoke --outdir $R/$N 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK: $OPT"; else echo "$(date +%H:%M) SMOKE FAILED - stop"; exit 1; fi
echo "$(date +%H:%M) $N start | bar $BAR | $OPT"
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
