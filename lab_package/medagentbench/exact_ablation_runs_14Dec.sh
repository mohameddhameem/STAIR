#!/bin/bash
# exact_ablation_runs_14Dec.sh (14 Dec 2026) - TWO runs, one after the other, that bring two ablation results onto the
# exact-match standard (Jonathan, 14 Dec 09:29: exact match for all runs; 09:59: "let's run the first two").
# RUN 1 - ROUTING LEVEL: stage-level. Ablation 2 of the two-router study, with the doctor: the lookup router is NOT trained
#   (--fix-router1: lookups and reports stay with the weak model), only the decision router is trained. All-Paths (Reward),
#   AI -> Human -> AI with costs, SCORING IN TRAINING: exact match (--ruler em), point reduction limited to 15 in training
#   (--rho-cap 15), seed 17. Trainer v2.2 unchanged. Lenient-trained counterpart: 59.33 @ 28.8 + SGD 184 (11 Dec).
# RUN 2 - ROUTING LEVEL: TASK-LEVEL (one router, one decision per task; for the ablation slide only; approved).
#   The run onerouter_aida_operating_s17 of 9 Dec (76.67 @ 62.7 + SGD 184) with --ruler em in place of --ruler lenient;
#   same trainer and read (training6 v1.3), same options otherwise, seed 17; bar from its own dry run.
# COSTS in both: failure cost SGD 657 / 661, doctor cost SGD 4.67 / 7.58. SCORING REPORTED: exact match.
# One held-out read per run, only if its validation beats its bar. A run whose folder exists is skipped.
#   bash lab_package/medagentbench/exact_ablation_runs_14Dec.sh check   one CHECK line per run (no GPU)
#   bash lab_package/medagentbench/exact_ablation_runs_14Dec.sh run     the two runs (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v22_DRAFT.py; RD=$M/tworouter_method_test_read_v22_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) exact-match ablation runs $MODE | trainer sha $(sha256sum $T | cut -c1-12) | read sha $(sha256sum $RD | cut -c1-12) | beta $B"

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


# ---- the one TASK-LEVEL run (ablation slide only; approved by Jonathan 14 Dec 09:59): the run of 9 Dec with --ruler em
T6=$M/training6_trainer_v13_DRAFT.py; TR6=$M/training6_test_read_v13_DRAFT.py
TLOPT="--price operating --rho-cap 15 --explore-below-gate-only --doctor-then-report --ruler em --explore-epochs 10"
tasklevel() {
  local S=17 N=onerouter_aida_operating_em_s17 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$($PY $T6 $TLOPT --dry-run 2>&1 | grep 'anchors one router\] val' | grep -o 'best fixed policy = [+-][0-9.]*' | grep -o '[+-][0-9.]*$')
  if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if [ "$MODE" = check ]; then
    echo "CHECK $N | TASK-LEVEL | trainer sha $(sha256sum $T6 | cut -c1-12) | read sha $(sha256sum $TR6 | cut -c1-12) | bar $BAR | seed $S | $TLOPT | $($PY $T6 $TLOPT --dry-run 2>&1 | grep -E 'dry-run\] (OK|doctor)' | tr '\n' ' ' | cut -c1-260)"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 12 hours"; return; fi
  echo "$(date +%H:%M) $N start | TASK-LEVEL | bar $BAR | $TLOPT --seed $S"
  $PY $T6 $TLOPT --baseline $BAR --seed $S --outdir $R/$N > $R/$N.log 2>&1
echo "$(date +%H:%M) $N training exit=$?"
if [ ! -f $R/$N/manifest.json ]; then echo "$N  no finished training - see $R/$N.log"; tail -3 $R/$N.log | cut -c1-300; return; fi
python3 - $R/$N/manifest.json $BAR <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1])); f = m.get("final_fullval") or m.get("final") or {}
key = [k for k in ("final_fullval", "final_val", "final") if k in m]
print("manifest keys with the final validation:", key)
v = m[key[0]] if key else {}
print("validation:", {k: v.get(k) for k in ("val_meanR_delivered", "val_acc", "val_acc_em", "val_mean_ai_cost")}, "| tier:", {k: v.get("high_tier", {}).get(k) for k in ("to_person", "deliver", "escalate", "fail_with_no_human")})
ok = bool(v) and v["val_meanR_delivered"] > float(sys.argv[2])
print("BAR_MET" if ok else "BAR_NOT_MET")
open(sys.argv[1] + ".barcheck", "w").write("1" if ok else "0")
PYEOF
if [ "$(cat $R/$N/manifest.json.barcheck)" != "1" ]; then echo "$N  validation bar $BAR not passed - no held-out read"; return; fi
$PY $TR6 --run-dir $R/$N --theta-h 0.8 > $R/${N}_testread.log 2>&1; echo "$(date +%H:%M) $N  held-out read exit=$?"
python3 - $R/$N/test_read_manifest.json <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1])); a = m["results"]["point_A_greedy"]; h = a["high_tier"]
print(f"HELD-OUT (one read): exact {a['acc_pct_em']} % | under the training ruler {a['acc_pct_with_H']} % | AI cost {a['cost_pct_always_escalate']} % of always-escalate | "
      f"tier: doctor {h['to_person']} of {h['n']}, weak {h['deliver']}, strong {h['escalate']}, failed AI decisions {h['fail_with_no_human']}, doctor SGD {h['human_cost_sgd']}, tier correct {h['correct']}")
PYEOF
}

job tworouter_method_operating_fixR1_emtier_cap15_beta${B}_s17 17 "--fix-router1 --ruler em" "--rho-cap 15"
tasklevel
echo "$(date +%H:%M) exact-match ablation runs $MODE done"
