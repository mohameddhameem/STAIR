#!/bin/bash
# read_below_bar_15Dec.sh (15 Dec 2026) - the ONE held-out read of the 8 exact-match runs whose validation did not beat
# their bar, so that every cell of slide 3 carries a held-out number and the main cell shows three seeds.
# Jonathan, 15 Dec 16:40-16:42: "We can just show what we have.. rather than saying not met bar"; the all-AI cell
# "60.67 @ 37.8-38.0 (three seeds) ... is expected result"; OK with a three-seed range for the human-escalation cell.
# CHANGE OF RULE (his decision; launch of "run" = confirmation): the held-out test is read also for a run below its bar;
# EVERY such run is reported and marked; none is selected; still one read per router.
# ROUTING LEVEL: stage-level. SCORING IN TRAINING: exact match. SCORING REPORTED: exact match, lenient beside it.
# Nothing is trained. Read script tworouter_method_test_read_v23_DRAFT.py = v2.2 + --report-below-bar.
#   bash lab_package/medagentbench/read_below_bar_15Dec.sh check   one CHECK line per run (no GPU, nothing written)
#   bash lab_package/medagentbench/read_below_bar_15Dec.sh run     the 8 reads, one after the other (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; RD=$M/tworouter_method_test_read_v23_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) below-bar reads $MODE | read sha $(sha256sum $RD | cut -c1-12) | trainer sha $(sha256sum $M/tworouter_method_trainer_v22_DRAFT.py | cut -c1-12)"
wait_gpu() { for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
rd() {  # run folder name | options shared with its training
  local N=$1 SHARED=$2
  if [ ! -f $R/$N/manifest.json ]; then echo "$N SKIPPED - no finished training"; return; fi
  if [ -e $R/$N/test_read_manifest.json ]; then echo "$N SKIPPED - this router has had its held-out read"; return; fi
  if [ "$MODE" = check ]; then
    echo "CHECK $N | $SHARED | $(python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print('validation', m['final_fullval']['val_meanR_delivered'], 'bar', m.get('kill_baseline'))" $R/$N/manifest.json) | read dry run: $($PY $RD $SHARED --report-below-bar --dry-run 2>&1 | grep -E 'paths over|REFUS|Error' | cut -c1-120)"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 12 hours"; return; fi
  $PY $RD $SHARED --report-below-bar --run-dir $R/$N > $R/${N}_testread.log 2>&1
  echo "$(date +%H:%M) $N $(grep -E '^HELD-OUT|REFUSING' $R/${N}_testread.log | cut -c1-700)"
  python3 $M/tworouter_design_by_task.py $R/$N 2>&1 | grep -E "^task" | cut -c1-200 | sed "s/^/   [$N] /"
}
rd tworouter_method_operating_emtier_cap15_beta0.1_s18 "--ruler em"
rd tworouter_method_operating_emtier_cap15_beta0.1_s19 "--ruler em"
rd tworouter_method_grpo_operating_emtier_cap15_beta0.1_s17 "--ruler em"
rd onerouter_method_grpo_operating_emtier_cap15_beta0.1_s17 "--one-router --ruler em"
rd onerouter_method_operating_emtier_cap15_beta0.1_s17 "--one-router --ruler em"
rd onerouter_method_grpo_operating_doctorcompletes_emtier_cap15_beta0.1_s17 "--one-router --doctor-completes --ruler em"
rd onerouter_method_operating_doctorcompletes_emtier_cap15_beta0.1_s17 "--one-router --doctor-completes --ruler em"
rd tworouter_method_operating_emtier_beta0.1_s17 "--ruler em"
echo "$(date +%H:%M) below-bar reads $MODE done"
