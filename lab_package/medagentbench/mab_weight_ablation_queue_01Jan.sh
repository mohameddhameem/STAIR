#!/bin/bash
# mab_weight_ablation_queue_01Jan.sh (1 Jan 2027) - COST-WEIGHT ABLATION on MedAgentBench, validation only.
# Decided by Jonathan, 1 Jan 2027: weights per dataset chosen by an ablation on validation (09:20); cost weights 0.10, 0.30
# and 0.50 (09:39); the same ablation on MedAgentBench, with the risk weight kept as a declared price (15:56: "yes, please").
# FOUR runs, seed 17, all on the row AI -> Human -> AI trained with the Together AI token price, penalty of 2 points:
#   cost weight 0.30, one router      cost weight 0.30, two routers
#   cost weight 0.50, one router      cost weight 0.50, two routers
# The cost weight 0.10 is not retrained: its runs are those of 25-26 Dec (seed 17, trainer v2.6, which v2.7 equals without --lam).
# Everything else as in those runs: GRPO (Reward), exact match in training, entropy 0.1, 40 epochs, limit 15 and the
# expected-failure reward, per-instance over-budget term (decision of 1 Jan 10:36), operating failure cost.
# Trainer v2.7 = v2.6 + the option --lam (the cost weight).
# NO HELD-OUT READ: this file is onerouter_method_lowpen2_26Dec.sh (sha 8dce325c36ef) with the six rows replaced by the
# four runs above, the option --lam added, and the held-out read and the per-task design printout REMOVED (decision of
# 1 Jan 15:54: validation for the selection; the held-out test is read only after the selection is recorded).
# One run after the other.
#   bash lab_package/medagentbench/mab_weight_ablation_queue_01Jan.sh check   hash, bars and route tables by dry run (no GPU, nothing trained)
#   bash lab_package/medagentbench/mab_weight_ablation_queue_01Jan.sh run     the four runs (in tmux "mabweightablation")
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_method_trainer_v27_DRAFT.py; WANT=f7ad1005d15d
R=/mnt/hdd/jonathan/runs/mab; B=0.1; MODE=$1; P="--price-weak 0.30 --price-strong 1.20"
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
GOT=$(sha256sum $T | cut -c1-12)
echo "$(date '+%d %b %Y %H:%M') MedAgentBench cost-weight ablation $MODE | $P | trainer sha $GOT (registered $WANT) | beta $B | branch $(git branch --show-current) | commit $(git log --oneline | head -1 | cut -c1-7)"
if [ "$GOT" != "$WANT" ]; then echo "REFUSING: the trainer is not the registered file"; exit 1; fi

wait_gpu() { for i in $(seq 1152); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 9000 ] && return 0; sleep 300; done; return 1; }
bar() { $PY $T "$@" --dry-run 2>&1 | python3 -c "import re,sys; m=re.findall(r'= ([+-]\d+\.\d+)\s+<- --baseline', sys.stdin.read()); print(m[-1] if m else '')"; }

job() {  # name | seed | options shared with the dry run | options of the training only
  local N=$1 SEED=$2 SHARED=$3 EXTRA=$4 BAR
  if [ -e $R/$N ]; then echo "$(date +%H:%M) $N SKIPPED - run folder exists"; return; fi
  BAR=$(bar $SHARED); if [ -z "$BAR" ]; then echo "$(date +%H:%M) $N SKIPPED - no bar from the dry run"; return; fi
  if [ "$MODE" = check ]; then
    $PY $T $SHARED --dry-run 2>&1 | grep -E 'cost weight of the reward|design prices|cost by PRICE|Error|Traceback|assert' | cut -c1-260
    echo "CHECK $N | bar $BAR | seed $SEED | $SHARED | training only: $EXTRA"; return; fi
  if ! wait_gpu; then echo "$(date +%H:%M) $N SKIPPED - GPU memory not free within 96 hours"; return; fi
  rm -rf $R/${N}_smoke
  if $PY $T $SHARED $EXTRA --beta $B --baseline 0 --seed $SEED --smoke --outdir $R/$N 2>&1 | grep -q '"FINAL": true'; then echo "$(date +%H:%M) smoke OK: $SHARED"; else echo "$(date +%H:%M) $N SKIPPED - SMOKE FAILED: $SHARED"; return; fi
  echo "$(date +%H:%M) $N start | bar $BAR | $SHARED $EXTRA --seed $SEED"
  $PY $T $SHARED $EXTRA --seed $SEED --beta $B --baseline $BAR --outdir $R/$N > $R/$N.log 2>&1
  echo "$(date +%H:%M) $N training exit=$?"
  if [ ! -f $R/$N/manifest.json ]; then echo "$N no finished training:"; tail -3 $R/$N.log | cut -c1-300; return; fi
  python3 - $R/$N/manifest.json $BAR $N <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1])); f = m["final_fullval"]; bar = float(sys.argv[2])
print(sys.argv[3], "| cost weight in the manifest", m["lambda"], "| validation (not held-out): reward", f["val_meanR_delivered"], "(bar", bar, ")",
      "BAR_MET" if f["val_meanR_delivered"] > bar else "BAR_NOT_MET", "| exact", f["val_acc_em"], "| AI cost % of always-escalate", f["val_cost_pct_always_escalate"],
      "| first lookup", f["first_lookup"], "| low", f["decision_low"], "| high", f["decision_high"], "| failed AI", f["high_tier"]["failed_ai_decisions"])
PYEOF
}

for W in 0.30 0.50; do TAG="w$(echo $W | tr -d .)"
  job ablation_${TAG}_onerouter_method_grpo_together_expfail_operating_emtier_cap15_lowpen2_beta${B}_s17 17 "--one-router --ruler em $P --lam $W" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
  job ablation_${TAG}_tworouter_method_grpo_together_expfail_operating_emtier_cap15_lowpen2_beta${B}_s17 17 "--ruler em $P --lam $W" "--grpo --rho-cap 15 --expected-failure --low-risk-penalty 2"
done
if [ "$MODE" = check ]; then
  echo "the cost weight 0.10 (runs of 25-26 Dec, seed 17):"
  for N in onerouter_method_grpo_together_expfail_operating_emtier_cap15_lowpen2_beta${B}_s17 tworouter_method_grpo_together_expfail_operating_emtier_cap15_lowpen2_beta${B}_s17; do
    [ -f $R/$N/manifest.json ] && echo "  found: $N" || echo "  MISSING: $N"; done
  tmux has-session -t mabweightablation 2>/dev/null && echo "WARNING: tmux session mabweightablation already exists"
  tmux has-session -t weightablation 2>/dev/null && echo "  the HotpotQA / 2Wiki ablation queue is RUNNING (not touched)"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
  echo "$(date +%H:%M) check done: nothing was trained"; exit 0; fi
echo "$(date '+%d %b %Y %H:%M') MedAgentBench cost-weight ablation finished"
