#!/bin/bash
# heldout_together_26Dec.sh (26 Dec 2026) - HotpotQA: the HELD-OUT TEST read (1,481 questions) of the routers not yet read.
# It trains nothing. For each router: the store (GPU, about 10 minutes: the gate on the validation questions, then the
# router's probabilities for every held-out question; no answer is read; it refuses a second run for the same router).
# Then, once, the read-only readout: accuracy @ token price cost / FLOP cost, both with router, 0.5 threshold at both stages.
# Routers, in this order:
#   grpo_together_s17, _s18, _s19   GRPO (Reward), fresh adapter, trained with the Together AI prices (main results)
#   reward_together_s17             SFT (label) + Reward, trained with the Together AI prices
#   grpo_warm_together_s17          SFT(Label) + GRPO(Reward), trained with the Together AI prices
#   grpo_flop_s18, grpo_flop_s19    GRPO (Reward), fresh adapter, trained with the FLOP cost (seed 17 was read on 28 Oct)
# A router whose training folder does not exist is skipped and named.
#   bash lab_package/hotpotqa/heldout_together_26Dec.sh check   hashes, a dry run of every store (no GPU, nothing written)
#   bash lab_package/hotpotqa/heldout_together_26Dec.sh run     the stores one after the other, then the readout (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; B=/mnt/hdd/jonathan/runs/config_b; Q=lab_package/hotpotqa
ROUTERS="grpo_together_s17 grpo_together_s18 grpo_together_s19 reward_together_s17 grpo_warm_together_s17 grpo_flop_s18 grpo_flop_s19"
declare -A DIR=( [grpo_together_s17]=grpo_ret_qa_fresh_ep6_objective_together_s17 [grpo_together_s18]=grpo_ret_qa_fresh_ep6_objective_together_s18
  [grpo_together_s19]=grpo_ret_qa_fresh_ep6_objective_together_s19 [reward_together_s17]=reward_train_qa_together_s17
  [grpo_warm_together_s17]=grpo_ret_qa_a1_together_s17 [grpo_flop_s18]=grpo_ret_qa_fresh_ep6_objective_flop_s18 [grpo_flop_s19]=grpo_ret_qa_fresh_ep6_objective_flop_s19 )
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
ok() { G=$(sha256sum $1 | cut -c1-12); echo "  $1 sha $G (registered $2)"; [ "$G" = "$2" ] || { echo "REFUSING: $1 is not the registered file"; exit 1; }; }
echo "$(date +%H:%M) HotpotQA held-out read $MODE"
ok $Q/heldout_store_26Dec.py fda0cfcb9d4a; ok $Q/heldout_readout_26Dec.py c121a22e12ea
for F in run_labels4.py router_prompts.py router_prompts_objective.py; do [ -f "$H/$F" ] || { echo "REFUSING: $H/$F is missing"; exit 1; }; done
cp $Q/heldout_store_26Dec.py $H/

if [ "$MODE" = check ]; then
  for R in $ROUTERS; do
    if [ ! -f $B/${DIR[$R]}/manifest.json ]; then echo "  $R: no finished training at $B/${DIR[$R]} - would be SKIPPED"; continue; fi
    (cd $H && CUDA_VISIBLE_DEVICES= $PY heldout_store_26Dec.py $R dry 2>&1 | grep -E "^DRY|REFUSING|Traceback|Error" | cut -c1-420 | sed "s/^/  /")
  done
  echo "  stored held-out scores now:"; ls $B/test_scores | sed "s/^/    /"
  tmux has-session -t hotpotread 2>/dev/null && echo "WARNING: tmux session hotpotread already exists"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader; echo "$(date +%H:%M) check done"; exit 0; fi

for R in $ROUTERS; do
  if [ ! -f $B/${DIR[$R]}/manifest.json ]; then echo "$(date +%H:%M) $R: SKIPPED - no finished training at $B/${DIR[$R]}"; continue; fi
  OK=0; for i in $(seq 288); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); if [ "$FREE" -ge 10000 ]; then OK=1; break; fi; sleep 300; done
  if [ $OK = 0 ]; then echo "$(date +%H:%M) STOPPED - 10 GB of GPU memory not free within 24 hours"; exit 1; fi
  echo "$(date +%H:%M) $R: store start"
  (cd $H && $PY heldout_store_26Dec.py $R > $B/heldout_store_26Dec_$R.log 2>&1); E=$?
  grep -E "recipe |GATE|wrote|REFUSING|Traceback|AssertionError|assert |Error" $B/heldout_store_26Dec_$R.log | cut -c1-400 | sed "s/^/  /"
  echo "$(date +%H:%M) $R: store exit=$E"
done
echo "$(date +%H:%M) readout"
$PY $Q/heldout_readout_26Dec.py $H 2>&1 | grep -E "price factors|held-out test|FIXED|check|router tokens|TABLE|MEAN|Traceback|AssertionError|Error" | cut -c1-460
echo "$(date +%H:%M) HotpotQA held-out read finished"
