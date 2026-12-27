#!/bin/bash
# twowiki_heldout_27Dec.sh (27 Dec 2026) - 2Wiki: the HELD-OUT TEST read (test600) of the routers not yet read, then the
# read-only readout of every 2Wiki router as accuracy @ token price cost / FLOP cost (both with router, 0.5 threshold).
# It trains nothing. For each router: the store (GPU, about 5 minutes: the gate on the 400 validation questions, then the
# router's probabilities for the 600 held-out questions; no answer is read; it refuses a second run for the same router).
# Routers, in this order:
#   grpo_together_s17, _s18, _s19   GRPO (Reward), fresh adapter, trained with the Together AI prices (26 Dec)
#   reward_together_s17             SFT (label) + Reward, trained with the Together AI prices (26 Dec)
#   grpo_warm_together_s17          SFT(Label) + GRPO(Reward), trained with the Together AI prices (26 Dec)
#   grpo_flop_s18, grpo_flop_s19    GRPO (Reward), fresh adapter, trained with the FLOP cost (10 Nov; seed 17 was read 10 Nov)
# A router whose training folder does not exist is skipped and named. This file is hotpotqa/heldout_together_26Dec.sh
# (sha 90f0eba9cba3) with the 2Wiki scripts, folders and router names in place of the HotpotQA ones.
#   bash lab_package/twowiki/twowiki_heldout_27Dec.sh check   hashes, a dry run of every store (no GPU, nothing written)
#   bash lab_package/twowiki/twowiki_heldout_27Dec.sh run     the stores one after the other, then the readout (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; B=/mnt/hdd/jonathan/runs/twowiki; Q=lab_package/twowiki
ROUTERS="grpo_together_s17 grpo_together_s18 grpo_together_s19 reward_together_s17 grpo_warm_together_s17 grpo_flop_s18 grpo_flop_s19"
declare -A DIR=( [grpo_together_s17]=grpo_2w_a1_fresh_ep6_objective_together_s17 [grpo_together_s18]=grpo_2w_a1_fresh_ep6_objective_together_s18
  [grpo_together_s19]=grpo_2w_a1_fresh_ep6_objective_together_s19 [reward_together_s17]=reward_2w_qa_together_s17
  [grpo_warm_together_s17]=grpo_2w_warm_sft_ep3_standard_together_s17 [grpo_flop_s18]=grpo_2w_a1_fresh_ep6_objective_s18 [grpo_flop_s19]=grpo_2w_a1_fresh_ep6_objective_s19 )
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
ok() { G=$(sha256sum $1 | cut -c1-12); echo "  $1 sha $G (registered $2)"; [ "$G" = "$2" ] || { echo "REFUSING: $1 is not the registered file"; exit 1; }; }
echo "$(date +%H:%M) 2Wiki held-out read $MODE"
ok $Q/twowiki_heldout_store_27Dec.py f9760e1fcdd0; ok $Q/twowiki_heldout_readout_27Dec.py 26076d0ecb12
for F in run_labels4.py router_prompts.py router_prompts_objective.py; do [ -f "$H/$F" ] || { echo "REFUSING: $H/$F is missing"; exit 1; }; done
for F in labels6000_merged/test600/tts_test_2wiki_adapted.json labels6000_merged/test600/scores_cells_per_instance.csv grpo_grid/tts_2wiki_trainval.json grpo_grid/ret_labels/ret_labels.jsonl; do
  [ -f "$B/$F" ] || { echo "REFUSING: $B/$F is missing"; exit 1; }; done

if [ "$MODE" = check ]; then
  for R in $ROUTERS; do
    if [ ! -f $B/${DIR[$R]}/manifest.json ]; then echo "  $R: no finished training at $B/${DIR[$R]} - would be SKIPPED"; continue; fi
    CUDA_VISIBLE_DEVICES= $PY $Q/twowiki_heldout_store_27Dec.py $R dry 2>&1 | grep -E "^DRY|REFUSING|Traceback|Error" | cut -c1-460 | sed "s/^/  /"
  done
  echo "  held-out scores stored in November (for the rows trained with the FLOP cost):"
  for D in grpo_2w_fresh_test600 sft_2w_pair/test600 reward_2w_pair/test600 grpo_2w_warm_sft_ep3_standard/test600; do
    [ -f $B/$D/ret_scores.jsonl ] && echo "    $D: $(wc -l < $B/$D/ret_scores.jsonl) and $(wc -l < $B/$D/qa_scores.jsonl) rows" || echo "    $D: MISSING"; done
  [ -e $B/test600_scores_27Dec ] && { echo "  new score folder exists:"; ls $B/test600_scores_27Dec | sed "s/^/    /"; } || echo "  new score folder: not existing yet"
  tmux has-session -t twowikiread 2>/dev/null && echo "WARNING: tmux session twowikiread already exists"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader; echo "$(date +%H:%M) check done"; exit 0; fi

for R in $ROUTERS; do
  if [ ! -f $B/${DIR[$R]}/manifest.json ]; then echo "$(date +%H:%M) $R: SKIPPED - no finished training at $B/${DIR[$R]}"; continue; fi
  OK=0; for i in $(seq 288); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); if [ "$FREE" -ge 10000 ]; then OK=1; break; fi; sleep 300; done
  if [ $OK = 0 ]; then echo "$(date +%H:%M) STOPPED - 10 GB of GPU memory not free within 24 hours"; exit 1; fi
  echo "$(date +%H:%M) $R: store start"
  $PY $Q/twowiki_heldout_store_27Dec.py $R > $B/heldout_store_27Dec_$R.log 2>&1; E=$?
  grep -E "^router |GATE|wrote|REFUSING|Traceback|AssertionError|assert |Error" $B/heldout_store_27Dec_$R.log | cut -c1-400 | sed "s/^/  /"
  echo "$(date +%H:%M) $R: store exit=$E"
done
echo "$(date +%H:%M) readout"
$PY $Q/twowiki_heldout_readout_27Dec.py 2>&1 | grep -E "price factors|router tokens|===|FIXED|TABLE|MEAN|Traceback|AssertionError|Error" | cut -c1-460
echo "$(date +%H:%M) 2Wiki held-out read finished"
