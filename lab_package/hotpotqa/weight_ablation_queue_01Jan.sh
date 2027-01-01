#!/bin/bash
# weight_ablation_queue_01Jan.sh (1 Jan 2027) - COST-WEIGHT ABLATION on 2Wiki and HotpotQA, validation only.
# Decisions of Jonathan, 1 Jan 2027: retrain with the corrected price list (08:10-08:15); over-budget penalty on the average
# cost (08:58-09:01); change the cost weight (09:16); weights per dataset chosen by an ablation on validation (09:20);
# the four recipes as before (09:32); weights 0.10 and between 0.30 and 0.50 (09:33).
# For each dataset (2Wiki first, then HotpotQA) and each cost weight (0.30, 0.50, 0.10), four trainings, seed 17:
#   1. SFT (label) + Reward, retrieval router     options: --lam W --charge-weak-attempts
#   2. SFT (label) + Reward, answering router     options: --lam W --charge-weak-attempts
#   3. SFT(Label) + GRPO(Reward), both routers    options: --lam W --charge-weak-attempts --average-budget  (3 epochs, SFT router prompt)
#   4. GRPO (Reward), both routers, fresh adapter options: --lam W --charge-weak-attempts --average-budget  (6 epochs, objective prompt)
# = 24 trainings (18 runs: trainings 1 and 2 together make one pair of routers). SFT (label) has no cost in its training
# and is not retrained. Every other setting is that of the Together AI price runs of 23 and 26 Dec.
# Token prices: Together AI (USD per million tokens). Corrected price list: the route strong retrieval -> strong answer
# costs 122.38 % of always strong (it was 100.0).
# A training whose folder already holds a finished training is SKIPPED, so the queue can be started again after a stop.
# SCORING REPORTED here: validation only. The held-out test is not touched; its reads follow by separate registered scripts.
#   bash lab_package/hotpotqa/weight_ablation_queue_01Jan.sh check   hashes, lab copies, files, route costs, planned folders (no GPU, no training)
#   bash lab_package/hotpotqa/weight_ablation_queue_01Jan.sh run     the trainings, one after the other (in tmux "weightablation")
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package
BH=/mnt/hdd/jonathan/runs/config_b; B2=/mnt/hdd/jonathan/runs/twowiki; TH=lab_package/hotpotqa/trainers; T2=lab_package/twowiki
P="--price-ret-weak 0.30 --price-ret-strong 1.20 --price-qa-weak 0.06 --price-qa-strong 0.88"
EXPECT='"WW": 22.38, "WS": 32.01, "SW": 112.75, "SS": 122.38'
WEIGHTS="0.30 0.50 0.10"
declare -A WANT=( [$TH/grpo_trainer_v19_budget.py]=24ef27534dbe [$TH/configb_reward_train_ret_price_v2.py]=dee5b775c6fa [$TH/configb_reward_train_qa_price_v2.py]=9c8368148a8a
                  [$T2/grpo_trainer_v19_2w_budget.py]=e99efcc2685a [$T2/grpo_trainer_v19_2w_budget_warm.py]=be8ac8cfacbf [$T2/configb_reward_train_ret_2w_price_v2.py]=1d109acef487 [$T2/configb_reward_train_qa_2w_price_v2.py]=3307fe5d6534 )
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date '+%d %b %Y %H:%M') cost-weight ablation $MODE | weights $WEIGHTS | $P | branch $(git branch --show-current) | commit $(git log --oneline | head -1 | cut -c1-7)"
for F in "${!WANT[@]}"; do
  GOT=$(sha256sum $F | cut -c1-12); echo "  $F sha $GOT (registered ${WANT[$F]})"
  if [ "$GOT" != "${WANT[$F]}" ]; then echo "REFUSING: $F is not the registered file"; exit 1; fi; done
for S in ret qa; do   # the trainers read the stored costs from these lab copies; they must be the repository files
  A=$(sha256sum $H/configb_reward_train_$S.py | cut -c1-12); R=$(sha256sum jonathan/lab_package/configb_reward_train_$S.py | cut -c1-12)
  echo "  configb_reward_train_$S.py: lab $A, repository $R"
  if [ "$A" != "$R" ]; then echo "REFUSING: the lab copy of configb_reward_train_$S.py differs from the repository copy"; exit 1; fi; done
for F in run_labels4.py router_prompts.py router_prompts_objective.py probe_ret_coverage.py lenient_match_agenttts.py; do
  if [ ! -f "$H/$F" ]; then echo "REFUSING: $H/$F is missing"; exit 1; fi; done
for F in $B2/sft_grid/tts_2wiki_trainval.json $B2/sft_grid/ret_labels/ret_labels.jsonl $B2/grpo_grid/tts_2wiki_trainval.json $B2/grpo_grid/ret_labels/ret_labels.jsonl \
         $B2/sft_2w_router5_ret/best_adapter/adapter_config.json $B2/sft_2w_router5_qa/best_adapter/adapter_config.json \
         $BH/sft_router5_ret/best_adapter/adapter_config.json $BH/sft_router5_qa/best_adapter/adapter_config.json $BH/ret_labels/ret_labels.jsonl; do
  if [ ! -f "$F" ]; then echo "REFUSING: $F is missing"; exit 1; fi; done
tag() { echo "w$(echo $1 | tr -d .)"; }          # 0.30 -> w030
NPLAN=0; NDONE=0
for DS in twowiki hotpotqa; do [ $DS = twowiki ] && B=$B2 || B=$BH
  for W in $WEIGHTS; do for R in reward_ret reward_qa sftgrpo grpo; do D=$B/ablation_$(tag $W)_${R}_s17
    if [ -e $D/manifest.json ]; then echo "  finished, will be skipped: $D"; NDONE=$((NDONE+1)); else echo "  planned: $D"; NPLAN=$((NPLAN+1)); fi; done; done; done
echo "  $NPLAN trainings planned, $NDONE already finished (24 in all)"
cp $TH/grpo_trainer_v19_budget.py $TH/configb_reward_train_ret_price_v2.py $TH/configb_reward_train_qa_price_v2.py \
   $T2/grpo_trainer_v19_2w_budget.py $T2/grpo_trainer_v19_2w_budget_warm.py $T2/configb_reward_train_ret_2w_price_v2.py $T2/configb_reward_train_qa_2w_price_v2.py $H/
cd $H

if [ "$MODE" = check ]; then
  for M in configb_reward_train_ret_price_v2 configb_reward_train_qa_price_v2 configb_reward_train_ret_2w_price_v2 configb_reward_train_qa_2w_price_v2; do
    for W in $WEIGHTS; do   # importing the trainer prints the route costs and the cost weight it would use; nothing is trained
      $PY -c "import sys; sys.argv=['x']+'$P --lam $W --charge-weak-attempts'.split(); import $M" 2>&1 | grep -E 'COST_BY_PRICE|Error|Traceback' | grep -o '"route_cost_pct_of_always_strong_by_price".*' | cut -c1-200 | sed "s/^/  [$M, weight $W] /"
    done; done
  for M in grpo_trainer_v19_budget grpo_trainer_v19_2w_budget grpo_trainer_v19_2w_budget_warm; do
    $PY $M.py --help 2>/dev/null | grep -c -E "charge-weak-attempts|average-budget" | sed "s/^/  [$M] new options found in --help (expect 2 or more): /"; done
  tmux has-session -t weightablation 2>/dev/null && echo "WARNING: tmux session weightablation already exists"
  tmux ls 2>/dev/null | sed 's/^/  tmux session: /'
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
  echo "$(date +%H:%M) check done: nothing was trained"; exit 0; fi

wait_gpu() { for i in $(seq 576); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 16000 ] && return 0; sleep 300; done; return 1; }
stop() { echo "$(date +%H:%M) STOPPED - $1"; exit 1; }
valline() { python3 -c "import json; m=json.load(open('$1/manifest.json')); print('  VALIDATION (not held-out):', json.dumps(m.get('final_fullval', {'expected reward': m.get('best_val_meanR_fullval', m.get('best_val_meanR'))}))[:420])"; }

for DS in twowiki hotpotqa; do
  if [ $DS = twowiki ]; then B=$B2; RET=configb_reward_train_ret_2w_price_v2.py; QA=configb_reward_train_qa_2w_price_v2.py
       WARMPY=grpo_trainer_v19_2w_budget_warm.py; WARMOPT="--warm sft"; WARMSAYS='warm_start=sft'; FRESHPY=grpo_trainer_v19_2w_budget.py
  else B=$BH; RET=configb_reward_train_ret_price_v2.py; QA=configb_reward_train_qa_price_v2.py
       WARMPY=grpo_trainer_v19_budget.py; WARMOPT=""; WARMSAYS='warm_start=SFT (label) adapters'; FRESHPY=grpo_trainer_v19_budget.py; fi
  for W in $WEIGHTS; do
    # ---- 1 and 2: SFT (label) + Reward, retrieval router then answering router
    for S in ret qa; do OUT=$B/ablation_$(tag $W)_reward_${S}_s17; [ $S = ret ] && TR=$RET || TR=$QA
      if [ -e $OUT/manifest.json ]; then echo "$(date +%H:%M) $DS weight $W, SFT (label) + Reward $S router: finished before, skipped"; continue; fi
      wait_gpu || stop "16 GB of GPU memory not free within 48 hours"
      echo "$(date +%H:%M) $DS weight $W, SFT (label) + Reward, $S router: training start"
      $PY $TR $P --lam $W --charge-weak-attempts --outdir $OUT > $OUT.log 2>&1
      echo "$(date +%H:%M) training exit=$?"
      WJ=$(python3 -c "print(float('$W'))")   # the weight as the trainer prints it (0.30 is printed 0.3)
      grep '"COST_BY_PRICE"' $OUT.log | grep "$EXPECT" | grep -q "\"cost_weight\": $WJ, \"charge_weak_attempts\": true" || stop "route costs or cost weight are not the registered ones ($OUT.log)"
      if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
      valline $OUT
    done
    # ---- 3: SFT(Label) + GRPO(Reward); 4: GRPO (Reward)
    for R in sftgrpo grpo; do OUT=$B/ablation_$(tag $W)_${R}_s17
      if [ $R = sftgrpo ]; then TR=$WARMPY; NAME="SFT(Label) + GRPO(Reward)"; OPT="$WARMOPT --epochs 3 --prompts standard"
      else TR=$FRESHPY; NAME="GRPO (Reward)"; OPT="--from-scratch --epochs 6 --prompts objective"; fi
      OPT="$OPT --lam $W --G 8 --seed 17 $P --charge-weak-attempts --average-budget"
      if [ -e $OUT/manifest.json ]; then echo "$(date +%H:%M) $DS weight $W, $NAME: finished before, skipped"; continue; fi
      wait_gpu || stop "16 GB of GPU memory not free within 48 hours"
      rm -rf ${OUT}_smoke; echo "$(date +%H:%M) $DS weight $W, $NAME: smoke start | $OPT"
      $PY $TR $OPT --smoke --outdir $OUT > ${OUT}_smoke.log 2>&1
      if ! grep -q '"FINAL": true' ${OUT}_smoke.log; then echo "$(date +%H:%M) STOPPED - SMOKE FAILED:"; tail -3 ${OUT}_smoke.log | cut -c1-300; exit 1; fi
      grep '"ROUTE_COSTS_USED"' ${OUT}_smoke.log | grep "$EXPECT" | grep -q '"charge_weak_attempts": true, "average_budget": true' || stop "the smoke did not use the corrected route costs with the average budget"
      if [ $R = sftgrpo ]; then grep -q "$WARMSAYS" ${OUT}_smoke.log || stop "the smoke did not start from the SFT (label) routers"
      else grep -q 'warm_start=FRESH' ${OUT}_smoke.log || stop "the smoke did not start from a fresh adapter"; fi
      rm -rf ${OUT}_smoke
      echo "$(date +%H:%M) smoke OK; training start"
      $PY $TR $OPT --outdir $OUT > $OUT.log 2>&1
      echo "$(date +%H:%M) training exit=$?"
      if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
      python3 -c "import json; m=json.load(open('$OUT/manifest.json')); assert abs(m['lambda'] - $W) < 1e-9 and m['charge_weak_attempts'] and m['average_budget'], 'manifest settings'; print('  settings in the manifest: cost weight', m['lambda'], '| route costs used', m['route_cost_pct_of_always_strong_used'], '| steps over budget', m['over_budget_steps'], 'of', m['steps'])" || stop "the manifest does not hold the registered settings"
      valline $OUT
    done
  done
  echo "$(date +%H:%M) $DS: all weights finished"
done
echo "$(date '+%d %b %Y %H:%M') cost-weight ablation finished"
