#!/bin/bash
# recipes_price_queue_18Dec.sh (18 Dec 2026) - THREE trainings with the cost by PRICE per token in the reward, so that the
# HotpotQA recipe table has both trainings for every recipe with a reward (Jonathan, 18 Dec 12:24: "Let's run experiments
# with price"). One after the other, seed 17:
#   1. SFT (label) + Reward, retrieval router   (configb_reward_train_ret_price.py; starts from the SFT (label) router)
#   2. SFT (label) + Reward, answering router   (configb_reward_train_qa_price.py;  starts from the SFT (label) router)
#   3. SFT(Label) + GRPO(Reward), both routers  (grpo_trainer_v18_price.py; starts from the SFT (label) routers, 3 epochs,
#      SFT router prompt, G 8, lambda 0.10 - the settings of the run trained with the FLOP cost on 21 Oct)
# ROUTING LEVEL: stage-level. SCORING IN TRAINING: token F1 minus 0.10 x route cost / always-strong cost, cost by price
#   (training currency; run 3 also has the over-budget term). SCORING REPORTED: validation only in these runs; the held-out
#   test is read afterwards, once per trained router, by separate registered scripts.
# The ONLY difference from the runs trained with the FLOP cost is the price: Fireworks rates by model size, retrieval
#   Qwen2.5-7B 0.20 / Qwen2.5-72B 0.90, answering Llama-3.2-3B 0.10 / Llama-3.1-70B 0.90 USD per million tokens.
#   bash lab_package/hotpotqa/recipes_price_queue_18Dec.sh check   hashes, lab copies, route costs, settings of the compared runs (no GPU)
#   bash lab_package/hotpotqa/recipes_price_queue_18Dec.sh run     the three trainings (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; B=/mnt/hdd/jonathan/runs/config_b; T=lab_package/hotpotqa/trainers
P="--price-ret-weak 0.20 --price-ret-strong 0.90 --price-qa-weak 0.10 --price-qa-strong 0.90"
EXPECT='"WW": 19.74, "WS": 32.42, "SW": 107.05, "SS": 100.0'
declare -A WANT=( [configb_reward_train_ret_price.py]=2e85b7662f2f [configb_reward_train_qa_price.py]=e9c2bab71c2e [grpo_trainer_v18_price.py]=d048e94661d8 )
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) recipes with price $MODE | $P"
for F in "${!WANT[@]}"; do
  GOT=$(sha256sum $T/$F | cut -c1-12); echo "  $F sha $GOT (registered ${WANT[$F]})"
  if [ "$GOT" != "${WANT[$F]}" ]; then echo "REFUSING: $F is not the registered file"; exit 1; fi; done
for S in ret qa; do   # the price trainers were made from the repository copies; the lab copies that trained the compared runs must be the same files
  A=$(sha256sum $H/configb_reward_train_$S.py | cut -c1-12); R=$(sha256sum jonathan/lab_package/configb_reward_train_$S.py | cut -c1-12)
  echo "  configb_reward_train_$S.py: lab $A, repository $R"
  if [ "$A" != "$R" ]; then echo "REFUSING: the lab copy of configb_reward_train_$S.py differs from the repository copy"; exit 1; fi; done
for D in reward_train_ret_price_s17 reward_train_qa_price_s17 grpo_ret_qa_a1_price_s17; do
  if [ -e $B/$D/manifest.json ]; then echo "REFUSING: $B/$D holds a finished training"; exit 1; fi; done
cp $T/configb_reward_train_ret_price.py $T/configb_reward_train_qa_price.py $T/grpo_trainer_v18_price.py $H/
cd $H

if [ "$MODE" = check ]; then
  for S in ret qa; do
    $PY -c "import sys; sys.argv=['x']+'$P'.split(); import configb_reward_train_${S}_price" 2>&1 | grep -E 'COST_BY_PRICE|Error|Traceback' | cut -c1-600 | sed "s/^/  [$S] /"
  done
  python3 - <<'PYEOF'
import json
B = "/mnt/hdd/jonathan/runs/config_b"
for d, keys in (("reward_train_ret", ("warm_start", "lr", "epochs", "seed", "lambda", "beta", "c_ss", "best_val_meanR_fullval")),
                ("reward_train_qa", ("warm_start", "lr", "epochs", "seed", "lambda", "c_ss")),
                ("grpo_ret_qa_a1", ("version", "warm_start", "lr", "epochs", "prompts", "seed", "lambda", "beta", "G", "c_ss", "kill_baseline"))):
    m = json.load(open(f"{B}/{d}/manifest.json")); print(f"  compared run {d}:", {k: m.get(k, "(not in manifest)") for k in keys})
PYEOF
  tmux has-session -t recipesprice 2>/dev/null && echo "WARNING: tmux session recipesprice already exists"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
  echo "$(date +%H:%M) check done"; exit 0; fi

wait_gpu() { for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 16000 ] && return 0; sleep 300; done; return 1; }
for S in ret qa; do
  OUT=$B/reward_train_${S}_price_s17
  if ! wait_gpu; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 12 hours"; exit 1; fi
  echo "$(date +%H:%M) SFT (label) + Reward, $S router: training start"
  $PY configb_reward_train_${S}_price.py $P --outdir $OUT > $OUT.log 2>&1
  echo "$(date +%H:%M) training exit=$?"
  grep '"COST_BY_PRICE"' $OUT.log | grep -q "$EXPECT" || { echo "$(date +%H:%M) STOPPED - route costs by price are not the registered ones"; exit 1; }
  if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
  python3 -c "import json; m=json.load(open('$OUT/manifest.json')); print('  VALIDATION (not held-out): expected reward', m.get('best_val_meanR_fullval', m.get('best_val_meanR')), '| agreement with labels (AUC)', m.get('fullval_auc_vs_labels', m.get('fullval_auc')))"
done
OUT=$B/grpo_ret_qa_a1_price_s17; OPT="--epochs 3 --prompts standard --lam 0.10 --G 8 --seed 17 $P"
if ! wait_gpu; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 12 hours"; exit 1; fi
rm -rf ${OUT}_smoke; echo "$(date +%H:%M) SFT(Label) + GRPO(Reward): smoke start | $OPT"
$PY grpo_trainer_v18_price.py $OPT --smoke --outdir $OUT > ${OUT}_smoke.log 2>&1
if ! grep -q '"FINAL": true' ${OUT}_smoke.log; then echo "$(date +%H:%M) STOPPED - SMOKE FAILED:"; tail -3 ${OUT}_smoke.log | cut -c1-300; exit 1; fi
if ! grep '"COST_BY_PRICE"' ${OUT}_smoke.log | grep -q "$EXPECT"; then echo "$(date +%H:%M) STOPPED - route costs by price are not the registered ones"; exit 1; fi
grep -q 'warm_start=SFT (label) adapters' ${OUT}_smoke.log || { echo "$(date +%H:%M) STOPPED - the smoke did not start from the SFT (label) routers"; exit 1; }
rm -rf ${OUT}_smoke
echo "$(date +%H:%M) smoke OK; training start"
$PY grpo_trainer_v18_price.py $OPT --outdir $OUT > $OUT.log 2>&1
echo "$(date +%H:%M) training exit=$?"
if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
python3 -c "import json; m=json.load(open('$OUT/manifest.json')); print('  VALIDATION (not held-out):', json.dumps(m['final_fullval'])[:400])"
echo "$(date +%H:%M) recipes with price finished"
