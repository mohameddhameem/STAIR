#!/bin/bash
# recipes_together_queue_23Dec.sh (23 Dec 2026) - HotpotQA, the TWO label-started recipes retrained with the cost by PRICE per
# token in the reward at the TOGETHER AI prices, so that the ablation over training recipes has a price-trained row for each
# (Jonathan, 23 Dec 21:20: "we should do all threes in terms of ablation study with different training recipes"). The third
# recipe, GRPO (Reward), is in grpo_together_queue_23Dec.sh. THREE trainings, one after the other, seed 17:
#   1. SFT (label) + Reward, retrieval router   (configb_reward_train_ret_price.py; starts from the SFT (label) router)
#   2. SFT (label) + Reward, answering router   (configb_reward_train_qa_price.py;  starts from the SFT (label) router)
#   3. SFT(Label) + GRPO(Reward), both routers  (grpo_trainer_v18_price.py; starts from the SFT (label) routers, 3 epochs,
#      SFT router prompt)
# They start when the tmux session "hotpottogether" (GRPO (Reward), seeds 17 to 19) has ended.
# This file is recipes_price_queue_18Dec.sh (sha 08ab7cfe0715) with FIVE changes and nothing else:
#   1. the four prices: retrieval 0.30 / 1.20, answering 0.06 / 0.88 (18 Dec, Fireworks: 0.20 / 0.90 / 0.10 / 0.90);
#   2. the route costs each training must print: 22.38 / 32.01 / 112.75 / 100 (18 Dec: 19.74 / 32.42 / 107.05 / 100);
#   3. the run names: "..._together_s17" in place of "..._price_s17", so the 18 Dec runs are not touched;
#   4. a wait for the session "hotpottogether" (up to 72 hours) before the first training, and the GPU wait lengthened from
#      12 to 48 hours;
#   5. the words of the status lines and the name of its own session ("recipestogether").
# The three trainer files are UNCHANGED (same hashes as on 18 Dec); they take the four prices as options.
# ROUTING LEVEL: stage-level. SCORING IN TRAINING: token F1 minus 0.10 x route cost / always-strong cost, cost by price
# (GRPO: also the over-budget term). SCORING REPORTED: validation only here; held-out reads follow, once per router, by
# separate registered scripts.
#   bash lab_package/hotpotqa/recipes_together_queue_23Dec.sh check   hashes, lab copies, route costs, settings of the compared runs (no GPU)
#   bash lab_package/hotpotqa/recipes_together_queue_23Dec.sh run     wait, then the three trainings (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; B=/mnt/hdd/jonathan/runs/config_b; T=lab_package/hotpotqa/trainers
P="--price-ret-weak 0.30 --price-ret-strong 1.20 --price-qa-weak 0.06 --price-qa-strong 0.88"
EXPECT='"WW": 22.38, "WS": 32.01, "SW": 112.75, "SS": 100.0'
declare -A WANT=( [configb_reward_train_ret_price.py]=2e85b7662f2f [configb_reward_train_qa_price.py]=e9c2bab71c2e [grpo_trainer_v18_price.py]=d048e94661d8 )
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) recipes with Together AI prices $MODE | $P"
for F in "${!WANT[@]}"; do
  GOT=$(sha256sum $T/$F | cut -c1-12); echo "  $F sha $GOT (registered ${WANT[$F]})"
  if [ "$GOT" != "${WANT[$F]}" ]; then echo "REFUSING: $F is not the registered file"; exit 1; fi; done
for S in ret qa; do   # the price trainers were made from the repository copies; the lab copies that trained the compared runs must be the same files
  A=$(sha256sum $H/configb_reward_train_$S.py | cut -c1-12); R=$(sha256sum jonathan/lab_package/configb_reward_train_$S.py | cut -c1-12)
  echo "  configb_reward_train_$S.py: lab $A, repository $R"
  if [ "$A" != "$R" ]; then echo "REFUSING: the lab copy of configb_reward_train_$S.py differs from the repository copy"; exit 1; fi; done
for D in reward_train_ret_together_s17 reward_train_qa_together_s17 grpo_ret_qa_a1_together_s17; do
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
  tmux has-session -t hotpottogether 2>/dev/null && echo "HotpotQA GRPO (Reward) runs: still running (these trainings would wait)" || echo "HotpotQA GRPO (Reward) runs: session ended"
  tmux has-session -t recipestogether 2>/dev/null && echo "WARNING: tmux session recipestogether already exists"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
  echo "$(date +%H:%M) check done"; exit 0; fi

for i in $(seq 864); do tmux has-session -t hotpottogether 2>/dev/null || break; sleep 300; done
if tmux has-session -t hotpottogether 2>/dev/null; then echo "$(date +%H:%M) STOPPED - the GRPO (Reward) runs are still running after 72 hours"; exit 1; fi
echo "$(date +%H:%M) the GRPO (Reward) runs have ended"
wait_gpu() { for i in $(seq 576); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 16000 ] && return 0; sleep 300; done; return 1; }
for S in ret qa; do
  OUT=$B/reward_train_${S}_together_s17
  if ! wait_gpu; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 48 hours"; exit 1; fi
  echo "$(date +%H:%M) SFT (label) + Reward, $S router: training start"
  $PY configb_reward_train_${S}_price.py $P --outdir $OUT > $OUT.log 2>&1
  echo "$(date +%H:%M) training exit=$?"
  grep '"COST_BY_PRICE"' $OUT.log | grep -q "$EXPECT" || { echo "$(date +%H:%M) STOPPED - route costs by price are not the registered ones"; exit 1; }
  if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
  python3 -c "import json; m=json.load(open('$OUT/manifest.json')); print('  VALIDATION (not held-out): expected reward', m.get('best_val_meanR_fullval', m.get('best_val_meanR')), '| agreement with labels (AUC)', m.get('fullval_auc_vs_labels', m.get('fullval_auc')))"
done
OUT=$B/grpo_ret_qa_a1_together_s17; OPT="--epochs 3 --prompts standard --lam 0.10 --G 8 --seed 17 $P"
if ! wait_gpu; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 48 hours"; exit 1; fi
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
echo "$(date +%H:%M) recipes with Together AI prices finished"
