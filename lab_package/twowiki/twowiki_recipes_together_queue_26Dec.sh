#!/bin/bash
# twowiki_recipes_together_queue_26Dec.sh (26 Dec 2026) - 2Wiki, the TWO label-started recipes retrained with the cost by PRICE
# per token in the reward at the TOGETHER AI prices, so that 2Wiki has the same rows as HotpotQA (Jonathan, 26 Dec 08:13:
# "Let's do A"). The third recipe, GRPO (Reward), is in twowiki_together_queue_23Dec.sh (seeds 17 to 19, running).
# THREE trainings, one after the other, seed 17, as on HotpotQA (recipes_together_queue_23Dec.sh):
#   1. SFT (label) + Reward, retrieval router   (configb_reward_train_ret_2w_price.py; starts from the 2Wiki SFT (label) router)
#   2. SFT (label) + Reward, answering router   (configb_reward_train_qa_2w_price.py;  starts from the 2Wiki SFT (label) router)
#   3. SFT(Label) + GRPO(Reward), both routers  (grpo_trainer_v18_2w_price_warm.py --warm sft; 3 epochs, SFT router prompt)
# Settings are those of the 2Wiki runs of 11 and 12 Nov (reward_2w_ret, reward_2w_qa, grpo_2w_warm_sft_ep3_standard); the
# only difference is the cost in the reward: token price in place of model size.
# The three trainer files are NEW FILES made by a three-way merge of files that have already run:
#   reward trainers = the HotpotQA price trainers (18 Dec) + the lines marked # 2W of the 2Wiki trainers (11 Nov);
#   GRPO trainer    = grpo_trainer_v18_2w_price.py (23 Dec) + the lines marked # WARM of grpo_trainer_v15_2w_warm.py (12 Nov).
# They start when the tmux session "twowikitogether" (GRPO (Reward), seeds 17 to 19) has ended.
# ROUTING LEVEL: stage-level. SCORING IN TRAINING: token F1 minus 0.10 x route cost / always-strong cost, cost by price
# (GRPO: also the over-budget term). SCORING REPORTED: validation only here; the held-out reads on test600 follow, once per
# router, by separate registered scripts.
#   bash lab_package/twowiki/twowiki_recipes_together_queue_26Dec.sh check   hashes, lab copies, files, route costs, compared runs (no GPU)
#   bash lab_package/twowiki/twowiki_recipes_together_queue_26Dec.sh run     wait, then the three trainings (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; B=/mnt/hdd/jonathan/runs/twowiki; T=lab_package/twowiki
P="--price-ret-weak 0.30 --price-ret-strong 1.20 --price-qa-weak 0.06 --price-qa-strong 0.88"
EXPECT='"WW": 22.38, "WS": 32.01, "SW": 112.75, "SS": 100.0'
declare -A WANT=( [configb_reward_train_ret_2w_price.py]=57676138ba26 [configb_reward_train_qa_2w_price.py]=ae4f8973414a [grpo_trainer_v18_2w_price_warm.py]=30fbf9a44cb2 )
GW=grpo_2w_warm_sft_ep3_standard_together_s17
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
echo "$(date +%H:%M) 2Wiki recipes with Together AI prices $MODE | $P"
for F in "${!WANT[@]}"; do
  GOT=$(sha256sum $T/$F | cut -c1-12); echo "  $F sha $GOT (registered ${WANT[$F]})"
  if [ "$GOT" != "${WANT[$F]}" ]; then echo "REFUSING: $F is not the registered file"; exit 1; fi; done
for S in ret qa; do   # the merges used the repository copies of the HotpotQA trainers; the lab copies must be the same files
  A=$(sha256sum $H/configb_reward_train_$S.py | cut -c1-12); R=$(sha256sum jonathan/lab_package/configb_reward_train_$S.py | cut -c1-12)
  echo "  configb_reward_train_$S.py: lab $A, repository $R"
  if [ "$A" != "$R" ]; then echo "REFUSING: the lab copy of configb_reward_train_$S.py differs from the repository copy"; exit 1; fi; done
for F in run_labels4.py router_prompts.py router_prompts_objective.py probe_ret_coverage.py lenient_match_agenttts.py; do
  if [ ! -f "$H/$F" ]; then echo "REFUSING: $H/$F is missing"; exit 1; fi; done
for F in sft_grid/tts_2wiki_trainval.json sft_grid/ret_labels/ret_labels.jsonl grpo_grid/tts_2wiki_trainval.json grpo_grid/ret_labels/ret_labels.jsonl sft_2w_router5_ret/best_adapter/adapter_config.json sft_2w_router5_qa/best_adapter/adapter_config.json; do
  if [ ! -f "$B/$F" ]; then echo "REFUSING: $B/$F is missing"; exit 1; fi; done
for D in reward_2w_ret_together_s17 reward_2w_qa_together_s17 $GW; do
  if [ -e $B/$D/manifest.json ]; then echo "REFUSING: $B/$D holds a finished training"; exit 1; fi; echo "  planned: $B/$D"; done
cp $T/configb_reward_train_ret_2w_price.py $T/configb_reward_train_qa_2w_price.py $T/grpo_trainer_v18_2w_price_warm.py $H/
cd $H

if [ "$MODE" = check ]; then
  for S in ret qa; do
    $PY -c "import sys; sys.argv=['x']+'$P'.split(); import configb_reward_train_${S}_2w_price" 2>&1 | grep -E 'COST_BY_PRICE|Error|Traceback' | cut -c1-600 | sed "s/^/  [$S] /"
  done
  python3 - <<'PYEOF'
import json
B = "/mnt/hdd/jonathan/runs/twowiki"
for d, keys in (("reward_2w_ret", ("warm_start", "lr", "epochs", "seed", "lambda", "beta", "c_ss", "best_val_meanR_fullval")),
                ("reward_2w_qa", ("warm_start", "lr", "epochs", "seed", "lambda", "c_ss")),
                ("grpo_2w_warm_sft_ep3_standard", ("version", "warm_start", "lr", "epochs", "prompts", "seed", "lambda", "beta", "G", "c_ss", "kill_baseline"))):
    try:
        m = json.load(open(f"{B}/{d}/manifest.json")); print(f"  compared run {d}:", {k: m.get(k, "(not in manifest)") for k in keys})
    except Exception as e:
        print(f"  compared run {d}: manifest not read ({e})")
PYEOF
  tmux has-session -t twowikitogether 2>/dev/null && echo "2Wiki GRPO (Reward) runs: still running (these trainings would wait)" || echo "2Wiki GRPO (Reward) runs: session ended"
  tmux has-session -t twowikirecipes 2>/dev/null && echo "WARNING: tmux session twowikirecipes already exists"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
  echo "$(date +%H:%M) check done"; exit 0; fi

for i in $(seq 864); do tmux has-session -t twowikitogether 2>/dev/null || break; sleep 300; done
if tmux has-session -t twowikitogether 2>/dev/null; then echo "$(date +%H:%M) STOPPED - the 2Wiki GRPO (Reward) runs are still running after 72 hours"; exit 1; fi
echo "$(date +%H:%M) the 2Wiki GRPO (Reward) runs have ended"
wait_gpu() { for i in $(seq 576); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); [ "$FREE" -ge 16000 ] && return 0; sleep 300; done; return 1; }
for S in ret qa; do
  OUT=$B/reward_2w_${S}_together_s17
  if ! wait_gpu; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 48 hours"; exit 1; fi
  echo "$(date +%H:%M) SFT (label) + Reward, $S router: training start"
  $PY configb_reward_train_${S}_2w_price.py $P --outdir $OUT > $OUT.log 2>&1
  echo "$(date +%H:%M) training exit=$?"
  grep '"COST_BY_PRICE"' $OUT.log | grep -q "$EXPECT" || { echo "$(date +%H:%M) STOPPED - route costs by price are not the registered ones"; exit 1; }
  if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
  python3 -c "import json; m=json.load(open('$OUT/manifest.json')); print('  VALIDATION (not held-out): expected reward', m.get('best_val_meanR_fullval', m.get('best_val_meanR')), '| agreement with labels (AUC)', m.get('fullval_auc_vs_labels', m.get('fullval_auc')))"
done
OUT=$B/$GW; OPT="--warm sft --epochs 3 --prompts standard --lam 0.10 --G 8 --seed 17 $P"
if ! wait_gpu; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 48 hours"; exit 1; fi
rm -rf ${OUT}_smoke; echo "$(date +%H:%M) SFT(Label) + GRPO(Reward): smoke start | $OPT"
$PY grpo_trainer_v18_2w_price_warm.py $OPT --smoke --outdir $OUT > ${OUT}_smoke.log 2>&1
if ! grep -q '"FINAL": true' ${OUT}_smoke.log; then echo "$(date +%H:%M) STOPPED - SMOKE FAILED:"; tail -3 ${OUT}_smoke.log | cut -c1-300; exit 1; fi
if ! grep '"COST_BY_PRICE"' ${OUT}_smoke.log | grep -q "$EXPECT"; then echo "$(date +%H:%M) STOPPED - route costs by price are not the registered ones"; exit 1; fi
grep -q 'warm_start=sft' ${OUT}_smoke.log || { echo "$(date +%H:%M) STOPPED - the smoke did not start from the 2Wiki SFT (label) routers"; exit 1; }
rm -rf ${OUT}_smoke
echo "$(date +%H:%M) smoke OK; training start"
$PY grpo_trainer_v18_2w_price_warm.py $OPT --outdir $OUT > $OUT.log 2>&1
echo "$(date +%H:%M) training exit=$?"
if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
python3 -c "import json; m=json.load(open('$OUT/manifest.json')); print('  VALIDATION (not held-out):', json.dumps(m['final_fullval'])[:400])"
echo "$(date +%H:%M) 2Wiki recipes with Together AI prices finished"
