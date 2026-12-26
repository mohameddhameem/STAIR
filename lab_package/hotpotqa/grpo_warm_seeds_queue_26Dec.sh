#!/bin/bash
# grpo_warm_seeds_queue_26Dec.sh (26 Dec 2026) - HotpotQA, SFT(Label) + GRPO(Reward) with the Together AI prices,
# SEEDS 18 AND 19, so that this recipe has three seeds like GRPO (Reward) (seed 17 was trained on 25 Dec and read today).
# TWO trainings, one after the other, validation only. They start when the tmux session "twowikirecipes" has ended.
# This file is the third training of recipes_together_queue_23Dec.sh (sha 16f6a3eb48ea) with THREE changes and nothing else:
#   1. the seed: 18, then 19 (23 Dec: 17), and the run names "grpo_ret_qa_a1_together_s<seed>";
#   2. the session it waits for ("twowikirecipes"; 23 Dec: "hotpottogether");
#   3. the words of the status lines.
# Trainer v1.8 (sha d048e94661d8) UNCHANGED. Settings as seed 17: starts from the SFT (label) routers, --epochs 3,
#   SFT router prompt (--prompts standard), --lam 0.10, --G 8, the four Together AI prices.
# NOTE: both seeds start from the SAME SFT (label) routers as seed 17; the seed changes the GRPO (Reward) stage only.
# ROUTING LEVEL: stage-level. SCORING IN TRAINING: token F1 minus the over-budget term minus 0.10 x route cost /
#   always-strong cost, cost by price. SCORING REPORTED: validation only here; held-out reads follow by registered scripts.
#   bash lab_package/hotpotqa/grpo_warm_seeds_queue_26Dec.sh check   hash, helper modules, run folders, sessions (no GPU)
#   bash lab_package/hotpotqa/grpo_warm_seeds_queue_26Dec.sh run     wait, then for each seed: smoke, checks, training (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; B=/mnt/hdd/jonathan/runs/config_b
SRC=lab_package/hotpotqa/trainers/grpo_trainer_v18_price.py; WANT=d048e94661d8
P="--price-ret-weak 0.30 --price-ret-strong 1.20 --price-qa-weak 0.06 --price-qa-strong 0.88"
EXPECT='"WW": 22.38, "WS": 32.01, "SW": 112.75, "SS": 100.0'
SEEDS="18 19"
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
GOT=$(sha256sum $SRC | cut -c1-12); echo "$(date +%H:%M) HotpotQA SFT(Label) + GRPO(Reward), seeds $SEEDS, $MODE | $P | trainer sha $GOT (registered $WANT)"
if [ "$GOT" != "$WANT" ]; then echo "REFUSING: trainer is not the registered file"; exit 1; fi
for F in run_labels4.py router_prompts.py probe_ret_coverage.py configb_reward_train_ret.py lenient_match_agenttts.py; do
  if [ ! -f "$H/$F" ]; then echo "REFUSING: $H/$F is missing"; exit 1; fi; done
for S in $SEEDS; do OUT=$B/grpo_ret_qa_a1_together_s$S
  if [ -e $OUT ]; then echo "REFUSING: run folder exists: $OUT"; exit 1; fi; echo "  planned: $OUT"; done
if [ "$MODE" = check ]; then
  python3 -c "import json; m=json.load(open('$B/grpo_ret_qa_a1_together_s17/manifest.json')); print('  seed 17 run:', {k: m.get(k) for k in ('version','warm_start','epochs','prompts','seed','lambda','G')}, '| factors', m['cost_by_price']['factors'])" | cut -c1-600
  tmux has-session -t twowikirecipes 2>/dev/null && echo "2Wiki recipes: still running (these trainings would wait)" || echo "2Wiki recipes: session ended"
  tmux has-session -t hotpotwarmseeds 2>/dev/null && echo "WARNING: tmux session hotpotwarmseeds already exists"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader; echo "$(date +%H:%M) check done"; exit 0; fi

for i in $(seq 576); do tmux has-session -t twowikirecipes 2>/dev/null || break; sleep 300; done
if tmux has-session -t twowikirecipes 2>/dev/null; then echo "$(date +%H:%M) STOPPED - the 2Wiki recipes are still running after 48 hours"; exit 1; fi
echo "$(date +%H:%M) the 2Wiki recipes have ended"
cp $SRC "$H/grpo_trainer_v18_price.py"; cd "$H"
for S in $SEEDS; do OUT=$B/grpo_ret_qa_a1_together_s$S; OPT="--epochs 3 --prompts standard --lam 0.10 --G 8 --seed $S $P"
  OK=0; for i in $(seq 576); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); if [ "$FREE" -ge 16000 ]; then OK=1; break; fi; sleep 300; done
  if [ $OK = 0 ]; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 48 hours"; exit 1; fi
  rm -rf ${OUT}_smoke; echo "$(date +%H:%M) seed $S: smoke start | $OPT"
  $PY grpo_trainer_v18_price.py $OPT --smoke --outdir $OUT > ${OUT}_smoke.log 2>&1
  if ! grep -q '"FINAL": true' ${OUT}_smoke.log; then echo "$(date +%H:%M) STOPPED - SMOKE FAILED:"; tail -3 ${OUT}_smoke.log | cut -c1-300; exit 1; fi
  if ! grep '"COST_BY_PRICE"' ${OUT}_smoke.log | grep -q "$EXPECT"; then echo "$(date +%H:%M) STOPPED - route costs by price are not the registered ones"; exit 1; fi
  grep -q 'warm_start=SFT (label) adapters' ${OUT}_smoke.log || { echo "$(date +%H:%M) STOPPED - the smoke did not start from the SFT (label) routers"; exit 1; }
  rm -rf ${OUT}_smoke; echo "$(date +%H:%M) seed $S: smoke OK; training start"
  $PY grpo_trainer_v18_price.py $OPT --outdir $OUT > $OUT.log 2>&1
  echo "$(date +%H:%M) seed $S: training exit=$?"
  if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
  python3 -c "import json; m=json.load(open('$OUT/manifest.json')); print('  VALIDATION (not held-out):', json.dumps(m['final_fullval'])[:400], '| seed', m.get('seed'))"
done
echo "$(date +%H:%M) HotpotQA SFT(Label) + GRPO(Reward) seeds 18 and 19 finished"
