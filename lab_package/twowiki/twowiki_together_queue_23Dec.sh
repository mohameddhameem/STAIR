#!/bin/bash
# twowiki_together_queue_23Dec.sh (23 Dec 2026) - 2Wiki, GRPO (Reward), trained with the cost by PRICE per token in the reward at
# the TOGETHER AI prices (Jonathan, 23 Dec 21:15: "training the routers first and then testing for all datasets"). Same models as
# HotpotQA: retrieval Qwen2.5-7B 0.30 / Qwen2.5-72B 1.20, answering Llama-3.2-3B 0.06 / Llama-3.1-70B 0.88 USD per million tokens.
# THREE trainings, one after the other (seeds 17, 18, 19), validation only (val400). test600 is NOT opened: the trainer reads
# only the staged train5000 + val400. They start when the tmux session "hotpottogether" (the HotpotQA runs) has ended.
# This file is hotpotqa/grpo_together_queue_23Dec.sh (sha e8139d81bc2d) with FOUR changes and nothing else:
#   1. the trainer: twowiki/grpo_trainer_v18_2w_price.py = HotpotQA trainer v1.8 (d048e94661d8) with the lines marked "# 2W",
#      the same lines as in grpo_trainer_v15_2w.py (run 9 to 11 Nov): data and grid paths, pool size, overwrite guard, fresh only;
#   2. the folders: runs under /mnt/hdd/jonathan/runs/twowiki, named grpo_2w_a1_fresh_ep6_objective_together_s<seed>; a check
#      that the staged 2Wiki grid exists;
#   3. the session it waits for ("hotpottogether") and its own name ("twowikitogether");
#   4. the words of the status lines.
# Prices, route costs the smoke must print (22.38 / 32.01 / 112.75 / 100: the reward uses HotpotQA's stored stage costs on 2Wiki
#   too, as registered on 9 Nov), settings (fresh adapter, 6 epochs, reward router prompt, G 8, lambda 0.10): UNCHANGED.
# ROUTING LEVEL: stage-level. SCORING IN TRAINING: token F1 minus the over-budget term minus 0.10 x route cost / always-strong
#   cost, cost by price. SCORING REPORTED: validation only here; the test600 read follows, once, by a separate registered script.
#   bash lab_package/twowiki/twowiki_together_queue_23Dec.sh check   hashes, helper modules, staged grid, run folders, sessions (no GPU)
#   bash lab_package/twowiki/twowiki_together_queue_23Dec.sh run     wait, then for each run: smoke, checks, training (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; B=/mnt/hdd/jonathan/runs/twowiki
SRC=lab_package/twowiki/grpo_trainer_v18_2w_price.py; WANT=e6828ac8b139
P="--price-ret-weak 0.30 --price-ret-strong 1.20 --price-qa-weak 0.06 --price-qa-strong 0.88"
EXPECT='"WW": 22.38, "WS": 32.01, "SW": 112.75, "SS": 100.0'
RUNS="price:17 price:18 price:19"
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
GOT=$(sha256sum $SRC | cut -c1-12); echo "$(date +%H:%M) 2Wiki Together AI price runs $MODE | $P | trainer sha $GOT (registered $WANT)"
if [ "$GOT" != "$WANT" ]; then echo "REFUSING: trainer is not the registered file"; exit 1; fi
for F in run_labels4.py router_prompts.py router_prompts_objective.py probe_ret_coverage.py configb_reward_train_ret.py lenient_match_agenttts.py; do
  if [ ! -f "$H/$F" ]; then echo "REFUSING: $H/$F is missing"; exit 1; fi; done
for F in tts_2wiki_trainval.json retr_weak.jsonl retr_strong.jsonl qa_weak.jsonl qa_strong.jsonl ret_labels/ret_labels.jsonl; do
  if [ ! -f "$B/grpo_grid/$F" ]; then echo "REFUSING: staged 2Wiki grid file $B/grpo_grid/$F is missing"; exit 1; fi; done
for X in $RUNS; do K=${X%%:*}; S=${X##*:}; OUT=$B/grpo_2w_a1_fresh_ep6_objective_together_s$S
  if [ -e $OUT ]; then echo "REFUSING: run folder exists: $OUT"; exit 1; fi; echo "  planned: $OUT"; done
if [ "$MODE" = check ]; then
  tmux has-session -t hotpottogether 2>/dev/null && echo "HotpotQA Together AI runs: still running (these runs would wait)" || echo "HotpotQA Together AI runs: session ended"
  tmux has-session -t twowikitogether 2>/dev/null && echo "WARNING: tmux session twowikitogether already exists"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader; echo "$(date +%H:%M) check done"; exit 0; fi

for i in $(seq 864); do tmux has-session -t hotpottogether 2>/dev/null || break; sleep 300; done
if tmux has-session -t hotpottogether 2>/dev/null; then echo "$(date +%H:%M) STOPPED - the HotpotQA runs are still running after 72 hours"; exit 1; fi
echo "$(date +%H:%M) the HotpotQA runs have ended"
cp $SRC "$H/grpo_trainer_v18_2w_price.py"; cd "$H"
for X in $RUNS; do K=${X%%:*}; S=${X##*:}; OUT=$B/grpo_2w_a1_fresh_ep6_objective_together_s$S
  OPT="--from-scratch --epochs 6 --prompts objective --lam 0.10 --G 8 --seed $S"; [ $K = price ] && OPT="$OPT $P"
  OK=0; for i in $(seq 576); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); if [ "$FREE" -ge 16000 ]; then OK=1; break; fi; sleep 300; done
  if [ $OK = 0 ]; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 48 hours"; exit 1; fi
  rm -rf ${OUT}_smoke; echo "$(date +%H:%M) $K seed $S: smoke start | $OPT"
  $PY grpo_trainer_v18_2w_price.py $OPT --smoke --outdir $OUT > ${OUT}_smoke.log 2>&1
  if ! grep -q '"FINAL": true' ${OUT}_smoke.log; then echo "$(date +%H:%M) STOPPED - SMOKE FAILED:"; tail -3 ${OUT}_smoke.log | cut -c1-300; exit 1; fi
  if [ $K = price ]; then grep '"COST_BY_PRICE"' ${OUT}_smoke.log | grep -q "$EXPECT" || { echo "$(date +%H:%M) STOPPED - route costs by price are not the registered ones"; exit 1; }
  else grep -q '"COST_BY_MODEL_SIZE": true, "c_ss": 929' ${OUT}_smoke.log || { echo "$(date +%H:%M) STOPPED - the FLOP run did not report cost by model size with always strong = 929"; exit 1; }; fi
  rm -rf ${OUT}_smoke; echo "$(date +%H:%M) $K seed $S: smoke OK; training start"
  $PY grpo_trainer_v18_2w_price.py $OPT --outdir $OUT > $OUT.log 2>&1
  echo "$(date +%H:%M) $K seed $S: training exit=$?"
  if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
  python3 -c "import json; m=json.load(open('$OUT/manifest.json')); print('  VALIDATION (not held-out):', json.dumps(m['final_fullval'])[:400], '| seed', m.get('seed'))"
done
echo "$(date +%H:%M) 2Wiki Together AI price runs finished"
