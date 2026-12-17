#!/bin/bash
# grpo_price_queue_17Dec.sh (17 Dec 2026) - ONE preliminary run: HotpotQA GRPO (Reward) retrained with the cost by PRICE
# per token in the reward (Jonathan, 17 Dec 13:25: "we don't need to run all seeds because we are doing premilinary ...
# But, we should run all below. 1. MedAgentBench 2. HotpotQA"; 13:28: "We should put HotpotQA into the lab waiting list").
# It WAITS until the MedAgentBench price runs (tmux session "price") have ended, then for free GPU memory, then runs.
# ROUTING LEVEL: stage-level (one router decision at retrieval, one at answering; weak first; at most two executions per stage).
# SCORING IN TRAINING: token F1 minus the over-budget guard minus 0.10 x route cost / always-strong cost, cost by PRICE.
# SCORING REPORTED: validation only (lenient accuracy and mean route cost on the 1,110 validation questions). NO held-out read.
# The ONLY difference from the run it is compared with (fresh adapter, 6 epochs, reward router prompt, seed 17, G 8,
# cost by model size) is the four --price-* options of trainer v1.8: Fireworks' size-based serverless rates,
# retrieval Qwen2.5-7B 0.20 / Qwen2.5-72B 0.90, answering Llama-3.2-3B 0.10 / Llama-3.1-70B 0.90 USD per million tokens.
# Token counts per call stay the stored fixed ones (token_costs.json); only the weight per token changes.
#   bash lab_package/hotpotqa/grpo_price_queue_17Dec.sh check   hashes, helper modules, stored costs, queue state (no GPU)
#   bash lab_package/hotpotqa/grpo_price_queue_17Dec.sh run     wait, smoke, run (in tmux)
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
SRC=lab_package/hotpotqa/trainers/grpo_trainer_v18_price.py; WANT=d048e94661d8
P="--price-ret-weak 0.20 --price-ret-strong 0.90 --price-qa-weak 0.10 --price-qa-strong 0.90"
OPT="--from-scratch --epochs 6 --prompts objective --lam 0.10 --G 8 --seed 17 $P"
OUT=/mnt/hdd/jonathan/runs/config_b/grpo_ret_qa_fresh_ep6_objective_price_s17
EXPECT='"WW": 19.74, "WS": 32.42, "SW": 107.05, "SS": 100.0'
MODE=$1
if [ "$MODE" != check ] && [ "$MODE" != run ]; then echo "say check or run"; exit 1; fi
GOT=$(sha256sum $SRC | cut -c1-12)
echo "$(date +%H:%M) HotpotQA price run $MODE | trainer sha $GOT (registered $WANT) | $OPT"
if [ "$GOT" != "$WANT" ]; then echo "REFUSING: trainer is not the registered file"; exit 1; fi
# the trainer must sit beside the lab's helper modules; that directory is the one holding the trainer of the headline run
MARK=$(find /mnt/hdd/jonathan /home/jonathan -maxdepth 6 -name grpo_trainer_v15_backup.py -not -path "*/.git/*" 2>/dev/null | head -1)
if [ -z "$MARK" ]; then echo "REFUSING: grpo_trainer_v15_backup.py not found, so the helper directory is unknown"; exit 1; fi
H=$(dirname "$MARK"); echo "helper directory: $H"
for F in run_labels4.py router_prompts.py router_prompts_objective.py probe_ret_coverage.py configb_reward_train_ret.py lenient_match_agenttts.py; do
  if [ ! -f "$H/$F" ]; then echo "REFUSING: $H/$F is missing"; exit 1; fi; done
if [ -e $OUT ]; then echo "REFUSING: run folder exists: $OUT"; exit 1; fi

if [ "$MODE" = check ]; then
  python3 -m py_compile $SRC && echo "compiles"
  python3 - <<'PYEOF'
import json
tc = json.load(open("/mnt/hdd/jonathan/runs/config_b/token_costs/token_costs.json"))["gate_eval_constants"]
print("stored stage costs (model-size units):", {k: v for k, v in tc.items() if k.startswith("COST_")})
print("registered: retrieval weak 77, strong 814; answering weak 3 / 3, strong 115 / 115")
PYEOF
  tmux has-session -t price 2>/dev/null && echo "MedAgentBench price runs: still running (this run would wait)" || echo "MedAgentBench price runs: session ended"
  tmux has-session -t hotpotprice 2>/dev/null && echo "WARNING: tmux session hotpotprice already exists"
  nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
  echo "$(date +%H:%M) check done"; exit 0; fi

for i in $(seq 288); do tmux has-session -t price 2>/dev/null || break; sleep 300; done
if tmux has-session -t price 2>/dev/null; then echo "$(date +%H:%M) STOPPED - MedAgentBench price runs still running after 24 hours"; exit 1; fi
echo "$(date +%H:%M) MedAgentBench price runs ended"
OK=0; for i in $(seq 144); do FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); if [ "$FREE" -ge 16000 ]; then OK=1; break; fi; sleep 300; done
if [ $OK = 0 ]; then echo "$(date +%H:%M) STOPPED - 16 GB of GPU memory not free within 12 hours"; exit 1; fi
cp $SRC "$H/grpo_trainer_v18_price.py"
if [ "$(sha256sum "$H/grpo_trainer_v18_price.py" | cut -c1-12)" != "$WANT" ]; then echo "STOPPED - copy differs"; exit 1; fi
cd "$H"; rm -rf ${OUT}_smoke
echo "$(date +%H:%M) smoke start"
$PY grpo_trainer_v18_price.py $OPT --smoke --outdir $OUT > ${OUT}_smoke.log 2>&1
grep -E '"COST_BY_PRICE"' ${OUT}_smoke.log | cut -c1-900
if ! grep -q '"FINAL": true' ${OUT}_smoke.log; then echo "$(date +%H:%M) STOPPED - SMOKE FAILED:"; tail -3 ${OUT}_smoke.log | cut -c1-300; exit 1; fi
if ! grep '"COST_BY_PRICE"' ${OUT}_smoke.log | grep -q "$EXPECT"; then echo "$(date +%H:%M) STOPPED - route costs by price are not the registered ones ($EXPECT)"; exit 1; fi
rm -rf ${OUT}_smoke
echo "$(date +%H:%M) smoke OK, route costs as registered; training start"
$PY grpo_trainer_v18_price.py $OPT --outdir $OUT > $OUT.log 2>&1
echo "$(date +%H:%M) training exit=$?"
if [ ! -f $OUT/manifest.json ]; then echo "no finished training:"; tail -3 $OUT.log | cut -c1-300; exit 1; fi
python3 - $OUT/manifest.json <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1])); f = m["final_fullval"]; c = m["c_ss"]
print("VALIDATION (not held-out):", json.dumps(f)[:600])
if "val_mean_cost" in f: print("mean route cost by price = %.1f %% of always strong" % (100 * f["val_mean_cost"] / c))
PYEOF
echo "$(date +%H:%M) HotpotQA price run finished"
