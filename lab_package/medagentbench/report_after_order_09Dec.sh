#!/bin/bash
# report_after_order_09Dec.sh (9 Dec 2026) — experiment 2: the weak model writes the report after the strong model's order.
# 85 instances (tasks 3, 8, 9, 10; train+val 41, held-out 44). Generator: tworouter_report_after_order_DRAFT.py v0.1.
# Run in tmux:  bash lab_package/medagentbench/report_after_order_09Dec.sh smoke   (4 instances, model server stays up)
#               bash lab_package/medagentbench/report_after_order_09Dec.sh full    (all 85, stops our model server at the end)
# Refuses to start while one of our trainers or test reads is running. An existing output folder is never overwritten.
cd /mnt/hdd/jonathan/STAIR
MODE=$1; if [ "$MODE" != "smoke" ] && [ "$MODE" != "full" ]; then echo "say smoke or full"; exit 1; fi
G=lab_package/medagentbench/tworouter_report_after_order_DRAFT.py; R=/mnt/hdd/jonathan/runs/mab; V=/mnt/hdd/jonathan/vllm-env2/bin/vllm
M=Qwen/Qwen2.5-7B-Instruct
echo "generator sha $(sha256sum $G | cut -c1-12) | mode $MODE"
if pgrep -u $USER -f "[t]raining6_|[t]worouter_trainer|[t]worouter_test_read|[t]worouter_doctor_continuations|[t]worouter_lookup_branches" > /dev/null; then echo "one of our runs is still going - stop"; exit 1; fi
if pgrep -u $USER -f "vllm serve $M" > /dev/null; then echo "our weak-model server is already running - using it"
elif pgrep -u $USER -f "vllm serve" > /dev/null; then echo "another model server of ours is running - stop it first"; exit 1
else FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$FREE" -lt 24000 ]; then echo "GPU free $FREE MiB, need 24000 - stop"; exit 1; fi
  HF_HUB_OFFLINE=1 HF_HOME=/mnt/hdd/jonathan/hf_cache nohup $V serve $M --max-model-len 16384 --gpu-memory-utilization 0.50 --port 8000 > $R/serve_report_after_order_7B.log 2>&1 &
  sleep 60
fi
READY=0
for i in $(seq 1 60); do
  if curl -s -m 10 http://localhost:8000/v1/models | grep -q "7B"; then echo "$(date +%H:%M) weak model ready"; READY=1; break; fi
  if ! pgrep -u $USER -f "vllm serve" > /dev/null; then echo "$(date +%H:%M) model server stopped while loading - see $R/serve_report_after_order_7B.log"; exit 1; fi
  sleep 30
done
if [ $READY = 0 ]; then echo "weak model not ready - stop"; pkill -u $USER -f "vllm serve"; exit 1; fi
if [ $MODE = smoke ]; then
  rm -rf $R/report_after_order_weak_v01_SMOKE
  python3 $G --smoke; echo "$(date +%H:%M) smoke exit=$? (model server left running for the full run)"
else
  python3 $G; E=$?
  pkill -u $USER -f "vllm serve"; sleep 30; echo "$(date +%H:%M) full exit=$E, model server stopped"
fi
