#!/bin/bash
# strong_handover_when_free.sh (8 Dec 2026) — strong-model half of the hand-over test, started automatically when the
# GPU is free. Run in tmux:  bash lab_package/medagentbench/strong_handover_when_free.sh
# Steps: wait (check every 5 minutes) until at least NEED MiB of GPU memory is free -> serve the 72B -> wait until it
# answers -> run variant A (guideline only) and variant B (guideline + answer form) on the 30 high-risk held-out
# instances -> stop OUR model server -> print the summary. A variant whose folder already exists is skipped.
cd /mnt/hdd/jonathan/STAIR
G=lab_package/medagentbench/tworouter_doctor_continuations.py; R=/mnt/hdd/jonathan/runs/mab; M=Qwen/Qwen2.5-72B-Instruct-AWQ
NEED=44000
echo "generator sha $(sha256sum $G | cut -c1-12)"
if pgrep -u $USER -f "vllm serve" > /dev/null; then echo "a model server of ours is still running - stop it first (pkill -u $USER -f 'vllm serve')"; exit 1; fi
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$FREE" -ge "$NEED" ]; then break; fi
  echo "$(date +%H:%M) waiting - GPU free $FREE MiB (need $NEED)"; sleep 300
done
echo "$(date +%H:%M) GPU free ($FREE MiB) - starting the strong model"
HF_HUB_OFFLINE=1 HF_HOME=/mnt/hdd/jonathan/hf_cache nohup /mnt/hdd/jonathan/vllm-env2/bin/vllm serve $M --max-model-len 11264 --gpu-memory-utilization 0.97 --enforce-eager --port 8000 > $R/serve_72b_handover.log 2>&1 &
for i in $(seq 1 120); do                      # up to 60 minutes for the model to load
  if curl -s -m 10 http://localhost:8000/v1/models | grep -q "72B"; then READY=1; break; fi
  if ! pgrep -u $USER -f "vllm serve" > /dev/null; then echo "$(date +%H:%M) the model server stopped while loading - see $R/serve_72b_handover.log"; exit 1; fi
  sleep 30
done
if [ -z "$READY" ]; then echo "$(date +%H:%M) the model did not come up in 60 minutes - stopping it"; pkill -u $USER -f "vllm serve"; exit 1; fi
echo "$(date +%H:%M) strong model ready"
for V in guide guideform; do
  D=$R/doctor_handover_${V}_strong_test
  if [ -e $D ]; then echo "$V: folder exists - skipped"; continue; fi
  if [ $V = guideform ]; then F="--answer-form"; else F=""; fi
  python3 $G --handover clean $F --split test --model $M --actor "strong model" --outdir $D > $D.log 2>&1; echo "$(date +%H:%M) $V exit=$?"
done
pkill -u $USER -f "vllm serve"; echo "$(date +%H:%M) model server stopped"
python3 lab_package/medagentbench/clean_handover_summary.py
