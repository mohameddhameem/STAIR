#!/bin/bash
# handover_trainval_09Dec.sh (9 Dec 2026) — doctor-then-report outcomes with the NEW hand-over (upstream result +
# guideline + answer form) for the 30 high-risk TRAIN+VALIDATION instances, strong model then weak model.
# Needed for the both-routers training (the held-out 30 were done on 8 Dec). Generator unchanged: v0.9.2.
# Run in tmux:  bash lab_package/medagentbench/handover_trainval_09Dec.sh
# A folder that already exists is skipped. Stops our model server at the end.
cd /mnt/hdd/jonathan/STAIR
G=lab_package/medagentbench/tworouter_doctor_continuations.py; R=/mnt/hdd/jonathan/runs/mab; V=/mnt/hdd/jonathan/vllm-env2/bin/vllm
echo "generator sha $(sha256sum $G | cut -c1-12)"
if pgrep -u $USER -f "tworouter_trainer|tworouter_test_read|tworouter_doctor_continuations|tworouter_lookup_branches" > /dev/null; then echo "one of our runs is still going - stop"; exit 1; fi
if pgrep -u $USER -f "vllm serve Qwen/Qwen2.5-72B" > /dev/null; then echo "our strong-model server is already running - using it"
elif pgrep -u $USER -f "vllm serve" > /dev/null; then echo "another model server of ours is running - stop it first"; exit 1
else FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$FREE" -lt 44000 ]; then echo "GPU free $FREE MiB, need 44000 - stop"; exit 1; fi
fi
serve() {
  M=$1; W=$2; shift 2
  if ! pgrep -u $USER -f "vllm serve $M" > /dev/null; then
    HF_HUB_OFFLINE=1 HF_HOME=/mnt/hdd/jonathan/hf_cache nohup $V serve $M "$@" --port 8000 > $R/serve_handover_trainval_$W.log 2>&1 &
    sleep 60                                   # give the server time to appear before the first check (9 Dec: checked too early)
  fi
  for i in $(seq 1 120); do
    if curl -s -m 10 http://localhost:8000/v1/models | grep -q "$W"; then echo "$(date +%H:%M) $W model ready"; return 0; fi
    if ! pgrep -u $USER -f "vllm serve" > /dev/null; then echo "$(date +%H:%M) model server stopped while loading - see $R/serve_handover_trainval_$W.log"; return 1; fi
    sleep 30
  done
  return 1
}
stop() { pkill -u $USER -f "vllm serve"; sleep 45; echo "$(date +%H:%M) model server stopped"; }
run() {   # $1 model, $2 actor word (strong|weak)
  D=$R/doctor_handover_guideform_$2_calibval
  if [ -e $D ]; then echo "$2: folder exists - skipped"; return 0; fi
  python3 $G --handover clean --answer-form --split calibval --model $1 --actor "$2 model" --outdir $D > $D.log 2>&1; E=$?
  echo "$(date +%H:%M) $2 model exit=$E"; tail -8 $D.log
  return $E
}
serve Qwen/Qwen2.5-72B-Instruct-AWQ 72B --max-model-len 11264 --gpu-memory-utilization 0.97 --enforce-eager || { stop; exit 1; }
run Qwen/Qwen2.5-72B-Instruct-AWQ strong || { stop; exit 1; }
stop
serve Qwen/Qwen2.5-7B-Instruct 7B --max-model-len 16384 --gpu-memory-utilization 0.50 || { stop; exit 1; }
run Qwen/Qwen2.5-7B-Instruct weak || { stop; exit 1; }
stop
echo "$(date +%H:%M) done"
