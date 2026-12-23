#!/bin/bash
# task1_search_form_run_23Dec.sh (23 Dec 2026) - runs the diagnostic test task1_search_form_test.py on the strong model,
# started automatically when the GPU is free. Run in tmux:
#   bash lab_package/medagentbench/task1_search_form_run_23Dec.sh
# Steps: check the test script's hash -> wait (check every 5 minutes) until at least NEED MiB of GPU memory is free ->
# serve the 72B with the server options of the stored strong run -> wait until it answers -> smoke run (2 instances) ->
# full run (30 instances) -> stop OUR model server. Other users' processes are never touched.
cd /mnt/hdd/jonathan/STAIR
T=lab_package/medagentbench/task1_search_form_test.py; R=/mnt/hdd/jonathan/runs/mab; M=Qwen/Qwen2.5-72B-Instruct-AWQ
NEED=44000
SHA=cbbd5ee68e0a
if ! sha256sum $T | grep -q "^$SHA"; then echo "the test script is not the reviewed version (expected sha $SHA) - stopped"; exit 1; fi
if pgrep -u $USER -f "vllm serve" > /dev/null; then echo "a model server of ours is still running - stop it first (pkill -u $USER -f 'vllm serve')"; exit 1; fi
if [ -e $R/task1_search_form_test_23Dec ]; then echo "the output folder of the full run exists already - stopped"; exit 1; fi
while true; do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$FREE" -ge "$NEED" ]; then break; fi
  echo "$(date +%H:%M) waiting - GPU free $FREE MiB (need $NEED)"; sleep 300
done
echo "$(date +%H:%M) GPU free ($FREE MiB) - starting the strong model"
HF_HUB_OFFLINE=1 HF_HOME=/mnt/hdd/jonathan/hf_cache nohup /mnt/hdd/jonathan/vllm-env2/bin/vllm serve $M --max-model-len 11264 --gpu-memory-utilization 0.97 --enforce-eager --port 8000 > $R/serve_72b_task1_search_form.log 2>&1 &
for i in $(seq 1 120); do                      # up to 60 minutes for the model to load
  if curl -s -m 10 http://localhost:8000/v1/models | grep -q "72B"; then READY=1; break; fi
  if ! pgrep -u $USER -f "vllm serve" > /dev/null; then echo "$(date +%H:%M) the model server stopped while loading - see $R/serve_72b_task1_search_form.log"; exit 1; fi
  sleep 30
done
if [ -z "$READY" ]; then echo "$(date +%H:%M) the model did not come up in 60 minutes - stopping it"; pkill -u $USER -f "vllm serve"; exit 1; fi
echo "$(date +%H:%M) strong model ready"
grep -i "generation_config\|repetition_penalty" $R/serve_72b_task1_search_form.log | head -3 | cut -c1-300
rm -rf $R/task1_search_form_test_23Dec_smoke
echo "$(date +%H:%M) smoke run (2 instances)"
python3 $T --smoke; S=$?
if [ $S -ne 0 ]; then echo "$(date +%H:%M) smoke run failed (exit $S) - stopping the model server, full run not started"; pkill -u $USER -f "vllm serve"; exit 1; fi
echo "$(date +%H:%M) full run (30 instances)"
python3 $T; echo "$(date +%H:%M) full run exit=$?"
pkill -u $USER -f "vllm serve"; echo "$(date +%H:%M) model server stopped"
