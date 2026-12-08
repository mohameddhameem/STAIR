#!/bin/bash
# lookup_branches_overnight.sh (8 Dec 2026) — generates the strong-lookup branches for the both-routers training.
# Run in tmux:  bash lab_package/medagentbench/lookup_branches_overnight.sh
# Steps: wait until our seed runs have ended and the GPU is free -> serve the 72B -> SMOKE (4 branches; stop on any
# error) -> strong pass on train+validation, then on the held-out test -> stop the 72B -> serve the 7B -> SMOKE ->
# weak pass on train+validation, then held-out test -> stop the 7B -> print the summary (train and validation only).
# Finished branches are skipped on a restart. Writes only under /mnt/hdd/jonathan/runs/mab/lookup_branches_v01*.
cd /mnt/hdd/jonathan/STAIR
G=lab_package/medagentbench/tworouter_lookup_branches_DRAFT.py; R=/mnt/hdd/jonathan/runs/mab; O=$R/lookup_branches_v01
V=/mnt/hdd/jonathan/vllm-env2/bin/vllm; NEED=44000
echo "generator sha $(sha256sum $G | cut -c1-12)"
busy() { pgrep -u $USER -f "seeds_priced_08Dec|tworouter_trainer|tworouter_test_read|vllm serve" > /dev/null; }
OK=0
while [ $OK -lt 2 ]; do                                  # free on two checks in a row, one minute apart
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if ! busy && [ "$FREE" -ge "$NEED" ]; then OK=$((OK+1)); sleep 60; else OK=0; echo "$(date +%H:%M) waiting - our runs still going or GPU free $FREE MiB (need $NEED)"; sleep 300; fi
done
serve() {   # $1 model name, $2 word expected in /v1/models, $3... extra vllm options
  M=$1; W=$2; shift 2
  HF_HUB_OFFLINE=1 HF_HOME=/mnt/hdd/jonathan/hf_cache nohup $V serve $M "$@" --port 8000 > $R/serve_lookup_branches_$W.log 2>&1 &
  for i in $(seq 1 120); do
    if curl -s -m 10 http://localhost:8000/v1/models | grep -q "$W"; then echo "$(date +%H:%M) $W model ready"; return 0; fi
    if ! pgrep -u $USER -f "vllm serve" > /dev/null; then echo "$(date +%H:%M) the model server stopped while loading - see $R/serve_lookup_branches_$W.log"; return 1; fi
    sleep 30
  done
  echo "$(date +%H:%M) the model did not come up in 60 minutes"; return 1
}
stop() { pkill -u $USER -f "vllm serve"; sleep 45; echo "$(date +%H:%M) model server stopped"; }
one_pass() {   # $1 = strong | weak
  P=$1
  # two variants (Jonathan, 8 Dec 23:09): the strong model does NOT / DOES receive the weak model's attempt at the escalated lookup
  for X in without with; do
    if [ $X = with ]; then F="--show-weak-attempt --outdir ${O}_withweak"; L=${O}_withweak; else F=""; L=$O; fi
    python3 $G --pass $P --smoke $F > ${L}_SMOKE_$P.log 2>&1; E=$?
    echo "$(date +%H:%M) smoke $P ($X weak attempt) exit=$E"; tail -3 ${L}_SMOKE_$P.log
    if [ $E -ne 0 ]; then echo "SMOKE FAILED - nothing more is run"; return 1; fi
  done
  for S in trainval test; do
    for X in without with; do
      if [ $X = with ]; then F="--show-weak-attempt --outdir ${O}_withweak"; L=${O}_withweak; else F=""; L=$O; fi
      python3 $G --pass $P --split $S $F > ${L}_${P}_$S.log 2>&1; E=$?
      echo "$(date +%H:%M) $P pass, $S, $X weak attempt exit=$E"; tail -1 ${L}_${P}_$S.log
      if [ $E -ne 0 ]; then return 1; fi
    done
  done
}
serve Qwen/Qwen2.5-72B-Instruct-AWQ 72B --max-model-len 11264 --gpu-memory-utilization 0.97 --enforce-eager || { stop; exit 1; }
one_pass strong || { stop; exit 1; }
stop
serve Qwen/Qwen2.5-7B-Instruct 7B --max-model-len 16384 --gpu-memory-utilization 0.50 || { stop; exit 1; }
one_pass weak || { stop; exit 1; }
stop
python3 lab_package/medagentbench/lookup_branches_summary.py
