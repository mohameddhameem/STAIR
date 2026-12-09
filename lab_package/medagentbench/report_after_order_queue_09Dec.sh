#!/bin/bash
# report_after_order_queue_09Dec.sh (9 Dec 2026) — waiting list for experiment 2 while the GPU is shared.
# Waits (up to 12 hours) until 24 GB of GPU memory is free and none of our runs is going, then:
#   1. smoke (4 instances)   2. checks the smoke wrote 4 scored results   3. full run (85 instances)
# Stops without the full run if the smoke fails. Never touches other users' jobs. Run in tmux.
cd /mnt/hdd/jonathan/STAIR
S=lab_package/medagentbench/report_after_order_09Dec.sh; R=/mnt/hdd/jonathan/runs/mab
echo "$(date +%H:%M) queue started | run script sha $(sha256sum $S | cut -c1-12) | generator sha $(sha256sum lab_package/medagentbench/tworouter_report_after_order_DRAFT.py | cut -c1-12)"
if [ -e $R/report_after_order_weak_v01 ]; then echo "full-run folder already exists - nothing to do"; exit 0; fi
OK=0
for i in $(seq 1 720); do
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$FREE" -ge 24000 ] && ! pgrep -u $USER -f "[t]raining6_|[t]worouter_trainer|[t]worouter_test_read|[v]llm serve" > /dev/null; then OK=1; break; fi
  sleep 60
done
if [ $OK = 0 ]; then echo "$(date +%H:%M) GPU did not free up in 12 hours - nothing run"; exit 1; fi
echo "$(date +%H:%M) GPU free $FREE MiB - starting the smoke"
bash $S smoke
python3 - $R/report_after_order_weak_v01_SMOKE/overall.json <<'PYEOF'
import json, sys, os
p = sys.argv[1]
if not os.path.exists(p): print("SMOKE_FAILED: no output file"); sys.exit(1)
r = json.load(open(p))["custom"]["raw_results"]
print("smoke statuses:", [(x["id"], x["status"]) for x in r])
ok = len(r) == 4 and all(isinstance(x.get("status"), str) and x["status"] for x in r)
print("SMOKE_OK" if ok else "SMOKE_FAILED"); sys.exit(0 if ok else 1)
PYEOF
if [ $? != 0 ]; then echo "$(date +%H:%M) smoke failed - full run NOT started; stopping our model server"; pkill -u $USER -f "vllm serve"; exit 1; fi
bash $S full
echo "$(date +%H:%M) queue finished"
