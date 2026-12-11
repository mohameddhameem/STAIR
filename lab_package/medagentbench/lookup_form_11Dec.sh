#!/bin/bash
# lookup_form_11Dec.sh (11 Dec 2026) — correction 2: the weak model continues after the stored strong lookup WITH the
# hand-over text (generator tworouter_lookup_form_DRAFT.py v0.1; 240 instances, first lookup only).
# Run in tmux:  bash lab_package/medagentbench/lookup_form_11Dec.sh smoke   (4 instances; our model server stays up)
#               bash lab_package/medagentbench/lookup_form_11Dec.sh full    (all 240; stops our model server; builds
#                                                                            lookup_outcomes_v2.json; prints train+validation counts)
# Needs 24 GB of free GPU memory to start the weak model's server (the trainers in the waiting lists keep running).
# An existing output is never overwritten: a finished instance is skipped, an existing table is refused.
cd /mnt/hdd/jonathan/STAIR
MODE=$1; if [ "$MODE" != "smoke" ] && [ "$MODE" != "full" ]; then echo "say smoke or full"; exit 1; fi
G=lab_package/medagentbench/tworouter_lookup_form_DRAFT.py; O=lab_package/medagentbench/tworouter_lookup_outcomes_v2.py
R=/mnt/hdd/jonathan/runs/mab; V=/mnt/hdd/jonathan/vllm-env2/bin/vllm; M=Qwen/Qwen2.5-7B-Instruct
echo "$(date +%H:%M) generator sha $(sha256sum $G | cut -c1-12) | outcomes sha $(sha256sum $O | cut -c1-12) | mode $MODE"
if pgrep -u $USER -f "vllm serve $M" > /dev/null; then echo "our weak-model server is already running - using it"
elif pgrep -u $USER -f "vllm serve" > /dev/null; then echo "another model server of ours is running - stop it first"; exit 1
else FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$FREE" -lt 24000 ]; then echo "GPU free $FREE MiB, need 24000 - stop"; exit 1; fi
  HF_HUB_OFFLINE=1 HF_HOME=/mnt/hdd/jonathan/hf_cache nohup $V serve $M --max-model-len 16384 --gpu-memory-utilization 0.50 --port 8000 > $R/serve_lookup_form_7B.log 2>&1 &
  sleep 60
fi
READY=0
for i in $(seq 1 60); do
  if curl -s -m 10 http://localhost:8000/v1/models | grep -q "7B"; then echo "$(date +%H:%M) weak model ready"; READY=1; break; fi
  if ! pgrep -u $USER -f "vllm serve" > /dev/null; then echo "$(date +%H:%M) model server stopped while loading - see $R/serve_lookup_form_7B.log"; tail -3 $R/serve_lookup_form_7B.log | cut -c1-300; exit 1; fi
  sleep 30
done
if [ $READY = 0 ]; then echo "weak model not ready - stop"; pkill -u $USER -f "vllm serve"; exit 1; fi
if [ $MODE = smoke ]; then
  rm -rf $R/lookup_branches_form_v01_SMOKE
  python3 $G --smoke 2>&1 | cut -c1-400; echo "$(date +%H:%M) smoke exit=${PIPESTATUS[0]} (model server left running for the full run)"
  python3 - $R/lookup_branches_form_v01_SMOKE/weak.jsonl <<'PYEOF'
import json, sys
S = {r["index"]: r for r in json.load(open("/mnt/hdd/jonathan/medagentbench/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"))["custom"]["raw_results"]}
for r in map(json.loads, open(sys.argv[1])):
    turns = [m["content"].strip()[:160] for m in r["history"] if m.get("actor") == "weak model"]
    so = S[r["index"]]; sa = [m["content"].strip()[:160] for m in so["history"] if m["role"] == "agent"]
    print(r["id"], "|", r["status"], "| rounds", r["continuation_rounds"], "| weak model wrote:", " // ".join(turns))
    print("      for comparison, the strong model's own attempt:", so["status"], "|", " // ".join(sa[1:]))
PYEOF
else
  python3 $G 2>&1 | cut -c1-400; E=${PIPESTATUS[0]}
  pkill -u $USER -f "vllm serve"; sleep 30; echo "$(date +%H:%M) full exit=$E, model server stopped"
  if [ $E != 0 ]; then exit 1; fi
  PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1 /mnt/hdd/jonathan/slr-env/bin/python $O 2>&1 | cut -c1-400
  python3 - $R/lookup_outcomes_v1.json $R/lookup_outcomes_v2.json <<'PYEOF'
import json, sys, collections
a, b = (json.load(open(p)) for p in sys.argv[1:3]); c = collections.Counter()
for k, v in a.items():
    if v["split"] == "test" or k not in b: continue
    t = v["tid"].split("_")[0]; c[t, "n"] += 1; c[t, "v1"] += v["q_em"]; c[t, "v2"] += b[k]["q_em"]; c[t, "v1l"] += v["q_len"]; c[t, "v2l"] += b[k]["q_len"]
print("TRAIN + VALIDATION, whole task correct after a strong first lookup (exact; lenient in brackets): task | without hand-over -> with hand-over | of n")
for t in sorted({k[0] for k in c}, key=lambda x: int(x[4:])):
    print(f"  {t}: {c[t,'v1']} ({c[t,'v1l']}) -> {c[t,'v2']} ({c[t,'v2l']}) of {c[t,'n']}")
print("  total:", sum(v for k, v in c.items() if k[1] == "v1"), "->", sum(v for k, v in c.items() if k[1] == "v2"), "of", sum(v for k, v in c.items() if k[1] == "n"))
PYEOF
fi
