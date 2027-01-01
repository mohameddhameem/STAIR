#!/bin/bash
# weight_ablation_smoke_01Jan.sh (1 Jan 2027) - SMOKE ONLY, before the cost-weight ablation is launched (Jonathan, 09:39:
# "Please help me validate the files with three checks"). It runs the short smoke of each of the three changed GRPO trainers
# once, at the cost weight 0.30, with the options the queue will use, and shows what each smoke printed. It trains no router
# that is kept: each smoke folder is deleted at the end. The queue weight_ablation_queue_01Jan.sh repeats the smoke before
# every GRPO training. The four SFT (label) + Reward trainers have no smoke mode; their changed lines ran in the check of 09:38.
#   bash lab_package/hotpotqa/weight_ablation_smoke_01Jan.sh
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; TH=lab_package/hotpotqa/trainers; T2=lab_package/twowiki
P="--price-ret-weak 0.30 --price-ret-strong 1.20 --price-qa-weak 0.06 --price-qa-strong 0.88"
EXPECT='"WW": 22.38, "WS": 32.01, "SW": 112.75, "SS": 122.38'
NEW="--lam 0.30 --G 8 --seed 17 $P --charge-weak-attempts --average-budget"
declare -A WANT=( [$TH/grpo_trainer_v19_budget.py]=24ef27534dbe [$T2/grpo_trainer_v19_2w_budget.py]=e99efcc2685a [$T2/grpo_trainer_v19_2w_budget_warm.py]=be8ac8cfacbf )
echo "$(date '+%d %b %Y %H:%M') smoke of the three changed GRPO trainers | branch $(git branch --show-current) | commit $(git log --oneline | head -1 | cut -c1-7)"
for F in "${!WANT[@]}"; do
  GOT=$(sha256sum $F | cut -c1-12); echo "  $F sha $GOT (registered ${WANT[$F]})"
  if [ "$GOT" != "${WANT[$F]}" ]; then echo "REFUSING: $F is not the registered file"; exit 1; fi
  cp $F $H/; done
if tmux has-session -t weightablation 2>/dev/null; then echo "REFUSING: the ablation queue is already running"; exit 1; fi
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); echo "  GPU memory free: $FREE MiB (16000 needed)"
if [ "$FREE" -lt 16000 ]; then echo "REFUSING: less than 16 GB of GPU memory free"; exit 1; fi
cd $H; FAIL=0
smoke() {   # name, trainer file, options, text the log must contain for the start, run folder
  local OUT=$5; rm -rf ${OUT}_smoke
  echo "$(date +%H:%M) SMOKE $1 | $2 | $3"
  $PY $2 $3 $NEW --smoke --outdir $OUT > ${OUT}_smoke.log 2>&1
  grep '"ROUTE_COSTS_USED"' ${OUT}_smoke.log | cut -c1-200 | sed 's/^/    /'
  grep -o 'warm_start=[^|]*' ${OUT}_smoke.log | head -1 | cut -c1-120 | sed 's/^/    /'
  grep '"over_budget_steps"' ${OUT}_smoke.log | grep -v '"FINAL"' | tail -1 | cut -c1-330 | sed 's/^/    last progress line: /'
  python3 - "${OUT}_smoke.log" <<'PYEOF' | sed 's/^/    /'
import json, sys
fin = [l for l in open(sys.argv[1]) if l.startswith('{"FINAL": true')]
if not fin: print("NO FINAL LINE"); sys.exit()
m = json.loads(fin[-1])
print("final:", {k: m.get(k) for k in ("version", "lambda", "charge_weak_attempts", "average_budget", "route_cost_pct_of_always_strong_used", "over_budget_steps", "steps", "over_budget_guard", "smoke")})
print("final validation of the smoke (not a result):", m.get("final_fullval"))
PYEOF
  local OK=1
  grep -q '"FINAL": true' ${OUT}_smoke.log || OK=0
  grep '"ROUTE_COSTS_USED"' ${OUT}_smoke.log | grep "$EXPECT" | grep -q '"charge_weak_attempts": true, "average_budget": true' || OK=0
  grep -q "$4" ${OUT}_smoke.log || OK=0
  if [ $OK = 1 ]; then echo "$(date +%H:%M) SMOKE $1: PASSED"; rm -rf ${OUT}_smoke ${OUT}_smoke.log
  else echo "$(date +%H:%M) SMOKE $1: FAILED - last lines of ${OUT}_smoke.log:"; tail -5 ${OUT}_smoke.log | cut -c1-400; FAIL=1; fi
}
smoke "2Wiki GRPO (Reward)"                grpo_trainer_v19_2w_budget.py      "--from-scratch --epochs 6 --prompts objective" 'warm_start=FRESH'                /mnt/hdd/jonathan/runs/twowiki/precheck_grpo
smoke "2Wiki SFT(Label) + GRPO(Reward)"    grpo_trainer_v19_2w_budget_warm.py "--warm sft --epochs 3 --prompts standard"      'warm_start=sft'                  /mnt/hdd/jonathan/runs/twowiki/precheck_sftgrpo
smoke "HotpotQA GRPO (Reward)"             grpo_trainer_v19_budget.py         "--from-scratch --epochs 6 --prompts objective" 'warm_start=FRESH'                /mnt/hdd/jonathan/runs/config_b/precheck_grpo
smoke "HotpotQA SFT(Label) + GRPO(Reward)" grpo_trainer_v19_budget.py         "--epochs 3 --prompts standard"                 'warm_start=SFT (label) adapters' /mnt/hdd/jonathan/runs/config_b/precheck_sftgrpo
[ $FAIL = 0 ] && echo "$(date '+%d %b %Y %H:%M') ALL FOUR SMOKES PASSED; nothing is kept" || echo "$(date '+%d %b %Y %H:%M') AT LEAST ONE SMOKE FAILED"
