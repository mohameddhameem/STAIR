#!/bin/bash
# after_recipes_queue_18Dec.sh (18 Dec 2026) - what runs on the lab AFTER the three price trainings (tmux "recipesprice"),
# while Jonathan is away (18 Dec 13:40: "Can we put other experiments into the waiting list in the lab?").
# PART 1, HotpotQA: the held-out test read of the two label-started recipes trained with the price (registered 12:40):
#   store "reward", store "grpo_warm" (each stops at its gate before any held-out question if the gate fails; each refuses
#   a second run), then the registered readout (0.5 threshold). Only if the trainings log ends with "recipes with price finished".
# PART 2, MedAgentBench: the twelve ablation runs registered 17 Dec (tworouter_method_ablations_17Dec.sh: one router GRPO (Reward)
#   and two routers All-Paths (Reward), rows with costs, seeds 17 / 18 / 19, cost by model size in the reward). Its own check
#   runs first and its output is kept; the runs start only if the check finished and shows no refusal, skip or program error.
# Nothing here changes a registered script; this file only orders them.
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python3"; export HF_HUB_OFFLINE=1
H=/mnt/hdd/jonathan/slr/stage-level-routing/lab_package; B=/mnt/hdd/jonathan/runs/config_b; Q=lab_package/hotpotqa
ok() { [ "$(sha256sum $1 | cut -c1-12)" = "$2" ] || { echo "REFUSING: $1 is not the registered file ($2)"; exit 1; }; }
ok $Q/recipes_price_test_store.py e56975b28d6c; ok $Q/recipes_heldout_cost_18Dec.py eb20b7c6b42a; ok lab_package/medagentbench/tworouter_method_ablations_17Dec.sh c1c2cec3e6e3
echo "$(date +%H:%M) waiting for the price trainings (tmux recipesprice) to end"
while tmux has-session -t recipesprice 2>/dev/null; do sleep 120; done
echo "$(date +%H:%M) PART 1: HotpotQA held-out reads"
if grep -q "recipes with price finished" $B/recipesprice_18Dec_run.log; then
  cp $Q/recipes_price_test_store.py $H/
  for R in reward grpo_warm; do
    echo "$(date +%H:%M) store $R"
    (cd $H && $PY recipes_price_test_store.py $R 2>&1 | grep -E "recipe |GATE|wrote|REFUSING|Traceback|AssertionError|assert " | cut -c1-400)
  done
  echo "$(date +%H:%M) readout"
  $PY $Q/recipes_heldout_cost_18Dec.py $H 2>&1 | grep -E "held-out test|check|TABLE|Traceback|AssertionError" | cut -c1-420
else
  echo "$(date +%H:%M) PART 1 SKIPPED - the trainings log does not end with 'recipes with price finished':"; tail -3 $B/recipesprice_18Dec_run.log | cut -c1-300
fi
echo "$(date +%H:%M) PART 2: MedAgentBench ablation runs - check"
CL=/mnt/hdd/jonathan/runs/mab/ablations_17Dec_check.log
bash lab_package/medagentbench/tworouter_method_ablations_17Dec.sh check > $CL 2>&1
grep -E "^CHECK|check done" $CL | cut -c1-260
if grep -q "ablation runs check done" $CL && ! grep -qE "Traceback|REFUSING|SKIPPED|AssertionError" $CL; then
  echo "$(date +%H:%M) check clean - ablation runs start"
  bash lab_package/medagentbench/tworouter_method_ablations_17Dec.sh run 2>&1 | tee -a /mnt/hdd/jonathan/runs/mab/ablations_17Dec_run.log
else
  echo "$(date +%H:%M) PART 2 STOPPED - the check did not finish clean; see $CL"; grep -E "Traceback|REFUSING|SKIPPED|AssertionError" $CL | head -5 | cut -c1-300
fi
echo "$(date +%H:%M) queue after the price trainings finished"
