#!/bin/bash
# sweep_doctor_rate_DRAFT.sh (4 Dec 2026) — DRAFT, NOT YET RUN. Human-cost sweep for the AI -> doctor -> AI router:
# doctor rate (SGD per hour) x failure cost (SGD). Needs trainer v0.9.6 (--doctor-rate) promoted to tworouter_trainer.py
# after Jonathan's review. Run in tmux:  bash lab_package/medagentbench/sweep_doctor_rate_DRAFT.sh
# A run whose folder already exists is skipped BEFORE anything is written (so a second start cannot overwrite a log).
cd /mnt/hdd/jonathan/STAIR
export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
PY=/mnt/hdd/jonathan/slr-env/bin/python; T=lab_package/medagentbench/tworouter_trainer.py; R=/mnt/hdd/jonathan/runs/mab
COMMON="--price operating --router2-only --report-stage --ruler lenient --beta 0.1"
RATES="110 165"; PRICES="25 50 100 250 500"
echo "sha $(sha256sum $T | cut -c1-12)"
for DR in $RATES; do for CF in $PRICES; do
  N=aida_dr${DR}_cf${CF}
  if [ -e $R/$N ]; then echo "$N  SKIPPED - run folder exists"; continue; fi
  $PY $T $COMMON --failure-cost $CF --doctor-rate $DR --dry-run 2>&1 | grep "doctor-rate\|anchors AI->doctor->AI\] val"
  $PY $T $COMMON --failure-cost $CF --doctor-rate $DR --outdir $R/$N > $R/$N.log 2>&1; echo "$N exit=$?"
done; done
