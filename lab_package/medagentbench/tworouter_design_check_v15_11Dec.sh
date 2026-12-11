#!/bin/bash
# tworouter_design_check_v15_11Dec.sh (11 Dec 2026) — checks 1 and 2 (hash, dry run) for the three All-Paths cells still
# open in the summary table. No GPU, writes nothing. The files used by the queue in progress must be unchanged.
cd /mnt/hdd/jonathan/STAIR
PY="/mnt/hdd/jonathan/slr-env/bin/python"; export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
M=lab_package/medagentbench; T=$M/tworouter_design_trainer_v15_DRAFT.py; RD=$M/tworouter_design_test_read_v13_DRAFT.py
echo "HASH trainer v1.5 $(sha256sum $T | cut -c1-12) | read v1.3 $(sha256sum $RD | cut -c1-12) | queue2 $(sha256sum $M/tworouter_design_queue2_11Dec.sh | cut -c1-12)"
echo "HASH files of the queue in progress (expected 69f5de9e3c93 and 78e0a29b2e03): $(sha256sum $M/tworouter_design_trainer_DRAFT.py | cut -c1-12) $(sha256sum $M/tworouter_design_test_read_DRAFT.py | cut -c1-12)"
for OPT in "--doctor-completes --unpriced" "--doctor-completes" "--unpriced"; do
  echo; echo "===== DRY RUN: $OPT ====="
  $PY $T $OPT --dry-run 2>&1 | grep -E "^tworouter_design|\[design\] --|doctor completes|report after the doctor\"|path self-test|^\[anchors\]|always-weak|^   \(|^\[paths of|^   [0-9b]|dry-run\] OK|Error|REFUS|assert" | cut -c1-330
  echo "--- held-out read, dry run ---"
  $PY $RD $OPT --dry-run 2>&1 | grep -E "paths over|dry-run\]|Error|REFUS|assert" | cut -c1-200
done
