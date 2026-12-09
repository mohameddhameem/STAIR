#!/bin/bash
# one_router_aida_operating_09Dec.sh (9 Dec 2026) — experiment 1 REPEATED AT THE ORIGINAL (operating) PRICE: ONE router, AI -> doctor -> AI, doctor and failures
# priced (price file, operating: event SGD 13,000 -> C_F about SGD 657 / 661; Jonathan 9 Dec 19:08). Recipe of Training 6c at this price: --rho-cap 15 --explore-below-gate-only. Trainer training6_trainer_v13_DRAFT.py, read training6_test_read_v13_DRAFT.py.
# Settings as Training 6b (G 8, 40 epochs, --explore-epochs 10, seed 17) plus --doctor-then-report --ruler lenient
# Bar = second argument, from the dry run at this price. theta_H 0.8 for the secondary point B.
#   bash lab_package/medagentbench/one_router_aida_operating_09Dec.sh <seed> <bar>
# Skips an existing run folder BEFORE anything is written. Run in tmux.
cd /mnt/hdd/jonathan/STAIR
export PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1
PY=/mnt/hdd/jonathan/slr-env/bin/python; T=lab_package/medagentbench/training6_trainer_v13_DRAFT.py; TR=lab_package/medagentbench/training6_test_read_v13_DRAFT.py
R=/mnt/hdd/jonathan/runs/mab; S=${1:?seed}; BAR=${2:?bar from the dry run}; N=onerouter_aida_operating_s$S
echo "trainer sha $(sha256sum $T | cut -c1-12) | test read sha $(sha256sum $TR | cut -c1-12) | bar $BAR | run $N"
if [ -e $R/$N ]; then echo "$N  SKIPPED - run folder exists"; exit 0; fi
$PY $T --price operating --rho-cap 15 --explore-below-gate-only --doctor-then-report --ruler lenient --explore-epochs 10 --baseline $BAR --seed $S --outdir $R/$N > $R/$N.log 2>&1
echo "$(date +%H:%M) $N training exit=$?"
if [ ! -f $R/$N/manifest.json ]; then echo "$N  no finished training - see $R/$N.log"; tail -3 $R/$N.log | cut -c1-300; exit 1; fi
python3 - $R/$N/manifest.json $BAR <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1])); f = m.get("final_fullval") or m.get("final") or {}
key = [k for k in ("final_fullval", "final_val", "final") if k in m]
print("manifest keys with the final validation:", key)
v = m[key[0]] if key else {}
print("validation:", {k: v.get(k) for k in ("val_meanR_delivered", "val_acc", "val_acc_em", "val_mean_ai_cost")}, "| tier:", {k: v.get("high_tier", {}).get(k) for k in ("to_person", "deliver", "escalate", "fail_with_no_human")})
ok = bool(v) and v["val_meanR_delivered"] > float(sys.argv[2])
print("BAR_MET" if ok else "BAR_NOT_MET")
open(sys.argv[1] + ".barcheck", "w").write("1" if ok else "0")
PYEOF
if [ "$(cat $R/$N/manifest.json.barcheck)" != "1" ]; then echo "$N  validation bar $BAR not passed - no held-out read"; exit 0; fi
$PY $TR --run-dir $R/$N --theta-h 0.8 > $R/${N}_testread.log 2>&1; echo "$(date +%H:%M) $N  held-out read exit=$?"
python3 - $R/$N/test_read_manifest.json <<'PYEOF'
import json, sys
m = json.load(open(sys.argv[1])); a = m["results"]["point_A_greedy"]; h = a["high_tier"]
print(f"HELD-OUT (one read): exact {a['acc_pct_em']} % | under the training ruler {a['acc_pct_with_H']} % | AI cost {a['cost_pct_always_escalate']} % of always-escalate | "
      f"tier: doctor {h['to_person']} of {h['n']}, weak {h['deliver']}, strong {h['escalate']}, failed AI decisions {h['fail_with_no_human']}, doctor SGD {h['human_cost_sgd']}, tier correct {h['correct']}")
PYEOF
