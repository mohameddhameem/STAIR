#!/bin/bash
# stability_report_25Dec.sh (25 Dec 2026) - READ-ONLY report on the stability runs (queue tworouter_method_stability_v2_25Dec.sh).
# It reads the queue's log, the training logs and the stored held-out reads; it starts no model, uses no GPU, writes nothing
# (the caller redirects the printed report into a text file). For Jonathan, who asked on 25 Dec 16:28 to have the status
# command run at 17:20 while he is out.
#   bash lab_package/medagentbench/stability_report_25Dec.sh
cd /mnt/hdd/jonathan/STAIR
R=/mnt/hdd/jonathan/runs/mab; L=$R/tworouter_method_stability_v2_25Dec_run.log
date "+report written %d %b %Y %H:%M"
echo "--- queue log:"
grep -E "start|training exit|HELD-OUT|SKIPPED|finished|validation: reward" $L | cut -c1-420
for C in lowpen5 G16; do for S in 17 18 19; do
  N=tworouter_method_grpo_together_expfail_operating_emtier_cap15_${C}_beta0.1_s$S
  [ -f $R/$N.log ] || continue
  echo "=== $C, seed $S: validation during training"
  python3 - $R/$N <<'PYEOF' 2>&1 | cut -c1-330
import json, sys
E = []
for l in open(sys.argv[1] + '.log'):
    if l.startswith('{"step"'):
        try:
            e = json.loads(l)
            if 'val_meanR_delivered' in e and 'decision_low' in e: E.append(e)
        except Exception: pass
print('step            ', ' '.join('%4d' % e['step'] for e in E))
print('reward          ', ' '.join('%4.1f' % e['val_meanR_delivered'] for e in E))
print('exact %         ', ' '.join('%4.0f' % (100 * e.get('val_acc_em', 0)) for e in E))
print('doctor (of 12)  ', ' '.join('%4d' % e['decision_high'].get('doctor', 0) for e in E))
print('low-risk: strong', ' '.join('%4d' % e['decision_low'].get('strong', 0) for e in E))
print('first lookup: S ', ' '.join('%4d' % e.get('first_lookup', {}).get('strong', 0) for e in E))
PYEOF
  if [ -f $R/$N/test_read_manifest.json ]; then echo "--- $C, seed $S: held-out by task type"
    python3 lab_package/medagentbench/tworouter_design_by_task.py $R/$N 2>&1 | grep -E "^task" | cut -c1-200; fi
done; done
echo "--- GPU and sessions:"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
tmux ls
