#!/usr/bin/env python3
# show_after_doctor.py v1.0 (8 Dec 2026) - READ-ONLY. Prints what one stored "doctor then model" episode looked like
# from the doctor's note onward: who said what, shortened. USAGE: python3 show_after_doctor.py <run folder name> <index>
import json, sys
R = "/mnt/hdd/jonathan/runs/mab"
run, idx = sys.argv[1], int(sys.argv[2])
r = next(x for x in json.load(open(f"{R}/{run}/overall.json"))["custom"]["raw_results"] if x["index"] == idx)
h = r["history"]; d = max([i for i, m in enumerate(h) if "Doctor's decision" in str(m.get("content", ""))] or [0])
print(f"{r['id']} | latest value {r.get('lab_value')} | doctor: {r.get('doctor_decision')} | final status: {r['status']} | final answer: {str(r.get('result'))[:120]!r}")
print(f"messages before the doctor's note: {d}\n")
for n, m in enumerate(h[d:], 1):
    print(f"[{n}] {m.get('actor', m['role'])}: {str(m['content'])[:330].replace(chr(10), ' ')}\n")
