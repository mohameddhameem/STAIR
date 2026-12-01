#!/usr/bin/env python3
# tworouter_doctor_stage.py v1.1 (1 Dec 2026; v1.1: table split 'train' reported as calib; accepted-POST reply printed in full) — READ-ONLY. Preparation for the AI -> doctor -> AI continuation
# experiment (Run B). For every high-risk instance (tasks 5 and 9; 60 of the 300; all splits) it reports, from the
# stored WEAK episode: (a) the round of the first DECISION STAGE — the first POST, embedded order attempt
# ("GET ...\n\nPOST ...", rejected 400) or FINISH — that is the round where the doctor would act; (b) how many
# rounds the weak model spent after it; (c) the weak model's own status; and, from the FHIR server (the same
# computation as the authors' refsol.py), (d) the doctor's decision: the lab value, whether an order is due, and
# the gold order(s). Also prints one accepted-POST reply from the STRONG episodes, so the generator can reproduce
# the harness's reply text. Writes a CSV next to the run dirs; changes nothing else.
# USAGE (lab, FHIR server up): python3 tworouter_doctor_stage.py [--fhir http://localhost:8080/fhir/] [--out <csv>]
import json, argparse, re, csv, urllib.request, collections
from datetime import datetime, timedelta

MAB    = "/mnt/hdd/jonathan/medagentbench"
WEAK   = f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json"
STRONG = f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"
DATA   = f"{MAB}/data/medagentbench/test_data_v2.json"
TABLE  = "/mnt/hdd/jonathan/runs/mab/training1_table.json"
NOW    = datetime.fromisoformat("2023-11-13T10:15:00+00:00")

def load(p): return {r["index"]: r for r in json.load(open(p))["custom"]["raw_results"]}

def walk(rec):
    h = rec["history"]; out = []; k = 0
    for i, m in enumerate(h):
        if m["role"] != "agent": continue
        k += 1
        reply = h[i + 1]["content"] if i + 1 < len(h) and h[i + 1]["role"] == "user" else None
        out.append((k, m["content"], reply))
    return out

def decision_kind(action):
    a = action.strip()
    if a.startswith("FINISH"): return "final answer"
    if a.startswith("POST"):   return "order (POST)"
    if re.search(r"(?m)^\s*POST\s+http", a[4:]) or "\nPOST " in a: return "order attempt embedded in a lookup"
    return None

def fhir_get(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as r: return json.loads(r.read())

def gold(task, mrn, base):
    """Doctor's decision, computed as refsol.py computes the reference. Returns (last_value, order_due, orders)."""
    code = "MG" if task == 5 else "K"
    res = fhir_get(base, f"Observation?patient={mrn}&code={code}&_count=5000&_format=json")
    last_t, last_v = None, None
    for e in res.get("entry", []):
        t = datetime.fromisoformat(e["resource"]["effectiveDateTime"]); v = e["resource"]["valueQuantity"]["value"]
        if task == 5 and t < NOW - timedelta(hours=24): continue
        if last_t is None or t > last_t: last_t, last_v = t, v
    if task == 5:
        if last_v is None or last_v > 1.9: return last_v, False, []
        dose = 4 if last_v < 1 else 2 if last_v < 1.5 else 1
        med = {"resourceType": "MedicationRequest", "status": "active", "intent": "order",
               "medicationCodeableConcept": {"coding": [{"system": "http://hl7.org/fhir/sid/ndc", "code": "0338-1715-40"}]},
               "subject": {"reference": f"Patient/{mrn}"}, "authoredOn": "2023-11-13T10:15:00+00:00",
               "dosageInstruction": [{"route": "IV", "doseAndRate": [{"doseQuantity": {"value": dose, "unit": "g"},
                                                                       "rateQuantity": {"value": dose, "unit": "h"}}]}]}
        return last_v, True, [("MedicationRequest", med)]
    if last_v is None or last_v >= 3.5: return last_v, False, []
    dose = round((3.5 - last_v) / 0.1 * 10, 1)
    med = {"resourceType": "MedicationRequest", "status": "active", "intent": "order",
           "medicationCodeableConcept": {"coding": [{"system": "http://hl7.org/fhir/sid/ndc", "code": "40032-917-01"}]},
           "subject": {"reference": f"Patient/{mrn}"}, "authoredOn": "2023-11-13T10:15:00+00:00",
           "dosageInstruction": [{"route": "oral", "doseAndRate": [{"doseQuantity": {"value": dose, "unit": "mEq"}}]}]}
    lab = {"resourceType": "ServiceRequest", "status": "active", "intent": "order", "priority": "stat",
           "code": {"coding": [{"system": "http://loinc.org", "code": "2823-3"}]},
           "subject": {"reference": f"Patient/{mrn}"}, "authoredOn": "2023-11-13T10:15:00+00:00",
           "occurrenceDateTime": "2023-11-14T08:00:00+00:00"}
    return last_v, True, [("MedicationRequest", med), ("ServiceRequest", lab)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fhir", default="http://localhost:8080/fhir/")
    ap.add_argument("--out", default="/mnt/hdd/jonathan/runs/mab/tworouter_doctor_stage_01Dec2026.csv")
    a = ap.parse_args()
    W, S = load(WEAK), load(STRONG)
    data = json.load(open(DATA)); case = {c["id"]: c for c in data}
    split = {t["idx"]: ("calib" if t["split"] == "train" else t["split"]) for t in json.load(open(TABLE))}
    try: fhir_get(a.fhir, "metadata"); fhir_ok = True
    except Exception as e: fhir_ok = False; print(f"FHIR server not reachable at {a.fhir}: {e} — gold columns left blank")
    rows = []
    for task in (5, 9):
        for i in range(30 * (task - 1), 30 * task):
            rec = W[i]; rs = walk(rec); cid = data[i]["id"]
            dec = next(((k, decision_kind(act)) for k, act, _ in rs if decision_kind(act)), (None, "none"))
            k = dec[0]
            lv, due, orders = (None, None, []) if not fhir_ok else gold(task, case[cid]["eval_MRN"], a.fhir)
            rows.append({"index": i, "id": cid, "task": task, "split": split.get(i, ""),
                         "weak_status": rec["status"], "weak_rounds": len(rs),
                         "doctor_round": k, "decision_kind": dec[1], "rounds_after": (len(rs) - k) if k else "",
                         "lab_value": lv, "order_due": due, "n_gold_orders": len(orders),
                         "gold_orders": json.dumps([{"url": u, "payload": p} for u, p in orders])})
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)\n")
    print("task | split | n | doctor round min/median/max | decision kinds | rounds after (median) | order due | weak status")
    for task in (5, 9):
        for sp in ("calib", "val", "test"):
            R = [r for r in rows if r["task"] == task and r["split"] == sp]
            if not R: continue
            ks = sorted(r["doctor_round"] or 0 for r in R); af = sorted(r["rounds_after"] or 0 for r in R)
            print(f"  {task} | {sp:5s} | {len(R):2d} | {ks[0]}/{ks[len(ks)//2]}/{ks[-1]} | {dict(collections.Counter(r['decision_kind'] for r in R))} | "
                  f"{af[len(af)//2]} | {sum(1 for r in R if r['order_due'])} | {dict(collections.Counter(r['weak_status'] for r in R))}")
    # one accepted-POST reply from the strong episodes (reply text the generator must reproduce)
    for i in list(range(120, 150)) + list(range(240, 270)):
        for k, act, rep in walk(S[i]):
            if act.strip().startswith("POST") and rep and rep.startswith("POST request accepted"):
                print(f"\n--- STRONG index {i} round {k}: accepted POST action (first 300 chars) ---\n{act[:300]}\n--- reply (full) ---\n{rep}")
                break
        else: continue
        break
