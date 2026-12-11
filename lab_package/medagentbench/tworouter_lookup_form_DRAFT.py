#!/usr/bin/env python3
# tworouter_lookup_form_DRAFT.py v0.2 DRAFT (11 Dec 2026) — for Jonathan's three checks.
# v0.2 (after the smoke of 10:56 with v0.1, 4 instances): the answer form now says that a date or text goes in double
#   quotes (v0.1's "bare values only" made the weak model drop the quotes of a date: FINISH([5.9, 2023-11-09T03:05:00+00:00]),
#   which the checker cannot read); the smoke now takes train and validation instances only.
# CORRECTION 2 of the diagnosis of 11 Dec 08:54 (Jonathan, 10:44: "let's test with two corrections"): when the first
# lookup is escalated to the strong model, the weak model continues from the strong model's result WITH a hand-over
# text — the guideline to use the upstream result and the form of the final answer — as the report after the doctor has
# had since 8 Dec. Until now the weak model continued with no hand-over text (lookup_branches_v01, weak pass).
# What this file does: the WEAK pass only, first lookup only (round 1). The strong model's lookups are the stored ones
# (lookup_branches_v01/strong.jsonl, generator 5e0440c39de2) and are not run again. For every instance whose strong
# turn at round 1 was a lookup, the weak model receives
#     [the task] + [strong model's lookup] + [record system's reply + HANDOVER]   and continues for up to 7 rounds;
# the finished attempt is scored with the benchmark's checker. HANDOVER is added only when the record system answered
# the strong lookup; after a rejected lookup the input is the same as in v01.
# The same text is used for every task (it is not task-specific). Reuses the loop of tworouter_doctor_continuations.py.
# Output: <outdir>/weak.jsonl, one line per instance, written as finished; a finished instance is skipped on a restart.
# USAGE: --dry-run   no model call: prints counts and the exact input for three instances
#        --smoke     4 instances only (outdir + _SMOKE)
import os, sys, json, time, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_doctor_continuations as G
import tworouter_lookup_branches_DRAFT as LB

VERSION = "tworouter_lookup_form v0.2 DRAFT 2026-12-11"
STRONG_LOOKUPS = "/mnt/hdd/jonathan/runs/mab/lookup_branches_v01/strong.jsonl"
GUIDE = (" Guideline: the result of the lookup is provided above. Use that result as it is and do not repeat the lookup."
         " Carry out only what remains of the task.")
FORM  = (" Give the final answer in the form FINISH([value1, value2, ...]): a number as a number without units or symbols,"
         " a date or text in double quotes, and no sentences.")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/mnt/hdd/jonathan/runs/mab/lookup_branches_form_v01")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    W = LB.load_eps(LB.WEAK); data = json.load(open(LB.DATA)); case = {c["id"]: c for c in data}
    split_of = {t["idx"]: t["split"] for t in json.load(open(LB.TABLE))}
    B = [b for b in LB.branches(W, split_of, "all", False) if b[1] == 1]            # first lookup only
    S = {r["index"]: r for r in map(json.loads, open(STRONG_LOOKUPS)) if r["round"] == 1}
    items = []; c = collections.Counter()
    for i, k, prefix in B:
        s = S.get(i)
        if s is None or not s["kind"].startswith("lookup"): c["no stored strong lookup"] += 1; continue
        answered = s["kind"] == "lookup answered"
        hist = prefix + [{"role": "agent", "content": s["action"], "actor": "strong model"},
                         {"role": "user", "content": s["reply"] + (GUIDE + FORM if answered else ""), "actor": "harness"}]
        items.append((i, hist, s["kind"])); c[("test" if split_of[i] == "test" else "train+val") + " | " + s["kind"]] += 1
    print(f"{VERSION} | instances {len(items)} | {dict(sorted(c.items()))}", flush=True)
    print(f"HANDOVER (added after an answered strong lookup):{GUIDE}{FORM}", flush=True)
    if a.dry_run:
        shown = set()
        for i, hist, kind in items:
            task = data[i]["id"].split("_")[0]
            if task in shown or len(shown) >= 3 or (kind != "lookup answered" and len(shown) < 2): continue
            shown.add(task)
            print(f"\n===== index {i} ({data[i]['id']}), strong lookup: {kind}; the weak model receives {len(hist)} messages =====")
            for m in hist:
                x = m["content"]; print(f"[{m['actor']}] {x if len(x) < 900 else x[:350] + ' ... ' + x[-450:]}")
            print(f"[weak model] <- continues here for up to {LB.ROUND_CAP - 1} rounds")
        print("\n[dry-run] OK — no model call, nothing written"); return
    if a.smoke:
        tv = [x for x in items if split_of[x[0]] != "test"]                       # v0.2: the smoke never touches held-out instances
        items = [x for x in tv if data[x[0]]["id"].startswith("task10")][:2] + [x for x in tv if data[x[0]]["id"].startswith("task5")][:1] + tv[:1]
        a.outdir += "_SMOKE"
    os.makedirs(a.outdir, exist_ok=True)
    utils, refsol = G.load_refsol()
    path = f"{a.outdir}/weak.jsonl"
    done = {r["index"] for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    G.MODEL = LB.WEAK_MODEL; G.ACTOR = "weak model"; G.MAX_ROUND_AFTER = LB.ROUND_CAP - 1
    t0 = time.time(); n = collections.Counter()
    with open(path, "a") as f:
        for i, hist, kind in items:
            if i in done: continue
            status, result, rounds, usage = G.continue_episode(hist, utils)
            cid = data[i]["id"]; task = cid.split("_")[0]; ok = False
            if result is not None:
                try: ok = refsol.__dict__[task](case[cid], G.Res([G.Msg(m["role"], m["content"]) for m in hist], result), G.FHIR) is True
                except Exception as e: print(f"refsol error on {cid}: {e}")
            full = status + ("Correct" if ok else "Incorrect") if status == "completed" else status
            f.write(json.dumps({"index": i, "round": 1, "id": cid, "status": full, "result": result, "history": hist,
                                "strong_kind": kind, "continuation_rounds": rounds, "usage": usage}) + "\n"); f.flush()
            n[full] += 1
            if sum(n.values()) % 25 == 0: print(f"{sum(n.values())} instances  {dict(n)}  ({time.time()-t0:.0f}s)", flush=True)
    print("weak pass with hand-over finished:", dict(n), flush=True)
    json.dump({"version": VERSION, "guide": GUIDE, "form": FORM, "strong_lookups": STRONG_LOOKUPS, "instances": len(items), "weak_model": LB.WEAK_MODEL,
               "temperature": G.TEMPERATURE, "max_tokens": G.MAX_TOKENS, "smoke": a.smoke, "time": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(f"{a.outdir}/manifest_weak.json", "w"))
    print(f"wrote {a.outdir}")

if __name__ == "__main__": main()
