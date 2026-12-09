#!/usr/bin/env python3
# tworouter_report_after_order_DRAFT.py v0.1 DRAFT (9 Dec 2026) — experiment 2 of the plan; for Jonathan's three checks;
# nothing has been run with it.
# Purpose (design of 9 Dec: Router 1 routes every stage except the decision stage, so also the REPORT): the outcome of
#   "the strong model takes the decision stage (it places the order), then the WEAK model writes the report from the
#    upstream results" — weak model first at the report stage; Router 1 then keeps it or escalates to the strong model
#   (whose own report is its stored final answer, so that side needs no new run).
# For every instance whose stored STRONG attempt places at least one order (POST) and then finishes:
#   the weak model receives the strong model's transcript up to its last accepted order — the task, the strong model's
#   lookups WITH their results, and the order(s): upstream results only, no failed attempts — plus the registered
#   guideline (tworouter_doctor_continuations v0.9.2, unchanged text); on tasks 5 and 9 also the registered answer form.
#   It then continues under the harness's own rules (same loop as the hand-over runs) and the finished task is scored
#   by the benchmark's checker.
# Writes <outdir>/overall.json (refuses an existing folder). USAGE:
#   --dry-run            no model calls: counts by task and split, and the exact input for two instances
#   --smoke              4 instances
#   --split trainval | test | all    (default all)
import os, sys, json, time, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_doctor_continuations as G            # chat(), continue_episode(), load_refsol(), Msg, Res, texts

VERSION = "tworouter_report_after_order v0.1 DRAFT 2026-12-09"
TABLE   = os.environ.get("RO_TABLE", "/mnt/hdd/jonathan/runs/mab/training1_table.json")
STRONG  = os.environ.get("RO_STRONG", "/mnt/hdd/jonathan/medagentbench/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json")
DATA    = os.environ.get("RO_DATA", G.DATA)
LAB     = {5: "magnesium", 9: "potassium"}
ROUND_CAP = 8

def build(split_of, data, which):
    """One item per instance whose strong attempt orders and then finishes: (index, task, transcript for the weak model, rounds used)."""
    strong = {r["index"]: r for r in json.load(open(STRONG))["custom"]["raw_results"]}
    out = []
    for i in sorted(strong):
        sp = split_of[i]
        if which == "trainval" and sp == "test": continue
        if which == "test" and sp != "test": continue
        h = strong[i]["history"]; ag = [p for p, m in enumerate(h) if m["role"] == "agent"]
        posts = [p for p in ag if h[p]["content"].strip().startswith("POST")]
        if not posts or not h[ag[-1]]["content"].strip().startswith("FINISH") or ag[-1] < posts[-1]: continue
        last = posts[-1]
        if last + 1 >= len(h) or h[last + 1]["role"] != "user": continue            # the harness's reply to the last order
        task = int(data[i]["id"].split("_")[0][4:])
        prefix = [dict(m, actor=("strong model" if m["role"] == "agent" else "harness")) for m in h[:last + 2]]
        tail = G.HANDOVER_GUIDE + (G.HANDOVER_FORM.format(lab=LAB[task]) if task in LAB else "")
        prefix[-1] = dict(prefix[-1], content=prefix[-1]["content"] + tail)
        rounds_used = sum(1 for p in ag if p <= last)
        out.append((i, task, prefix, rounds_used, h[ag[-1]]["content"]))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["trainval", "test", "all"])
    ap.add_argument("--outdir", default="/mnt/hdd/jonathan/runs/mab/report_after_order_weak_v01")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    data = json.load(open(DATA)); case = {c["id"]: c for c in data}
    split_of = {t["idx"]: t["split"] for t in json.load(open(TABLE))}
    B = build(split_of, data, a.split)
    by = collections.Counter((t, "test" if split_of[i] == "test" else "train+val") for i, t, _, _, _ in B)
    print(f"{VERSION} | split {a.split} | instances where the strong model orders and then finishes: {len(B)} | by (task, split): {dict(sorted(by.items()))}")
    if a.dry_run:
        shown = set()
        for i, task, prefix, used, sfin in B:
            if task in shown or len(shown) >= 2: continue
            shown.add(task)
            print(f"\n===== index {i} ({data[i]['id']}): the weak model receives {len(prefix)} messages; rounds already used {used}; it may use {ROUND_CAP - used} =====")
            for m in prefix: print(f"[{m['actor']}] {m['content'][:500]}{' ...' if len(m['content']) > 500 else ''}")
            print(f"[weak model] <- writes the report here. (The strong model's own report was: {sfin[:120]})")
        print("\n[dry-run] OK — nothing written"); return
    if a.smoke: B = B[:2] + B[-2:]; a.outdir += "_SMOKE"
    assert not os.path.exists(a.outdir), f"{a.outdir} exists - refusing to overwrite"
    os.makedirs(a.outdir)
    utils, refsol = G.load_refsol()
    G.MODEL = a.model; G.ACTOR = "weak model"
    results = []; c = collections.Counter(); t0 = time.time()
    for i, task, prefix, used, sfin in B:
        G.MAX_ROUND_AFTER = ROUND_CAP - used
        if G.MAX_ROUND_AFTER > 0: status, result, rounds, usage = G.continue_episode(prefix, utils)
        else: status, result, rounds, usage = "task limit reached", None, 0, []
        cid = data[i]["id"]; ok = False
        if result is not None:
            try: ok = refsol.__dict__[f"task{task}"](case[cid], G.Res([G.Msg(m["role"], m["content"]) for m in prefix], result), G.FHIR) is True
            except Exception as e: print(f"refsol error on {cid}: {e}")
        status_full = status + ("Correct" if ok else "Incorrect") if status == "completed" else status
        results.append({"index": i, "id": cid, "status": status_full, "result": result, "history": prefix, "rounds_after": rounds,
                        "usage": usage, "strong_report": sfin, "rounds_before": used})
        c[(f"task{task}", status_full)] += 1
        print(f"{cid}: {status_full}  rounds {rounds}  answer {str(result)[:80]!r}  ({time.time()-t0:.0f}s)", flush=True)
    json.dump({"custom": {"raw_results": results}, "version": VERSION, "model": a.model, "split": a.split,
               "guideline": G.HANDOVER_GUIDE, "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f"{a.outdir}/overall.json", "w"))
    print("\nsummary (task, status): count")
    for k in sorted(c): print(f"  {k}: {c[k]}")
    print(f"wrote {a.outdir}/overall.json")

if __name__ == "__main__": main()
