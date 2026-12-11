#!/usr/bin/env python3
# tworouter_design_diagnosis.py (11 Dec 2026) — READ-ONLY. Three checks on why the two-router design loses accuracy.
#   CHECK 1  reward of every path, by task (train + validation): is the cheap path rewarded as highly as the accurate one?
#            Shown with the registered reward, without the penalty above always-strong (the hinge), and - where the
#            strong model decides after a strong lookup - with that lookup charged once instead of twice.
#   CHECK 2  tasks 5, 6, 10 (train + validation): the weak model's answer after a strong lookup next to the strong
#            model's own final answer - right value in the wrong form, or wrong value?
#   CHECK 3  the held-out result of a run recomputed from the raw stored outcomes, independently of the read's tallies.
# No model, no GPU, writes nothing.  USAGE: <slr-env python> tworouter_design_diagnosis.py <run folder of the held-out read>
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_design_trainer_DRAFT as D
T = D.T
T.RULER = "lenient"; T.HANDOVER_B = True; T.UNPRICED = False
rho, C_H, C_F = T.load_prices("operating")
rows = T.build_rows(rho, C_H, C_F, True, router2_only=True, report_stage=True, ruler="lenient")
D.extend_rows(rows)
LO = {int(k): v for k, v in json.load(open(D.LOOKUP_OUT)).items()}
tasknum = lambda t: int(str(t).replace("task", ""))

print("\n================ CHECK 1: reward of every path, by task (train + validation, 15 instances per task) ================")
print("path = first lookup > decision > report. cost = AI cost as % of the strong model alone. R = registered reward; "
      "R no hinge = without the penalty above always-strong; R once = strong lookup charged once (only where it is charged twice).")
agg = collections.defaultdict(lambda: collections.Counter())
for sp in ("train", "val"):
    for r in rows[sp]:
        for p, lf in D.tree(r):
            key = (tasknum(r["task"]), f"{lf['lookup'] or 'none'} > {'doctor' if lf['dec'] == 'H' else lf['dec']} > {lf['rep'] or 'none'}")
            a = agg[key]; x = lf["cost"] / r["cs"]; q = lf["q_len"]
            R = D.R_of(r, lf); a["n"] += 1; a["em"] += lf["q_em"]; a["len"] += lf["q_len"]; a["x"] += x; a["R"] += R
            a["Rnh"] += R + T.hinge(x)
            if lf["lookup"] == "S" and lf["dec"] == "S":
                c2 = lf["cost"] - LO[r["idx"]]["units_S_lookup"]; x2 = c2 / r["cs"]
                a["Ronce"] += R + T.hinge(x) - T.hinge(x2) + T.LAMBDA * (x - x2); a["has_once"] += 1
names = {"W": "weak", "S": "strong", "none": "none", "doctor": "doctor"}
for t in sorted({k[0] for k in agg}):
    print(f"\ntask {t}:  path | exact | lenient | cost % | R | R no hinge | R once")
    for (tt, path), a in sorted(((k, v) for k, v in agg.items() if k[0] == t), key=lambda kv: -kv[1]["R"]):
        n = a["n"]; lab = " > ".join(names.get(s, s) for s in path.split(" > "))
        once = f"{a['Ronce'] / n:+.3f}" if a["has_once"] else ""
        print(f"   {lab:28s} | {a['em']:2d} | {a['len']:2d} | {100 * a['x'] / n:5.0f} | {a['R'] / n:+8.3f} | {a['Rnh'] / n:+8.3f} | {once}")

print("\n================ CHECK 2: weak model's answer after a strong lookup, against the strong model's own answer (train + validation) ================")
SOWN = {r["index"]: r for r in json.load(open(T.STRONG))["custom"]["raw_results"]}
def fin(rec):
    a = [m["content"].strip() for m in rec["history"] if m["role"] == "agent" and m["content"].strip().startswith("FINISH")]
    return a[-1][:70] if a else "(no final answer)"
for t in (5, 6, 10):
    c = collections.Counter(); lines = []
    for i, lo in sorted(LO.items()):
        if lo["split"] == "test" or tasknum(lo["tid"].split("_")[0]) != t: continue
        s = SOWN[i]; sok = int(s["status"] == "completedCorrect"); wp = (lo["weak_prepared"] or "(none)").strip().replace("\n", " ")[:70]
        c["n"] += 1; c["strong"] += sok; c["weak_em"] += lo["q_em"]; c["weak_len"] += lo["q_len"]
        lines.append(f"   {lo['tid']:10s} | strong {'right' if sok else 'WRONG'} {fin(s):72s} | weak after strong lookup {'right' if lo['q_em'] else 'WRONG'} {wp}")
    print(f"\ntask {t}: strong alone right {c['strong']} of {c['n']} | weak after strong lookup right {c['weak_em']} exact, {c['weak_len']} lenient")
    print("\n".join(lines))

print("\n================ CHECK 3: the held-out result recomputed from raw stored outcomes ================")
rd = sys.argv[1]
sc = [json.loads(l) for l in open(f"{rd}/test_scores.jsonl")]; res = json.load(open(f"{rd}/test_read_manifest.json"))["results"]
WOWN = {r["index"]: r for r in json.load(open(T.WEAK))["custom"]["raw_results"]}
RO = {x["index"]: x for x in json.load(open(D.REPORT_AFTER_ORDER))["custom"]["raw_results"]}
ok = lambda rec: int(rec["status"] == "completedCorrect")
em = 0; indep = 0; agree = 0; doctor = 0
for s in sc:
    i = s["idx"]
    if s["doctor"]: doctor += 1; em += s["q_em"]; continue        # the doctor's instances come from the tier outcome file; not re-derived here
    if s["decision"] == "W": q = LO[i]["q_em"] if s["first_lookup"] == "S" else ok(WOWN[i])
    elif s["report"] == "W": q = ok(RO[i])
    else: q = ok(SOWN[i])
    indep += 1; agree += int(q == s["q_em"]); em += q
print(f"instances re-derived from raw files: {indep} (agree with the read on {agree}); doctor's instances taken from the read: {doctor}")
print(f"exact accuracy recomputed: {em} of 150 = {100 * em / 150:.2f} %   | the read reported {res['acc_pct_em']} %")
print(f"AI cost: sum of the read's per-instance costs / 150 = {sum(s['ai_cost'] for s in sc) / 150:.1f} | the read reported mean {res['mean_ai_cost']}")
