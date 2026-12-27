#!/usr/bin/env python3
# twowiki_heldout_readout_27Dec.py -- v1.0 DRAFT 2026-12-27 (for Jonathan's line-by-line validation)
# READ-ONLY readout of the 2Wiki routers on the HELD-OUT TEST (test600). No model, no GPU, nothing written.
# It reads the router probabilities stored at each router's own held-out read and the stored outcomes and token counts of
# the four routes, and reports every router at ONE fixed rule, the 0.5 threshold at both stages (as on HotpotQA), as
#   accuracy @ token price cost / FLOP cost, both WITH router, as % of always strong alone,
# on the 600 held-out questions and on the 500 of them that AgentTTS's code generates (positions 100 to 599; the set of
# the AgentTTS (reproduced) figure, used for the slide since 11 Nov).
# Built from twowiki_pair_test_readout.py (run 12 Nov): the same stored files, the same costs per question (tokens measured
# for every call), the same weak-first accounting. Added: the token price, the router's own cost, the fixed routes, the
# 0.5 rule for every router, the 500-question view, a MEAN line per three seeds. Removed: the thresholds chosen on
# validation, the non-inferiority test, the output file.
# COST per question, EVALUATION ACCOUNTING (everything that ran is counted, weak model first at every stage):
#   weak retrieval -> weak answer:      weak retrieval + weak answer
#   weak retrieval -> strong answer:    + strong answer
#   strong retrieval -> weak answer:    weak retrieval + strong retrieval + weak answer
#   strong retrieval -> strong answer:  + strong answer
#   FLOP: AgentTTS units of each call (model size x measured tokens). Token price: each call's units x (price / size)
#   relative to the strong retrieval model: 2.5714 (Qwen2.5-7B, 0.30), 1.0 (Qwen2.5-72B, 1.20), 1.2 (Llama-3.2-3B, 0.06),
#   0.7543 (Llama-3.1-70B, 0.88). Always strong alone = strong retrieval + strong answer = 100 %.
# ROUTER cost: the tokens of its two calls per question (stored by the store of 27 Dec as "ntok"), 1.5B parameters, price
#   0.10: x 4.0 by price. Routers read in November have no stored token counts: the counts of a router with the same
#   router prompt are used (the prompt does not depend on the router).
# Checks (the script stops if they are not reproduced; all from the reads of 11 and 12 Nov): on the 600, always strong
#   65.83, always weak 28.17 at 9.6 % by FLOP; on the 500, always strong 65.80.
# USAGE (slr-env python): twowiki_heldout_readout_27Dec.py
import csv, json, os, importlib.util

_spec = importlib.util.spec_from_file_location("stair_cost", "/mnt/hdd/jonathan/STAIR/common/stair_common/cost.py")
_cost = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_cost)
units = _cost.units

S5 = "/mnt/hdd/jonathan/runs/twowiki"
L = os.path.join(S5, "labels6000_merged", "test600")
NEW = os.path.join(S5, "test600_scores_27Dec")
N = 600
P = {"retr": {"W": 7.0, "S": 72.0}, "qa": {"W": 3.0, "S": 70.0}, "router": 1.5}                      # billions of parameters
PRICE = {"retr": {"W": 0.30, "S": 1.20}, "qa": {"W": 0.06, "S": 0.88}, "router": 0.10}               # USD per million tokens (Together AI)
_ref = PRICE["retr"]["S"] / P["retr"]["S"]
FP = {k: {w: (PRICE[k][w] / P[k][w]) / _ref for w in "WS"} for k in ("retr", "qa")}; FP_ROUTER = (PRICE["router"] / P["router"]) / _ref
print("price factors:", {k: {w: round(v, 4) for w, v in FP[k].items()} for k in FP}, "| router", round(FP_ROUTER, 4))
assert [round(FP["retr"]["W"], 4), round(FP["qa"]["W"], 4), round(FP["qa"]["S"], 4), round(FP_ROUTER, 4)] == [2.5714, 1.2, 0.7543, 4.0]
CELLS = ["WW", "WS", "SW", "SS"]
# row -> (folder of its stored scores, retrieval file, answering file, router prompt, group for the MEAN line)
ROUTERS = [(f"GRPO (Reward), trained with the Together AI prices, seed {s}", NEW, f"ret_grpo_fresh_objective_together_s{s}.jsonl", f"qa_grpo_fresh_objective_together_s{s}.jsonl", "reward",
            "GRPO (Reward), trained with the Together AI prices") for s in (17, 18, 19)]
ROUTERS += [("GRPO (Reward), trained with the FLOP cost, seed 17", f"{S5}/grpo_2w_fresh_test600", "ret_scores.jsonl", "qa_scores.jsonl", "reward", "GRPO (Reward), trained with the FLOP cost")]
ROUTERS += [(f"GRPO (Reward), trained with the FLOP cost, seed {s}", NEW, f"ret_grpo_fresh_objective_flop_s{s}.jsonl", f"qa_grpo_fresh_objective_flop_s{s}.jsonl", "reward",
             "GRPO (Reward), trained with the FLOP cost") for s in (18, 19)]
ROUTERS += [("SFT (label)", f"{S5}/sft_2w_pair/test600", "ret_scores.jsonl", "qa_scores.jsonl", "sft", None),
            ("SFT (label) + Reward, trained with the FLOP cost", f"{S5}/reward_2w_pair/test600", "ret_scores.jsonl", "qa_scores.jsonl", "sft", None),
            ("SFT (label) + Reward, trained with the Together AI prices", NEW, "ret_reward_together_s17.jsonl", "qa_reward_together_s17.jsonl", "sft", None),
            ("SFT(Label) + GRPO(Reward), trained with the FLOP cost", f"{S5}/grpo_2w_warm_sft_ep3_standard/test600", "ret_scores.jsonl", "qa_scores.jsonl", "sft", None),
            ("SFT(Label) + GRPO(Reward), trained with the Together AI prices", NEW, "ret_grpo_warm_sft_together_s17.jsonl", "qa_grpo_warm_sft_together_s17.jsonl", "sft", None)]


def store(name):
    d = {}
    for line in open(os.path.join(L, name + ".jsonl"), encoding="utf-8"):
        if line.strip():
            r = json.loads(line); d[r["k"]] = r["v"] if "v" in r else r
    return d


ver = {}
for r in csv.DictReader(open(os.path.join(L, "scores_cells_per_instance.csv"))):
    ver.setdefault(int(r["idx"]), {})[r["cell"]] = int(float(r["lenient"]))
mr = {w: store(f"meta_retr_{'weak' if w == 'W' else 'strong'}") for w in "WS"}
mq = {w: store(f"meta_qa_{'weak' if w == 'W' else 'strong'}") for w in "WS"}
rows = []
for i in range(N):
    r = {w: units(P["retr"][w], mr[w][str(i)]["n_in"], mr[w][str(i)]["n_out"]) for w in "WS"}                 # retrieval by the weak / strong model
    q = {(a, b): units(P["qa"][a], mq[a][f"{i}|{'weak' if b == 'W' else 'strong'}"]["n_in"], mq[a][f"{i}|{'weak' if b == 'W' else 'strong'}"]["n_out"])
         for a in "WS" for b in "WS"}                                                                            # answer by model a after retrieval b
    def tot(x, kind):      # x: list of (stage, model, units) -> units by FLOP or by price
        return sum(u * (FP[st][m] if kind == "price" else 1.0) for st, m, u in x)
    route = [[("retr", "W", r["W"]), ("qa", "W", q["W", "W"])],
             [("retr", "W", r["W"]), ("qa", "W", q["W", "W"]), ("qa", "S", q["S", "W"])],
             [("retr", "W", r["W"]), ("retr", "S", r["S"]), ("qa", "W", q["W", "S"])],
             [("retr", "W", r["W"]), ("retr", "S", r["S"]), ("qa", "W", q["W", "S"]), ("qa", "S", q["S", "S"])]]      # weak first
    alone = [[("retr", "W", r["W"]), ("qa", "W", q["W", "W"])], [("retr", "W", r["W"]), ("qa", "S", q["S", "W"])],
             [("retr", "S", r["S"]), ("qa", "W", q["W", "S"])], [("retr", "S", r["S"]), ("qa", "S", q["S", "S"])]]      # fixed routes: the two models only
    rows.append({"idx": i, "em": [ver[i][c] for c in CELLS],
                 "flop": [tot(x, "flop") for x in route], "price": [tot(x, "price") for x in route],
                 "aflop": [tot(x, "flop") for x in alone], "aprice": [tot(x, "price") for x in alone]})
assert len(rows) == N and all(len(ver[i]) == 4 for i in range(N))


def load(folder, rf, qf):
    ret, qa, nt = {}, {}, {}
    for r in map(json.loads, open(os.path.join(folder, rf))): ret[r["idx"]] = r["pW"]; nt[(r["idx"], "ret")] = r.get("ntok")
    for r in map(json.loads, open(os.path.join(folder, qf))): qa[(r["idx"], r["ret_choice"])] = r["pW"]; nt[(r["idx"], r["ret_choice"])] = r.get("ntok")
    assert len(ret) == N and len(qa) == 2 * N, (folder, len(ret), len(qa))
    return ret, qa, nt


NTOK = {}      # router prompt -> token counts per call, from the first router of 27 Dec with that prompt
for name, folder, rf, qf, prompt, grp in ROUTERS:
    if folder == NEW and prompt not in NTOK and os.path.exists(os.path.join(folder, rf)) and os.path.exists(os.path.join(folder, qf)):
        NTOK[prompt] = load(folder, rf, qf)[2]
        print(f"router tokens per call, {prompt} router prompt (mean over the 600): retrieval {sum(NTOK[prompt][(i, 'ret')] for i in range(N)) / N:.0f}, "
              f"answering after weak retrieval {sum(NTOK[prompt][(i, 'W')] for i in range(N)) / N:.0f}, after strong retrieval {sum(NTOK[prompt][(i, 'S')] for i in range(N)) / N:.0f}")

for label, sub in (("600 held-out questions", rows), ("500 questions (positions 100 to 599, the AgentTTS set)", rows[100:])):
    n = len(sub); css_f = sum(g["aflop"][3] for g in sub) / n; css_p = sum(g["aprice"][3] for g in sub) / n
    ss = 100 * sum(g["em"][3] for g in sub) / n; ww = 100 * sum(g["em"][0] for g in sub) / n; wwf = 100 * sum(g["aflop"][0] for g in sub) / n / css_f
    print(f"=== {label} | always strong {ss:.2f} @ 100 / 100 | always strong costs {css_f:.1f} units per question by FLOP")
    if n == 600: assert abs(ss - 65.83) < 0.01 and abs(ww - 28.17) < 0.01 and abs(wwf - 9.6) < 0.06, (ss, ww, wwf)
    else: assert abs(ss - 65.80) < 0.01, ss
    for k, nm in enumerate(("Always weak (weak retrieval, weak answer)", "Weak retrieval, strong answer", "Strong retrieval, weak answer", "Always strong (strong retrieval, strong answer)")):
        print(f"FIXED {n} | {nm} | {100 * sum(g['em'][k] for g in sub) / n:.2f} @ {100 * sum(g['aprice'][k] for g in sub) / n / css_p:.1f} / {100 * sum(g['aflop'][k] for g in sub) / n / css_f:.1f}")
    print(f"TABLE {n} | accuracy @ token price cost / FLOP cost, both with router, % of always strong | 0.5 threshold at both stages")
    GROUP = {}
    for name, folder, rf, qf, prompt, grp in ROUTERS:
        if not (os.path.exists(os.path.join(folder, rf)) and os.path.exists(os.path.join(folder, qf))):
            print(f"TABLE {n} | {name} | no stored held-out scores"); continue
        ret, qa, nt = load(folder, rf, qf)
        if nt[(0, "ret")] is None: nt = NTOK.get(prompt)                     # a November read: token counts of the same router prompt
        got = cf = cp = rtok = 0.0; cells = [0, 0, 0, 0]
        for g in sub:
            i = g["idx"]
            if ret[i] >= 0.5: c = 0 if qa[(i, "W")] >= 0.5 else 1
            else:             c = 2 if qa[(i, "S")] >= 0.5 else 3
            got += g["em"][c]; cf += g["flop"][c]; cp += g["price"][c]; cells[c] += 1
            if nt: rtok += nt[(i, "ret")] + nt[(i, "W" if c < 2 else "S")]
        acc, f, p = 100 * got / n, 100 * cf / n / css_f, 100 * cp / n / css_p
        ru = units(P["router"], rtok / n, 0); rf_pct, rp_pct = 100 * ru / css_f, 100 * ru * FP_ROUTER / css_p
        share = ", ".join(f"{a} {100 * b / n:.1f}" for a, b in zip(("weak→weak", "weak→strong", "strong→weak", "strong→strong"), cells))
        if nt:
            print(f"TABLE {n} | {name} | {acc:.2f} @ {p + rp_pct:.1f} / {f + rf_pct:.1f} | without router {p:.1f} / {f:.1f} | router {rp_pct:.1f} / {rf_pct:.1f} ({rtok / n:.0f} tokens) | routes %: {share}")
            if grp: GROUP.setdefault(grp, []).append((acc, p + rp_pct, f + rf_pct))
        else:
            print(f"TABLE {n} | {name} | {acc:.2f} @ router NOT counted (no token counts yet) | without router {p:.1f} / {f:.1f} | routes %: {share}")
    for grp, v in GROUP.items():
        m = [sum(x[k] for x in v) / len(v) for k in range(3)]
        print(f"MEAN {n} | {grp} | {len(v)} seed(s) | {m[0]:.2f} @ {m[1]:.1f} / {m[2]:.1f}")
