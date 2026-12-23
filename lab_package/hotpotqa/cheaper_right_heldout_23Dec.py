#!/usr/bin/env python3
# cheaper_right_heldout_23Dec.py — v1.0 DRAFT 2026-12-23 (for Jonathan's line-by-line validation)
# READ-ONLY. No model, no GPU, no router, nothing written. Validation of claim 3 of follow-up 1:
#   "HotpotQA: a cheaper choice is right on a few percent of questions, about half of it scoring and the rest unrelated errors."
# It gives (A) the exact count on the held-out test of questions where ALWAYS STRONG is wrong and at least one cheaper route is
#   right, and which routes; (B) the automatic group of the always-strong answer for each; (C) EVERY such question on one line,
#   with the answers of all four routes, so that all of them (not a sample) can be read and checked in Excel.
# Routes: WW always weak; WS weak retrieval + strong answer; SW strong retrieval + weak answer; SS always strong.
# Helper functions and groups = weak_answer_wins_groups_23Dec.py, unchanged. USAGE: python3 -I cheaper_right_heldout_23Dec.py
import json, os, re, string

B = "/mnt/hdd/jonathan/runs/config_b"
GRID, RETR_W, RETR_S, QA_W, QA_S = f"{B}/router_data_standard.jsonl", f"{B}/retr_weak.jsonl", f"{B}/retr_strong.jsonl", f"{B}/qa_weak.jsonl", f"{B}/qa_strong.jsonl"
DATA = "/mnt/hdd/jonathan/data/tts_test.json"


def parse_selection(txt, n_refs):                                   # = run_labels4.parse_selection, verbatim
    part = txt.split('Selected references')[-1] if 'Selected references' in txt else txt
    nums = [int(x) for x in re.findall(r'\[(\d+)\]', part)]
    return sorted(set(n for n in nums if 1 <= n <= n_refs))


def norm(s):                                                        # = configb_build_ret_labels.norm, verbatim
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def contains(text, golds):                                          # = configb_build_ret_labels.contains, verbatim
    nt = norm(text)
    return any(re.search(r"(?<!\w)" + re.escape(norm(g)) + r"(?!\w)", nt) for g in golds if norm(g))


def store(path):                                                    # key -> stored model output
    d = {}
    for line in open(path):
        r = json.loads(line); d[str(r["k"])] = r["v"]
    return d


def pct(a, b):
    return 100 * a / b if b else float("nan")


DECLINE = re.compile(r"\b(no (information|answer|data|mention)|not (specified|mentioned|available|applicable|provided|stated|found|given|enough)|"
                     r"insufficient|unknown|cannot|can't|couldn't|could not|unable|unclear|none)\b", re.I)   # = strong_abstains_2wiki_23Dec.py
GROUPS = ["1 yes / no question", "2 other model declines", "3 same words, rejected by the scorer", "4 near match", "5 partial overlap", "6 different answer"]


def f1(a, g):                                                       # word-level F1 between an answer and one gold answer
    A, G = norm(a).split(), norm(g).split()
    common = sum(min(A.count(w), G.count(w)) for w in set(A))
    return 0.0 if not common else 2 * common / (len(A) + len(G))


def group(ans, golds):                                              # the group of a WRONG answer `ans`
    if str(golds[0]).strip().lower() in ("yes", "no"): return GROUPS[0]
    if DECLINE.search(ans) or not ans.strip(): return GROUPS[1]
    if contains(ans, golds) or (norm(ans) and any(contains(g, [ans]) for g in golds)): return GROUPS[2]
    best = max(f1(ans, g) for g in golds)
    return GROUPS[3] if best >= 0.5 else GROUPS[4] if best > 0 else GROUPS[5]


data = json.load(open(DATA))
qa_w, qa_s = store(QA_W), store(QA_S)
grid = [json.loads(line) for line in open(GRID)]
test = [g for g in grid if g["split"] == "test"]
acc = [pct(sum(g["em_standard"][k] for g in test), len(test)) for k in range(4)]
assert len(test) == 1481 and abs(acc[0] - 50.30) < 0.01 and abs(acc[1] - 64.01) < 0.01 and abs(acc[2] - 61.78) < 0.01 and abs(acc[3] - 76.77) < 0.01, "not the registered figures"
print("CHECK held-out test: the four registered figures reproduced (50.30, 64.01, 61.78, 76.77)")
NAMES = ["WW", "WS", "SW", "SS"]                                    # the order of em_standard

print("\n=== A. Always strong wrong, at least one cheaper route right ===")
for name in ["test"] + sorted({g["split"] for g in grid} - {"test"}):
    G = [g for g in grid if g["split"] == name]
    C = [g for g in G if not g["em_standard"][3] and any(g["em_standard"][:3])]
    only_ss = sum(1 for g in G if g["em_standard"][3] and not any(g["em_standard"][:3]))
    combo = {}
    for g in C:
        k = "+".join(NAMES[x] for x in range(3) if g["em_standard"][x]); combo[k] = combo.get(k, 0) + 1
    print(f"A | {name} n={len(G)} | always strong right {sum(g['em_standard'][3] for g in G)} | at least one route right {sum(any(g['em_standard']) for g in G)} ({pct(sum(any(g['em_standard']) for g in G), len(G)):.2f} %)"
          f" | always strong wrong and a cheaper route right {len(C)} ({pct(len(C), len(G)):.1f} %) | only always strong right {only_ss} ({pct(only_ss, len(G)):.1f} %)")
    print(f"A | {name} | which cheaper routes are right: " + ", ".join(f"{k} {v}" for k, v in sorted(combo.items(), key=lambda x: -x[1])))

C = sorted([g for g in test if not g["em_standard"][3] and any(g["em_standard"][:3])], key=lambda g: g["idx"])
print("\n=== B. Held-out test: automatic group of the always-strong answer ===")
rows = []
for g in C:
    i = g["idx"]; inst = data[i]
    golds = inst["answers"] if isinstance(inst["answers"], list) else [inst["answers"]]
    ans = {"WW": str(qa_w[f"{i}|weak"]), "WS": str(qa_s[f"{i}|weak"]), "SW": str(qa_w[f"{i}|strong"]), "SS": str(qa_s[f"{i}|strong"])}
    rows.append((g, inst, golds, ans, group(ans["SS"], golds)))
print(f"B | {len(rows)} questions | " + " | ".join(f"{x} {sum(1 for r in rows if r[4] == x)}" for x in GROUPS))

print("\n=== C. Held-out test: every such question (R = scored right, x = scored wrong) ===")
for g, inst, golds, ans, grp in rows:
    line = " || ".join(f"{n} {'R' if g['em_standard'][k] else 'x'} {ans[n][:80]!r}" for k, n in enumerate(NAMES))
    print(f"C || {g['idx']} || {grp} || {inst['question'][:220]} || gold {golds[:2]} || {line}")
