#!/usr/bin/env python3
# weak_answer_wins_groups_23Dec.py — v1.0 DRAFT 2026-12-23 (for Jonathan's line-by-line validation)
# READ-ONLY. No model, no GPU, no router, nothing written. Follow-up 1: a second, fuller look at HotpotQA (answering stage).
# QUESTION: on identical retrieved passages, where only the weak answer (Llama-3.2-3B) is right and the strong answer
#   (Llama-3.1-70B) is scored wrong, WHAT KIND of strong answer is it? Every such question is put in one group, in this order:
#   1 yes / no question        the gold answer is yes or no
#   2 strong model declines    its answer matches the word list DECLINE (the 2Wiki pattern found on 23 Dec)
#   3 same words, rejected     the gold answer is inside the strong answer (or the reverse) by plain containment, yet the
#                              standard scorer said wrong (its rule against "over", "more than", ...)
#   4 near match               at least half of the words are shared with a gold answer (word F1 of 0.5 or more), e.g. "75 miles" / "75 mi"
#   5 partial overlap          some words shared (F1 above 0 and below 0.5)
#   6 different answer         no word shared with any gold answer: the clearest candidates for a real error of the strong model
#   The same groups are computed for the reverse side (only the strong answer right) for comparison.
# Also: the length of the answers of each model, because a scorer that matches short answers more easily could favour one model.
# Helper functions = weak_answer_wins_23Dec.py, unchanged. USAGE: python3 -I weak_answer_wins_groups_23Dec.py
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


DECLINE = re.compile(r"\\b(no (information|answer|data|mention)|not (specified|mentioned|available|applicable|provided|stated|found|given|enough)|"
                     r"insufficient|unknown|cannot|can't|couldn't|could not|unable|unclear|none)\\b", re.I)   # = strong_abstains_2wiki_23Dec.py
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
qa = {"weak": store(QA_W), "strong": store(QA_S)}                   # answering model -> its stored answers
grid = [json.loads(line) for line in open(GRID)]
test = [g for g in grid if g["split"] == "test"]
acc = [pct(sum(g["em_standard"][k] for g in test), len(test)) for k in range(4)]
assert len(test) == 1481 and abs(acc[0] - 50.30) < 0.01 and abs(acc[1] - 64.01) < 0.01 and abs(acc[2] - 61.78) < 0.01 and abs(acc[3] - 76.77) < 0.01, "not the registered figures"
print("CHECK held-out test: the four registered figures reproduced (50.30, 64.01, 61.78, 76.77)")
# em_standard index: after weak retrieval the weak answer is 0 and the strong answer 1; after strong retrieval 2 and 3
RET = (("weak", 0, 1), ("strong", 2, 3))
rows = []                                                           # one row per (question, retrieval choice)
for g in grid:
    i = g["idx"]; inst = data[i]
    golds = inst["answers"] if isinstance(inst["answers"], list) else [inst["answers"]]
    for ret, kw, ks in RET:
        rows.append({"idx": i, "split": g["split"], "ret": ret, "golds": golds, "q": inst["question"], "ok_w": g["em_standard"][kw], "ok_s": g["em_standard"][ks],
                     "a_w": str(qa["weak"][f"{i}|{ret}"]), "a_s": str(qa["strong"][f"{i}|{ret}"])})

print("\n=== A. Length of the answers, in words (all questions, both retrieval choices) ===")
for who, k in (("weak answering model", "a_w"), ("strong answering model", "a_s")):
    L = sorted(len(norm(r[k]).split()) for r in rows)
    print(f"A | {who}: average {sum(L) / len(L):.2f} words | median {L[len(L) // 2]} | more than 5 words: {pct(sum(x > 5 for x in L), len(L)):.1f} % | declines: {pct(sum(bool(DECLINE.search(r[k])) for r in rows), len(rows)):.1f} %")

print("\n=== B. The groups (both retrieval choices together) ===")
for name in ["all questions"] + sorted({r["split"] for r in rows}):
    R = [r for r in rows if name == "all questions" or r["split"] == name]
    for label, W in (("only the weak answer right: kind of STRONG answer", [(r, group(r["a_s"], r["golds"])) for r in R if r["ok_w"] and not r["ok_s"]]),
                     ("only the strong answer right: kind of WEAK answer", [(r, group(r["a_w"], r["golds"])) for r in R if r["ok_s"] and not r["ok_w"]])):
        print(f"B | {name} | {label} | {len(W)} | " + " | ".join(f"{x} {sum(1 for _, y in W if y == x)} ({pct(sum(1 for _, y in W if y == x), len(W)):.0f} %)" for x in GROUPS))

print("\n=== C. To read: held-out test, passages from strong retrieval, only the weak answer right; all of them, by group ===")
W = sorted([(group(r["a_s"], r["golds"]), r) for r in rows if r["split"] == "test" and r["ret"] == "strong" and r["ok_w"] and not r["ok_s"]], key=lambda x: (x[0], x[1]["idx"]))
for gname, r in W:
    print(f"C | {gname} | question {r['idx']} | {r['q'][:150]} | gold {r['golds'][:2]} | weak {r['a_w'][:70]!r} | strong {r['a_s'][:90]!r}")
