#!/usr/bin/env python3
# weak_answer_wins_23Dec.py — v1.0 DRAFT 2026-12-23 (for Jonathan's line-by-line validation)
# READ-ONLY. No model, no GPU, no router, nothing written. Follow-up 1, example 3 (HotpotQA, answering stage).
# QUESTION: on the CURRENT answering models (Llama-3.2-3B weak, Llama-3.1-70B strong), on IDENTICAL retrieved passages,
#   how often is the weak answer right and the strong answer wrong, and what does the strong model answer in those questions?
# INPUTS: the same stored files as weak_retrieval_wins_23Dec.py, plus qa_weak.jsonl and qa_strong.jsonl (the stored answers;
#   key "<question number>|weak" = answer after weak retrieval, "<question number>|strong" = after strong retrieval).
# GROUPS in section B are automatic first sorting only, NOT the final reasons: the reasons need the answers to be read (section C).
#   "answer in the passages" = the gold answer appears in the retrieved passages (lenient whole-word match; not yes / no questions)
#   "strong answer from the passages" = the strong model's stored answer, if 10 words or fewer, appears in the retrieved passages
# USAGE: python3 -I weak_answer_wins_23Dec.py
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


data = json.load(open(DATA))
retr = {"weak": store(RETR_W), "strong": store(RETR_S)}
qa = {"weak model": store(QA_W), "strong model": store(QA_S)}
grid = [json.loads(line) for line in open(GRID)]
test = [g for g in grid if g["split"] == "test"]
assert len(test) == 1481, len(test)
acc = [pct(sum(g["em_standard"][k] for g in test), len(test)) for k in range(4)]
print(f"CHECK held-out test n={len(test)}: {acc[0]:.2f}, {acc[1]:.2f}, {acc[2]:.2f}, {acc[3]:.2f} (registered 50.30, 64.01, 61.78, 76.77)")
assert abs(acc[0] - 50.30) < 0.01 and abs(acc[1] - 64.01) < 0.01 and abs(acc[2] - 61.78) < 0.01 and abs(acc[3] - 76.77) < 0.01, "not the registered figures"
splits = [("all questions", grid)] + [(s, [g for g in grid if g["split"] == s]) for s in sorted({g["split"] for g in grid})]
# em_standard index: after weak retrieval the weak answer is 0 and the strong answer 1; after strong retrieval 2 and 3
RET = (("weak", 0, 1), ("strong", 2, 3))

print("\n=== A. Answering stage alone: the same retrieved passages, weak answering model against strong answering model ===")
for name, G in splits:
    for ret, kw, ks in RET:
        both = sum(1 for g in G if g["em_standard"][kw] and g["em_standard"][ks]); wonly = sum(1 for g in G if g["em_standard"][kw] and not g["em_standard"][ks])
        sonly = sum(1 for g in G if not g["em_standard"][kw] and g["em_standard"][ks]); none = len(G) - both - wonly - sonly
        print(f"A | {name} n={len(G)} | passages from {ret} retrieval | both right {both} | only weak answer right {wonly} ({pct(wonly, len(G)):.1f} %) | only strong answer right {sonly} ({pct(sonly, len(G)):.1f} %) | neither {none}")

wins = []                                                # every (question, retrieval) where only the weak answer is right
for g in grid:
    i = g["idx"]; inst = data[i]
    golds = inst["answers"] if isinstance(inst["answers"], list) else [inst["answers"]]
    for ret, kw, ks in RET:
        if not (g["em_standard"][kw] and not g["em_standard"][ks]): continue
        sel = parse_selection(retr[ret][str(i)], len(inst["ctxs_candidate"]))
        text = " ".join(inst["ctxs_candidate"][k - 1] for k in sel)
        a_s = str(qa["strong model"][f"{i}|{ret}"]); short = len(norm(a_s).split()) <= 10
        wins.append({"idx": i, "split": g["split"], "ret": ret, "golds": golds, "n": len(sel), "yesno": str(golds[0]).strip().lower() in ("yes", "no"),
                     "gold_in": contains(text, golds), "short": short, "ans_in": short and bool(norm(a_s)) and contains(text, [a_s]),
                     "a_w": str(qa["weak model"][f"{i}|{ret}"]), "a_s": a_s})

print("\n=== B. Automatic first sorting of the questions where only the weak answer is right ===")
for name, _ in splits:
    for ret, _, _ in RET:
        W = [w for w in wins if w["ret"] == ret and (name == "all questions" or w["split"] == name)]
        c = {"gold answer is yes / no": 0, "answer not in the passages": 0, "strong answer is long (more than 10 words)": 0,
             "strong answer is another text from the passages": 0, "strong answer is not in the passages": 0}
        for w in W:
            c["gold answer is yes / no" if w["yesno"] else "answer not in the passages" if not w["gold_in"] else "strong answer is long (more than 10 words)" if not w["short"]
              else "strong answer is another text from the passages" if w["ans_in"] else "strong answer is not in the passages"] += 1
        print(f"B | {name} | passages from {ret} retrieval | {len(W)} questions | " + " | ".join(f"{k} {v}" for k, v in c.items()))

print("\n=== C. To read: held-out test, passages from strong retrieval, only the weak answer right; the first 15 by question number ===")
for w in sorted([w for w in wins if w["split"] == "test" and w["ret"] == "strong"], key=lambda w: w["idx"])[:15]:
    print(f"C | question {w['idx']}: {data[w['idx']]['question']}")
    print(f"C |   gold {w['golds']} | passages {w['n']} | answer in the passages: {w['gold_in']} | strong answer in the passages: {w['ans_in']}")
    print(f"C |   weak answer  : {w['a_w'][:200]!r}")
    print(f"C |   strong answer: {w['a_s'][:200]!r}")
