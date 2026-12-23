#!/usr/bin/env python3
# weak_retrieval_wins_23Dec.py — v1.0 DRAFT 2026-12-23 (for Jonathan's line-by-line validation)
# READ-ONLY. No model, no GPU, no router, nothing written. Follow-up 1, example 2 (HotpotQA, retrieval stage).
# QUESTION: on the CURRENT models (retrieval Qwen2.5-7B weak / 72B strong; answering Llama-3.2-3B weak / 3.1-70B strong),
#   does weak retrieval beat strong retrieval when the weak retriever keeps more than 20 of the 100 passages, and is the
#   reason that the strong retriever dropped the passage that holds the answer?
# INPUTS (stored outcomes of the four fixed routes, the same files as every HotpotQA readout):
#   router_data_standard.jsonl  per question: idx, split, em_standard = [weak+weak, weak+strong, strong+weak, strong+strong]
#   retr_weak.jsonl, retr_strong.jsonl   the stored output of each retriever (the passages it selected)
#   qa_strong.jsonl             the stored answers of the strong answering model (used only to print the examples)
#   tts_test.json               question, gold answers, the 100 candidate passages
# "retrieved references" = the passages a retriever selected. "Holds the answer" = a gold answer appears in the text of
#   the selected passages (lenient whole-word match, the function of configb_build_ret_labels.py). This is not meaningful
#   for yes / no questions, so it is computed on the other questions only.
# USAGE: python3 -I weak_retrieval_wins_23Dec.py
import json, os, re, string

B = "/mnt/hdd/jonathan/runs/config_b"
GRID, RETR_W, RETR_S, QA_S = f"{B}/router_data_standard.jsonl", f"{B}/retr_weak.jsonl", f"{B}/retr_strong.jsonl", f"{B}/qa_strong.jsonl"
DATA = "/mnt/hdd/jonathan/data/tts_test.json"
BANDS = [("0", 0, 0), ("1 to 5", 1, 5), ("6 to 10", 6, 10), ("11 to 20", 11, 20), ("more than 20", 21, 10**9)]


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
rw, rs = store(RETR_W), store(RETR_S)
qa_s = store(QA_S) if os.path.exists(QA_S) else None
rows = []
for line in open(GRID):
    g = json.loads(line); i = g["idx"]; inst = data[i]
    golds = inst["answers"] if isinstance(inst["answers"], list) else [inst["answers"]]
    n = len(inst["ctxs_candidate"])
    sw, ss = parse_selection(rw[str(i)], n), parse_selection(rs[str(i)], n)
    yesno = str(golds[0]).strip().lower() in ("yes", "no")
    rows.append({"idx": i, "split": g["split"], "em": g["em_standard"], "nw": len(sw), "ns": len(ss), "yesno": yesno, "golds": golds,
                 "covw": contains(" ".join(inst["ctxs_candidate"][k - 1] for k in sw), golds),
                 "covs": contains(" ".join(inst["ctxs_candidate"][k - 1] for k in ss), golds)})

test = [r for r in rows if r["split"] == "test"]
assert len(test) == 1481, len(test)
acc = [pct(sum(r["em"][k] for r in test), len(test)) for k in range(4)]
print(f"CHECK held-out test n={len(test)}: weak+weak {acc[0]:.2f}, weak retrieval+strong answer {acc[1]:.2f}, strong retrieval+weak answer {acc[2]:.2f}, strong+strong {acc[3]:.2f}")
assert abs(acc[0] - 50.30) < 0.01 and abs(acc[1] - 64.01) < 0.01 and abs(acc[2] - 61.78) < 0.01 and abs(acc[3] - 76.77) < 0.01, "not the registered figures"

splits = [("all questions", rows)] + [(s, [r for r in rows if r["split"] == s]) for s in sorted({r["split"] for r in rows})]

print("\n=== A. Retrieval stage alone: the same answering model, weak retrieval against strong retrieval ===")
for name, R in splits:
    for label, kw, ks in (("strong answering model", 1, 3), ("weak answering model", 0, 2)):
        both = sum(1 for r in R if r["em"][kw] and r["em"][ks]); wonly = sum(1 for r in R if r["em"][kw] and not r["em"][ks])
        sonly = sum(1 for r in R if not r["em"][kw] and r["em"][ks]); none = len(R) - both - wonly - sonly
        print(f"A | {name} n={len(R)} | {label} | both right {both} | only weak retrieval right {wonly} ({pct(wonly, len(R)):.1f} %) | only strong retrieval right {sonly} ({pct(sonly, len(R)):.1f} %) | neither {none}")

print("\n=== B. By the number of passages the weak retriever keeps (strong answering model in both columns) ===")
print("B | split | weak keeps | questions (share) | strong keeps, average | accuracy weak retrieval | accuracy strong retrieval | difference | answer held by weak selection | by strong selection (both on questions that are not yes / no)")
for name, R in splits:
    for band, lo, hi in BANDS:
        G = [r for r in R if lo <= r["nw"] <= hi]
        if not G: continue
        N = [r for r in G if not r["yesno"]]
        aw, as_ = pct(sum(r["em"][1] for r in G), len(G)), pct(sum(r["em"][3] for r in G), len(G))
        print(f"B | {name} | {band} | {len(G)} ({pct(len(G), len(R)):.1f} %) | {sum(r['ns'] for r in G) / len(G):.1f} | {aw:.1f} | {as_:.1f} | {aw - as_:+.1f} | "
              f"{pct(sum(r['covw'] for r in N), len(N)):.1f} % | {pct(sum(r['covs'] for r in N), len(N)):.1f} % (n={len(N)})")

print("\n=== C. Reason, for questions where only weak retrieval is right (strong answering model) ===")
for name, R in splits:
    for scope, G in (("all such questions", [r for r in R if r["em"][1] and not r["em"][3]]),
                     ("of these, weak keeps more than 20", [r for r in R if r["em"][1] and not r["em"][3] and r["nw"] > 20])):
        N = [r for r in G if not r["yesno"]]
        c = {"weak selection only": 0, "both selections": 0, "strong selection only": 0, "neither selection": 0}
        for r in N:
            c["both selections" if r["covw"] and r["covs"] else "weak selection only" if r["covw"] else "strong selection only" if r["covs"] else "neither selection"] += 1
        print(f"C | {name} | {scope}: {len(G)} (yes / no questions {len(G) - len(N)}) | answer held by: " + " | ".join(f"{k} {v}" for k, v in c.items()))

print("\n=== D. Three instances: held-out test, weak keeps more than 20, only weak retrieval right, answer held by the weak selection only ===")
ex = [r for r in test if r["nw"] > 20 and r["em"][1] and not r["em"][3] and not r["yesno"] and r["covw"] and not r["covs"]]
print(f"D | {len(ex)} such instances on the held-out test; the first three by question number:")
for r in sorted(ex, key=lambda r: r["idx"])[:3]:
    i = r["idx"]
    print(f"D | question {i}: {data[i]['question']}")
    print(f"D |   gold answer: {r['golds']} | weak retriever keeps {r['nw']} passages, strong retriever keeps {r['ns']}")
    if qa_s is not None:
        for sfx, who in (("weak", "after weak retrieval  "), ("strong", "after strong retrieval")):
            print(f"D |   strong answering model {who}: {str(qa_s.get(f'{i}|{sfx}', 'NOT STORED'))[:300]!r}")
    else:
        print("D |   qa_strong.jsonl not found: answers not printed")
