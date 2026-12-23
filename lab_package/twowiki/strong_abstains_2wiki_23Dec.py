#!/usr/bin/env python3
# strong_abstains_2wiki_23Dec.py — v1.0 DRAFT 2026-12-23 (for Jonathan's line-by-line validation)
# READ-ONLY. No model, no GPU, no router, nothing written. Follow-up 1, candidate second example (2Wiki, answering stage).
# QUESTION: on identical passages (from strong retrieval), when the weak answer is right and the strong answer wrong, is it
#   because the strong answering model (Llama-3.1-70B) declines to answer ("No information available", "Not specified", ...)
#   while the weak one (Llama-3.2-3B) answers? Seen in 5 of 6 compositional instances read on 23 Dec; this script counts it.
# "Declines" = the stored answer matches the word list DECLINE below. Section E prints the most frequent answers that the
#   list catches, so the list itself can be checked.
# Everything up to the line "val, train = build(...)" is weak_wins_2wiki_23Dec.py unchanged, except that build() also keeps
#   the text of the passages the strong retriever selected (key "passages"). test600 is NOT opened.
# USAGE: python3 -I strong_abstains_2wiki_23Dec.py
import importlib.util, json, os, re, string

ROOT = "/mnt/hdd/jonathan/runs/twowiki/labels6000_merged"
COMMON = "/mnt/hdd/jonathan/STAIR/common/stair_common"
OFFICIAL = ["/mnt/hdd/jonathan/data/2wiki_official/dev.json", "/mnt/hdd/jonathan/data/2wiki_official/train.json"]
CELLS = ["WW", "WS", "SW", "SS"]


def load(name, path):                                               # = twowiki_answer_analysis.load
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m); return m


LEN = load("lenient_match_agenttts", os.path.join(COMMON, "lenient_match_agenttts.py")).LEN


def store(d, name):                                                 # = twowiki_answer_analysis.store
    out = {}
    for line in open(os.path.join(d, name + ".jsonl"), encoding="utf-8"):
        if line.strip():
            r = json.loads(line); out[r["k"]] = r["v"] if "v" in r else r
    return out


def parse_selection(txt, n_refs):                                   # = twowiki_answer_analysis.parse_selection
    part = txt.split('Selected references')[-1] if 'Selected references' in txt else txt
    nums = [int(x) for x in re.findall(r'\[(\d+)\]', part)]
    return sorted(set(n for n in nums if 1 <= n <= n_refs))


def norm(s):                                                        # = twowiki_answer_analysis.norm
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())


def contains(text, golds):                                          # = twowiki_answer_analysis.contains
    nt = norm(text)
    return any(re.search(r"(?<!\w)" + re.escape(norm(g)) + r"(?!\w)", nt) for g in golds if norm(g))


def qtypes():                                                       # = twowiki_answer_analysis.qtypes
    m = {}
    for p in OFFICIAL:
        if os.path.exists(p):
            for x in json.load(open(p, encoding="utf-8")):
                m[x["_id"]] = x["type"]
    return m


TYPEMAP = None


def build(split):                                                   # = twowiki_answer_analysis.build without the cost part
    global TYPEMAP
    d = os.path.join(ROOT, split)
    data = json.load(open(os.path.join(d, "tts_test_2wiki_adapted.json"), encoding="utf-8"))
    if TYPEMAP is None and not all("type" in x for x in data):
        TYPEMAP = qtypes()
    retr = {w: store(d, f"retr_{n}") for w, n in (("W", "weak"), ("S", "strong"))}
    qa = {w: store(d, f"qa_{n}") for w, n in (("W", "weak"), ("S", "strong"))}
    rows = []
    for i, inst in enumerate(data):
        pool, golds = inst["ctxs_candidate"], list(inst["answers"])
        br = {"W": "weak", "S": "strong"}
        ans = {r + a: str(qa[a][f"{i}|{br[r]}"]) for r in "WS" for a in "WS"}
        sel = {w: parse_selection(retr[w][str(i)], len(pool)) for w in "WS"}
        rows.append({"i": i, "q": inst["question"], "type": inst.get("type") or (TYPEMAP or {}).get(inst.get("_id"), "?"), "golds": golds, "ans": ans,
                     "ok": {c: int(LEN(ans[c], golds)) for c in CELLS}, "n": {w: len(sel[w]) for w in "WS"}, "passages": [pool[j - 1] for j in sel["S"]],
                     "cov": {w: int(contains(" ".join(pool[j - 1] for j in sel[w]), golds)) for w in "WS"}})
    return rows


def pct(a, b):
    return f"{100 * a / b:.1f} %" if b else "-"


DECLINE = re.compile(r"\b(no (information|answer|data|mention)|not (specified|mentioned|available|applicable|provided|stated|found|given|enough)|"
                     r"insufficient|unknown|cannot|can't|couldn't|could not|unable|unclear|none)\b", re.I)


def declines(a):
    return bool(DECLINE.search(a)) or not a.strip()


val, train = build("val400"), build("train5000")
ss, orc = sum(r["ok"]["SS"] for r in val), sum(max(r["ok"].values()) for r in val)
assert len(val) == 400 and ss == 263 and orc == 311, "not the recorded figures"
print("CHECK val400: always strong 263 of 400 right, at least one route right 311, as recorded")
TYPES = ["all types"] + sorted({r["type"] for r in train})

print("\n=== A. How often each route declines to answer, by question type ===")
for name, rows in (("val400", val), ("train5000", train)):
    for t in TYPES:
        G = [r for r in rows if t == "all types" or r["type"] == t]
        print(f"A | {name} | {t} n={len(G)} | declines: " + " | ".join(f"{c} {pct(sum(declines(r['ans'][c]) for r in G), len(G))}" for c in CELLS))

print("\n=== B. Passages from strong retrieval: the questions where only one answering model is right ===")
for name, rows in (("val400", val), ("train5000", train)):
    for t in TYPES:
        G = [r for r in rows if t == "all types" or r["type"] == t]
        w = [r for r in G if r["ok"]["SW"] and not r["ok"]["SS"]]; s = [r for r in G if r["ok"]["SS"] and not r["ok"]["SW"]]
        print(f"B | {name} | {t} | only weak answer right {len(w)}: the strong model declines in {sum(declines(r['ans']['SS']) for r in w)}, gives another answer in {sum(not declines(r['ans']['SS']) for r in w)}"
              f" | only strong answer right {len(s)}: the weak model declines in {sum(declines(r['ans']['SW']) for r in s)}, gives another answer in {sum(not declines(r['ans']['SW']) for r in s)}")

print("\n=== C. When the strong answering model declines (passages from strong retrieval): what would the weak answer have given? ===")
for name, rows in (("val400", val), ("train5000", train)):
    for t in TYPES:
        G = [r for r in rows if (t == "all types" or r["type"] == t) and declines(r["ans"]["SS"])]
        print(f"C | {name} | {t} | strong model declines on {len(G)} questions | weak answer right on {sum(r['ok']['SW'] for r in G)} ({pct(sum(r['ok']['SW'] for r in G), len(G))})"
              f" | weak model also declines on {sum(declines(r['ans']['SW']) for r in G)} | gold answer is in the passages on {sum(r['cov']['S'] for r in G)}")

print("\n=== D. To read, with the passages: val400 compositional, only the weak answer right, the strong model declines; the first 4 ===")
for r in [r for r in val if r["type"] == "compositional" and r["ok"]["SW"] and not r["ok"]["SS"] and declines(r["ans"]["SS"])][:4]:
    print(f"D | question {r['i']}: {r['q']} | gold {r['golds'][:3]}")
    for k, p in enumerate(r["passages"], 1):
        print(f"D |   passage {k}: {p[:400]}")
    print(f"D |   strong answer: {r['ans']['SS'][:160]!r} | weak answer: {r['ans']['SW'][:160]!r}")

print("\n=== E. Check of the word list: the 25 most frequent strong answers (train5000, passages from strong retrieval) counted as declining ===")
freq = {}
for r in train:
    if declines(r["ans"]["SS"]): freq[r["ans"]["SS"].strip()[:80]] = freq.get(r["ans"]["SS"].strip()[:80], 0) + 1
for a, n in sorted(freq.items(), key=lambda x: -x[1])[:25]:
    print(f"E | {n:5d} | {a!r}")
