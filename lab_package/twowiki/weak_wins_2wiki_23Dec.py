#!/usr/bin/env python3
# weak_wins_2wiki_23Dec.py — v1.0 DRAFT 2026-12-23 (for Jonathan's line-by-line validation)
# READ-ONLY. No model, no GPU, no router, nothing written. Follow-up 1: is there a second example on 2Wiki?
# MODELS (the paper's current ones, as on HotpotQA): retrieval Qwen2.5-7B weak / 72B strong; answering Llama-3.2-3B weak / 3.1-70B strong.
# QUESTION: where a cheaper route is right and always strong is wrong, is there a pattern (by stage, by question type), and
#   what do the two answers look like?
# INPUTS: the merged label stores of val400 and train5000 (answers of all four routes per question). test600 is NOT opened.
#   Loading and scoring are the functions of twowiki_answer_analysis.py (10 Nov), copied unchanged; the scorer is the standard one.
# Route names: first letter = retrieval choice (W or S), second letter = answering model (W or S). SS = always strong.
# USAGE: python3 -I weak_wins_2wiki_23Dec.py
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
                     "ok": {c: int(LEN(ans[c], golds)) for c in CELLS}, "n": {w: len(sel[w]) for w in "WS"},
                     "cov": {w: int(contains(" ".join(pool[j - 1] for j in sel[w]), golds)) for w in "WS"}})
    return rows


def pct(a, b):
    return f"{100 * a / b:.1f} %" if b else "-"


val, train = build("val400"), build("train5000")
ss, orc = sum(r["ok"]["SS"] for r in val), sum(max(r["ok"].values()) for r in val)
print(f"CHECK val400 n={len(val)}: always strong {pct(ss, len(val))}, at least one route right {pct(orc, len(val))} (recorded 10 Nov: 65.75 and 77.75)")
assert len(val) == 400 and ss == 263 and orc == 311, "not the recorded figures"
# the comparisons: (name, the cheaper route, the route it is compared with)
PAIRS = [("any cheaper route against always strong", None, "SS"),
         ("answering stage, passages from strong retrieval: weak answer against strong answer", "SW", "SS"),
         ("answering stage, passages from weak retrieval: weak answer against strong answer", "WW", "WS"),
         ("retrieval stage, strong answering model: weak retrieval against strong retrieval", "WS", "SS"),
         ("retrieval stage, weak answering model: weak retrieval against strong retrieval", "WW", "SW")]


def cheaper_right(r, a):
    return r["ok"][a] if a else max(r["ok"][c] for c in ("WW", "WS", "SW"))


print("\n=== A. How often the cheaper side is right and the stronger side wrong, by question type ===")
for name, rows in (("val400", val), ("train5000", train)):
    for label, a, b in PAIRS:
        parts = []
        for t in ["all types"] + sorted({r["type"] for r in rows}):
            G = [r for r in rows if t == "all types" or r["type"] == t]
            w = sum(1 for r in G if cheaper_right(r, a) and not r["ok"][b]); s = sum(1 for r in G if not cheaper_right(r, a) and r["ok"][b])
            parts.append(f"{t} n={len(G)}: only cheaper right {w} ({pct(w, len(G))}), only stronger right {s} ({pct(s, len(G))})")
        print(f"A | {name} | {label} | " + " | ".join(parts))

print("\n=== B. Always strong wrong, a cheaper route right: is the gold answer in the retrieved passages? (train5000) ===")
for t in ["all types"] + sorted({r["type"] for r in train}):
    G = [r for r in train if (t == "all types" or r["type"] == t) and not r["ok"]["SS"] and max(r["ok"].values())]
    c = {"both selections": 0, "weak selection only": 0, "strong selection only": 0, "neither selection": 0}
    for r in G:
        c["both selections" if r["cov"]["W"] and r["cov"]["S"] else "weak selection only" if r["cov"]["W"] else "strong selection only" if r["cov"]["S"] else "neither selection"] += 1
    print(f"B | {t} | {len(G)} questions | gold answer held by: " + " | ".join(f"{k} {v}" for k, v in c.items())
          + f" | which routes are right: " + ", ".join(f"{x} {sum(r['ok'][x] for r in G)}" for x in ("WW", "WS", "SW")))

print("\n=== C. To read: val400, always strong wrong and a cheaper route right; the first 6 of each question type ===")
for t in sorted({r["type"] for r in val}):
    G = [r for r in val if r["type"] == t and not r["ok"]["SS"] and max(r["ok"].values())]
    print(f"C | type {t}: {len(G)} such questions on val400")
    for r in G[:6]:
        print(f"C |   question {r['i']}: {r['q']}")
        print(f"C |     gold {r['golds'][:4]} | passages kept: weak retriever {r['n']['W']}, strong retriever {r['n']['S']} | gold answer in them: weak {bool(r['cov']['W'])}, strong {bool(r['cov']['S'])}")
        for c, who in (("SS", "always strong (SS)"), ("SW", "strong retrieval, weak answer (SW)"), ("WS", "weak retrieval, strong answer (WS)"), ("WW", "always weak (WW)")):
            print(f"C |     {'RIGHT' if r['ok'][c] else 'wrong'} | {who}: {r['ans'][c][:160]!r}")
