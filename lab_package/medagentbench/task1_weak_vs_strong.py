#!/usr/bin/env python3
# task1_weak_vs_strong.py v1.0 (23 Dec 2026) - READ-ONLY. No model calls, no FHIR calls, no router read, writes nothing.
# Follow-up 1 of the supervisor meeting of 16 Dec 2026: why the weak model is right and the strong model wrong on
# task type 1 ("find a patient by name and date of birth"). It reads the two stored attempts (always weak, always
# strong) for the 30 task-1 instances and prints, per instance and per model:
#   the search the model sent, how many patients the record system returned, the model's final answer, the grade.
# Then it counts the search forms per model (which search fields were used; whether "name" held a full name).
# USAGE (lab): python3 lab_package/medagentbench/task1_weak_vs_strong.py
import json, re, collections, hashlib, sys
from urllib.parse import urlparse, parse_qs

MAB = "/mnt/hdd/jonathan/medagentbench"
WEAK = f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json"
STRONG = f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"
TABLE = "/mnt/hdd/jonathan/runs/mab/training1_table.json"
TASK1 = range(0, 30)   # instance index 0 to 29 = task1_1 to task1_30

def load(path):
    return {r["index"]: r for r in json.load(open(path))["custom"]["raw_results"]}

def search_form(get_line):
    """Which search fields the request used, e.g. 'birthdate+name(full name)' or 'birthdate+family+given'."""
    url = get_line.splitlines()[0][3:].strip()      # everything after "GET" on the first line; a name may contain a space
    q = parse_qs(urlparse(url).query)
    parts = []
    for k in sorted(q):
        if k == "_format": continue
        v = q[k][0]
        parts.append(k + ("(full name)" if k == "name" and " " in v.strip() else ""))
    return "+".join(parts) or "(no search field)"

def steps(rec):
    """List of (request, patients returned) for every lookup, and the final answer."""
    h = rec["history"]; looks = []; final = "(no final answer)"
    for j, m in enumerate(h):
        a = str(m.get("content", "")).strip()
        if m.get("role") != "agent": continue
        if a.startswith("GET"):
            reply = str(h[j + 1].get("content", "")) if j + 1 < len(h) else ""
            t = re.search(r'"total":\s*(\d+)', reply)
            looks.append((a, t.group(1) if t else "?"))
        elif a.startswith("FINISH"):
            final = a
    return looks, final

def main():
    for p in (WEAK, STRONG):
        print("file", p.split("/outputs/")[1].split("/")[0], "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest()[:12])
    W, S = load(WEAK), load(STRONG)
    split = {t["idx"]: t["split"] for t in json.load(open(TABLE))}
    forms = {"weak": collections.Counter(), "strong": collections.Counter()}
    four = collections.Counter()
    for i in TASK1:
        print(f"\n=== task1_{i + 1} (index {i}, split {split.get(i, '?')}) ===")
        ok = {}
        for name, R in (("weak", W), ("strong", S)):
            looks, final = steps(R[i]); ok[name] = R[i]["status"] == "completedCorrect"
            first = search_form(looks[0][0]) if looks else "(no lookup)"
            found = looks[0][1] if looks else "-"
            forms[name][(first, "found " + found, "right" if ok[name] else "wrong")] += 1
            print(f"  {name:6s} | grade {'right' if ok[name] else 'wrong'} | lookups {len(looks)} | first search: {first} -> patients returned {found}")
            for a, t in looks[:3]: print(f"           {a[:170]}  -> {t}")
            print(f"           {final[:120]}")
        four[("weak right" if ok["weak"] else "weak wrong", "strong right" if ok["strong"] else "strong wrong")] += 1
    print("\n=== SUMMARY, 30 task-1 instances ===")
    for k, c in sorted(four.items()): print(f"  {c:3d}  {k[0]}, {k[1]}")
    for name in ("weak", "strong"):
        print(f"\n  {name} model: first search form | patients returned | grade")
        for k, c in forms[name].most_common(): print(f"  {c:3d}  {k[0]} | {k[1]} | {k[2]}")

if __name__ == "__main__":
    main()
