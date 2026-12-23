#!/usr/bin/env python3
# decision_stage_examples_23Dec.py v1.0 DRAFT (23 Dec 2026) - READ-ONLY. No model calls, no record-system calls, no router
# read, writes nothing. Follow-up 4.1 of the supervisor meeting of 16 Dec 2026: "All examples of decision stage per task type".
# It reads the two stored attempts (always weak = Qwen2.5-7B, always strong = Qwen2.5-72B), the same files as
# task1_weak_vs_strong.py, and prints for every held-out test instance (150; all 300 with the word "all"):
#   the question; for each model: how many lookups it made, its DECISION STEP, the step after it (if any), and the grade.
# DECISION STEP = the model's first action that is not a lookup: an answer (FINISH) or an order written to the record system
#   (POST). Lookups are the GET requests before it. A step after the decision is, for example, the final answer after an order.
# It then counts, per task type and per model, the kind of decision step and how many instances are graded right.
# USAGE (lab): python3 -I lab_package/medagentbench/decision_stage_examples_23Dec.py          (held-out test)
#              python3 -I lab_package/medagentbench/decision_stage_examples_23Dec.py all      (all 300 instances)
import collections, hashlib, json, sys

MAB = "/mnt/hdd/jonathan/medagentbench"
WEAK = f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json"
STRONG = f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"
TABLE = "/mnt/hdd/jonathan/runs/mab/training1_table.json"
ALL = len(sys.argv) > 1 and sys.argv[1] == "all"


def load(path):                                                    # = task1_weak_vs_strong.load
    return {r["index"]: r for r in json.load(open(path))["custom"]["raw_results"]}


def one_line(s, n):
    return " ".join(str(s).split())[:n]


def question(rec):
    """The question of the instance: the text after the last 'Question:' of the first message (the long prompt)."""
    p = str(rec["history"][0]["content"])
    return one_line(p.rsplit("Question:", 1)[1] if "Question:" in p else "(no 'Question:' in the prompt) " + p[-300:], 330)


def steps(rec):
    """(number of lookups before the decision, decision step, step after it, kind of decision step)."""
    acts = [str(m.get("content", "")).strip() for m in rec["history"][1:] if m.get("role") == "agent"]
    for k, a in enumerate(acts):
        if not a.startswith("GET"):
            kind = "answer (FINISH)" if a.startswith("FINISH") else "order (POST)" if a.startswith("POST") else "other text"
            return k, one_line(a, 260), one_line(acts[k + 1], 130) if k + 1 < len(acts) else "-", kind
    return len(acts), "(no decision step: the attempt ended during the lookups)", "-", "none"


def main():
    for p in (WEAK, STRONG):
        print("file", p.split("/outputs/")[1].split("/")[0], "sha256", hashlib.sha256(open(p, "rb").read()).hexdigest()[:12])
    W, S = load(WEAK), load(STRONG)
    split = {t["idx"]: t["split"] for t in json.load(open(TABLE))}
    assert len(W) == 300 and len(S) == 300 and len(split) == 300, (len(W), len(S), len(split))
    print("splits:", dict(collections.Counter(split.values())), "| printing:", "all 300 instances" if ALL else "the held-out test instances")
    count = collections.defaultdict(collections.Counter)
    for i in range(300):
        if not ALL and split[i] != "test": continue
        task, tid = i // 30 + 1, f"task{i // 30 + 1}_{i % 30 + 1}"
        cells = []
        for name, R in (("weak", W), ("strong", S)):
            n, dec, after, kind = steps(R[i]); grade = "right" if R[i]["status"] == "completedCorrect" else "wrong"
            count[(task, name)][(kind, grade)] += 1
            cells += [str(n), dec, after, grade]
        print(" || ".join(["D", str(task), tid, split[i], question(W[i])] + cells))
    print("\n=== SUMMARY: kind of decision step and grade, per task type and model ===")
    for task in range(1, 11):
        for name in ("weak", "strong"):
            c = count[(task, name)]
            print(f"S | task {task} | {name} | " + " | ".join(f"{k[0]}, {k[1]}: {v}" for k, v in sorted(c.items())) + f" | right {sum(v for k, v in c.items() if k[1] == 'right')} of {sum(c.values())}")


if __name__ == "__main__":
    main()
