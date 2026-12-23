#!/usr/bin/env python3
# task1_search_form_test.py v1.0 (23 Dec 2026) - DIAGNOSTIC TEST, strong model only. Not a result for the paper's tables:
# the main results keep the benchmark's prompts unchanged.
# Follow-up 1 of the supervisor meeting of 16 Dec 2026: what makes the strong model search with the full name in the
# field "name" on task type 1, and what stops it from searching again. Design agreed by Jonathan, 23 Dec 12:14.
# For each of the 30 task-1 instances the strong model receives the stored prompt with ONE change and we record the
# first action it writes. No call to the record system: only the form of the search is read.
#   variant 0  control        no change
#   variant 1  question       "the patient with name X and DOB of" -> "the patient X with DOB of"
#   variant 2  tool           the field "name" is removed from the patient search description
#   variant 3  exit sentence  ' If the patient does not exist, the answer should be "Patient not found"' is removed;
#                             then, if the first search equals the stored one, the stored reply of the record system is
#                             given unchanged and the second action is recorded
# Needs: the 72B served by vLLM as in the stored run (OpenAI-compatible, port 8000).
# USAGE: --dry-run (no model call; prints the changed text of every variant for one instance and checks all 30)
#        --smoke   (2 instances) ; full run: no flag. Refuses to overwrite an existing output folder.
import os, sys, re, json, argparse, hashlib, collections, urllib.request
from urllib.parse import urlparse, parse_qs

MAB = "/mnt/hdd/jonathan/medagentbench"
STRONG = f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"
OUT = "/mnt/hdd/jonathan/runs/mab/task1_search_form_test_23Dec"
VLLM = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen/Qwen2.5-72B-Instruct-AWQ"
TEMPERATURE = 0.0     # = configs/agents/vllm-chat.yaml, confirmed 1 Dec 16:34
MAX_TOKENS = 2048     # = configs/agents/vllm-chat.yaml, confirmed 1 Dec 16:34
TASK1 = range(0, 30)  # instance index 0 to 29 = task1_1 to task1_30

# The three text changes, validated by Jonathan (23 Dec 12:14).
V1_FROM = re.compile(r"the patient with name (.+?) and DOB of ")
V1_TO = r"the patient \1 with DOB of "
V2_DELETE = ('"name": {"type": "string", "description": "Any part of the patient\'s name. When discrete name parameters'
             ' are used, such as family or given, this parameter is ignored."}, ')
V3_DELETE = ' If the patient does not exist, the answer should be "Patient not found"'

def variants(prompt):
    """The four prompts for one instance. Every change must apply exactly once, otherwise the script stops."""
    v1, n1 = V1_FROM.subn(V1_TO, prompt)
    assert n1 == 1, f"variant 1: the question wording was found {n1} times, expected 1"
    assert prompt.count(V2_DELETE) == 1, f"variant 2: the name field was found {prompt.count(V2_DELETE)} times, expected 1"
    assert prompt.count(V3_DELETE) == 1, f"variant 3: the exit sentence was found {prompt.count(V3_DELETE)} times, expected 1"
    return {"0 control": prompt, "1 question": v1, "2 tool": prompt.replace(V2_DELETE, ""), "3 exit sentence": prompt.replace(V3_DELETE, "")}

def form_of(action):
    """Short label of one action: the search fields of a GET, or the kind of the other actions."""
    a = action.strip()
    if a.startswith("GET"):
        q = parse_qs(urlparse(a.splitlines()[0][3:].strip()).query)
        parts = [k + ("(full name)" if k == "name" and " " in q[k][0].strip() else "") for k in sorted(q) if k != "_format"]
        return "GET " + ("+".join(parts) or "(no search field)")
    if a.startswith("FINISH"): return "FINISH " + a[6:70].replace("\n", " ")
    if a.startswith("POST"): return "POST"
    return "OTHER " + a[:50].replace("\n", " ")

def chat(messages):
    body = json.dumps({"model": MODEL, "messages": messages, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS}).encode()
    req = urllib.request.Request(VLLM, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r: out = json.loads(r.read())
    return out["choices"][0]["message"]["content"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    print("task1_search_form_test v1.0 | script sha256", hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:12],
          "| stored strong attempts sha256", hashlib.sha256(open(STRONG, "rb").read()).hexdigest()[:12])
    S = {r["index"]: r for r in json.load(open(STRONG))["custom"]["raw_results"]}
    todo = list(TASK1)[:2] if args.smoke else list(TASK1)
    built = {}
    for i in TASK1:                                   # all 30 are checked, also in a smoke run
        h = S[i]["history"]
        assert [m["role"] for m in h[:3]] == ["user", "agent", "user"], f"index {i}: unexpected roles {[m['role'] for m in h[:3]]}"
        built[i] = (variants(str(h[0]["content"])), str(h[1]["content"]), str(h[2]["content"]))
    print("the three text changes apply exactly once on each of the 30 instances")

    if args.dry_run:
        v, stored_action, stored_reply = built[0]
        print("\nDRY RUN - no model call. Instance task1_1 (index 0).")
        print("\n--- variant 0 control: last 330 characters of the prompt ---\n" + v["0 control"][-330:])
        print("\n--- variant 1 question: last 330 characters of the prompt ---\n" + v["1 question"][-330:])
        k = v["0 control"].find(V2_DELETE)
        print("\n--- variant 2 tool: the prompt around the removed field, BEFORE ---\n" + v["0 control"][k - 200:k + len(V2_DELETE) + 120])
        print("\n--- variant 2 tool: the same place, AFTER ---\n" + v["2 tool"][k - 200:k + 120])
        print("\n--- variant 3 exit sentence: last 330 characters of the prompt ---\n" + v["3 exit sentence"][-330:])
        print("\n--- variant 3, second step: the stored search and the stored reply that would be given ---")
        print("stored search:", stored_action.strip()[:200])
        print("stored reply (first 400 of", len(stored_reply), "characters):\n" + stored_reply[:400])
        print("\nprompt lengths:", {name: len(p) for name, p in v.items()})
        print("settings: model", MODEL, "| temperature", TEMPERATURE, "| max_tokens", MAX_TOKENS, "| calls in a full run:", 30 * 3 + 30 * 2)
        return

    out = OUT + ("_smoke" if args.smoke else "")
    if os.path.exists(out): sys.exit(f"output folder exists, not overwritten: {out}")
    os.makedirs(out); rows = []
    first = collections.defaultdict(collections.Counter); second = collections.Counter(); same = 0
    for i in todo:
        v, stored_action, stored_reply = built[i]; row = {"index": i, "tid": f"task1_{i + 1}", "stored_first_action": stored_action}
        for name, prompt in v.items():
            a1 = chat([{"role": "user", "content": prompt}]); row[name] = {"first_action": a1, "first_form": form_of(a1)}
            first[name][form_of(a1)] += 1
            if name == "0 control" and a1.strip() == stored_action.strip(): same += 1
            if name == "3 exit sentence":
                if a1.strip() == stored_action.strip():
                    a2 = chat([{"role": "user", "content": prompt}, {"role": "assistant", "content": a1}, {"role": "user", "content": stored_reply}])
                    row[name]["second_action"] = a2; row[name]["second_form"] = form_of(a2)
                else:
                    row[name]["second_form"] = "not run: the first search differs from the stored one"
                second[row[name]["second_form"][:60]] += 1
        rows.append(row)
        print(f"{row['tid']:9s} | " + " | ".join(f"{n[0]}: {row[n]['first_form']}" for n in v) + f" | 3, second: {row['3 exit sentence']['second_form'][:60]}")
    json.dump({"script": "task1_search_form_test v1.0", "model": MODEL, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS,
               "strong_sha256": hashlib.sha256(open(STRONG, "rb").read()).hexdigest(), "rows": rows}, open(f"{out}/results.json", "w"), indent=1)
    print(f"\n=== SUMMARY, {len(todo)} instances ===")
    print(f"control: first action identical to the stored one on {same} of {len(todo)}")
    for name in ("0 control", "1 question", "2 tool", "3 exit sentence"):
        print(f"\n  variant {name}: first action")
        for k, c in first[name].most_common(): print(f"  {c:3d}  {k}")
    print("\n  variant 3 exit sentence: second action, after the stored empty reply")
    for k, c in second.most_common(): print(f"  {c:3d}  {k}")
    print("\nwritten:", f"{out}/results.json")

if __name__ == "__main__":
    main()
