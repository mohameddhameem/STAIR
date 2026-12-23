#!/usr/bin/env python3
# task1_name_storage_and_tool_text.py v1.0 (23 Dec 2026) - READ-ONLY. No model calls, no FHIR calls, writes nothing.
# Follow-up 1 of the supervisor meeting of 16 Dec 2026, second check on task type 1. It validates two statements:
#   A. the patient database stores the family name and the given name as separate fields;
#   B. what the prompt tells the models about the patient search (the fields "name", "family", "given").
# It prints, from the stored attempts of task1_1 (index 0):
#   1. the question as the models received it;
#   2. the part of the prompt that describes the patient search;
#   3. whether the weak and the strong model received the same prompt;
#   4. the "name" part of the patient record that the record system returned to the weak model.
# USAGE (lab): python3 lab_package/medagentbench/task1_name_storage_and_tool_text.py
import json, hashlib

MAB = "/mnt/hdd/jonathan/medagentbench"
WEAK = f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json"
STRONG = f"{MAB}/outputs/MedAgentBenchv1/qwen2.5-72b-local/medagentbench-std/overall.json"
IDX = 0   # task1_1, Peter Stafford: weak found 1 patient, strong found 0

def load(path):
    return {r["index"]: r for r in json.load(open(path))["custom"]["raw_results"]}

def main():
    hw, hs = load(WEAK)[IDX]["history"], load(STRONG)[IDX]["history"]
    prompt = str(hw[0]["content"])
    print("roles in the weak model's stored attempt:", [m.get("role") for m in hw])
    print("prompt length (characters):", len(prompt), "| sha256", hashlib.sha256(prompt.encode()).hexdigest()[:12])

    print("\n=== 1. THE QUESTION (last 500 characters of the prompt) ===")
    print(prompt[-500:])

    print("\n=== 2. THE PATIENT SEARCH IN THE PROMPT ===")
    a = prompt.find('"family"')
    if a < 0:
        print('the text "family" (with quotation marks) is not in the prompt; places where family appears:')
        for k in range(len(prompt)):
            if prompt.startswith("family", k): print("   ...", prompt[max(0, k - 150):k + 250].replace("\n", " "), "...")
    else:
        b = prompt.find('"telecom"', a)
        end = b + 400 if b > 0 else a + 2500
        print(prompt[max(0, a - 900):end])

    print("\n=== 3. SAME PROMPT FOR BOTH MODELS? ===")
    print("identical" if str(hs[0]["content"]) == prompt else "DIFFERENT - compare before using the result")

    print('\n=== 4. THE "name" PART OF THE PATIENT RECORD RETURNED TO THE WEAK MODEL ===')
    for j, m in enumerate(hw):
        if m.get("role") == "agent" and str(m.get("content", "")).strip().startswith("GET"):
            reply = str(hw[j + 1].get("content", ""))
            print("request:", str(m["content"]).strip()[:160])
            print("reply length (characters):", len(reply))
            k = reply.find('"name"')
            print(reply[max(0, k - 60):k + 500] if k >= 0 else reply[:700])
            break

if __name__ == "__main__":
    main()
