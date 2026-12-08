#!/usr/bin/env python3
# tworouter_doctor_continuations.py v0.9.2 (8 Dec 2026; v0.9.2: restores the import and helper block that the v0.9.1 edit removed by mistake (v0.9.1 could not start; never run); v0.9.1: the report stage's text is split in two — a general guideline to use the upstream result (always with --handover clean, wording per Jonathan 20:20) and, only with --answer-form, the form of the final answer; v0.9: --handover clean = the model that finishes the task gets ONLY the task prompt and the upstream result (the doctor's orders and note), not the weak model's transcript; default --handover full is unchanged from v0.8; v0.8: an input over the model's context ends the episode as 'agent context limit', the harness's rule, instead of crashing; v0.7: --doctor-stage trainer (doctor at the trainer's decision stage) and --tasks; v0.6: --split test|calibval|all; v0.5: --model / --actor so the same generator runs the strong (72B) continuation; v0.4: decoding confirmed against vllm-chat.yaml; v0.3: every turn tagged actor = weak model / harness / doctor; v0.2: doctor's note = statement of the ground-truth output only) — DRAFT FOR REVIEW, NOT YET REGISTERED.
# Generates the AI -> doctor -> AI continuation episodes for the 60 high-risk instances (tasks 5 and 9, all splits):
#   1. replay the stored WEAK (7B) episode up to the instance's first decision stage (the doctor's stage: task 9 =
#      round 1, the weak model's rejected order attempt; task 5 = the end of the weak attempt, no decision reached);
#   2. insert the doctor's decision there — the gold order(s) computed as refsol.py computes them (3 instances) or
#      "no order needed" (57) — as the harness would show it: each order as a POST turn followed by the harness's
#      accepted-order reply, then ONE note telling the model what the doctor decided (DOCTOR_NOTE below);
#   3. let the 7B continue under the harness's own rules (GET executed read-only against the FHIR server, POST
#      accepted iff its JSON parses — the harness never sends POSTs to the server, FINISH ends the episode, any other
#      text = invalid action), with a fresh budget of MAX_ROUND_AFTER rounds after the doctor's stage;
#   4. score the whole history (weak prefix + doctor turns + continuation) with refsol.task5 / task9.
# Output: <outdir>/overall.json in the harness's raw_results shape (index, status, result, history) plus per-instance
# extras (doctor_round, doctor_decision, continuation rounds, token usage per call) and a printed summary.
# Needs: the 7B served by vLLM as in the WeakPilot run (OpenAI-compatible, --port 8000) and the FHIR server on 8080.
# USAGE: --dry-run (no model calls; prints the exact messages for one instance of each task)
#        --smoke  (2 instances) ; full run: no flag. Refuses to overwrite an existing outdir.
import os, sys, json, time, argparse, hashlib, importlib.util, types, urllib.request, urllib.error

MAB     = "/mnt/hdd/jonathan/medagentbench"
WEAK    = f"{MAB}/outputs/WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json"
DATA    = f"{MAB}/data/medagentbench/test_data_v2.json"
FHIR    = "http://localhost:8080/fhir/"
VLLM    = "http://localhost:8000/v1/chat/completions"
MODEL   = "Qwen/Qwen2.5-7B-Instruct"
MAX_ROUND_AFTER = 8          # continuation budget after the doctor's stage (= the harness's max_round for a whole episode)
TEMPERATURE = 0.0            # = configs/agents/vllm-chat.yaml (WeakPilot7B_run1), confirmed 1 Dec 16:34
MAX_TOKENS  = 2048           # = configs/agents/vllm-chat.yaml, confirmed 1 Dec 16:34
ACCEPTED = "POST request accepted and executed successfully. Please call FINISH if you have got answers for all the questions and finished all the requested tasks"

# The one line we add (the doctor's review). Everything else the model sees is harness text.
# Per Jonathan (1 Dec 16:30): the doctor's stage outputs the ground truth and that output is passed to the next stage —
# a statement of the decision, no instruction to the model.
DOCTOR_NOTE_ORDER    = "Doctor's decision for the latest {lab} result ({value} {unit}): the order(s) above have been placed."
DOCTOR_NOTE_NO_ORDER = "Doctor's decision for the latest {lab} result ({value_text}): no order."
# v0.9.1, --handover clean only. The code passes the upstream result (the doctor's orders and note) to the report stage as
# input, as for HotpotQA, followed by the report stage's own text:
#   HANDOVER_GUIDE  general guideline (Jonathan, 8 Dec 20:20: the model should use the upstream result if it is provided)
#   HANDOVER_FORM   only with --answer-form: the form of the final answer the benchmark's checker accepts
HANDOVER_GUIDE = (" Guideline: the result of an earlier stage is provided above. Use that result as it is and do not repeat"
                  " that stage: do not look up the value again and do not place or change any order. Carry out only what"
                  " remains of the task.")
HANDOVER_FORM  = (" Give only the latest {lab} value as the answer, in the form FINISH([value]); if there is no result,"
                  " answer FINISH([-1]).")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tworouter_doctor_stage import walk, decision_kind, gold, load as load_eps   # read-only helpers, v1.1

def load_refsol():
    pkg = types.ModuleType("mab"); pkg.__path__ = [f"{MAB}/src/server/tasks/medagentbench"]; sys.modules["mab"] = pkg
    for name in ("utils", "refsol"):
        sp = importlib.util.spec_from_file_location(f"mab.{name}", f"{MAB}/src/server/tasks/medagentbench/{name}.py")
        mod = importlib.util.module_from_spec(sp); sys.modules[f"mab.{name}"] = mod; setattr(pkg, name, mod); sp.loader.exec_module(mod)
    return sys.modules["mab.utils"], sys.modules["mab.refsol"]

class Msg:
    def __init__(s, role, content): s.role, s.content = role, content
class Res:
    def __init__(s, hist, result): s.history, s.result = hist, result

def doctor_turns(task, lab_value, orders, clean=False, form=False):
    """The doctor's stage as history messages (harness roles: 'agent' / 'user')."""
    lab, unit = ("magnesium", "mg/dL") if task == 5 else ("potassium", "mEq/L")
    turns = []            # every doctor turn carries "actor": "doctor" (a record-only field; the model never sees it)
    for url, payload in orders:
        turns.append({"role": "agent", "content": f"POST {FHIR}{url}\n{json.dumps(payload)}", "actor": "doctor"})
        turns.append({"role": "user", "content": ACCEPTED, "actor": "doctor"})
    if orders:
        turns.append({"role": "user", "content": DOCTOR_NOTE_ORDER.format(lab=lab, value=lab_value, unit=unit), "actor": "doctor"})
    else:
        vt = f"{lab_value} {unit}" if lab_value is not None else ("no result in the last 24 hours" if task == 5 else "no result")
        turns.append({"role": "user", "content": DOCTOR_NOTE_NO_ORDER.format(lab=lab, value_text=vt), "actor": "doctor"})
    if clean: turns[-1]["content"] += HANDOVER_GUIDE + (HANDOVER_FORM.format(lab=lab) if form else "")   # v0.9.1: after the upstream result (same message)
    return turns

def chat(history):
    msgs = [{"role": "assistant" if m["role"] == "agent" else "user", "content": m["content"]} for m in history]
    body = json.dumps({"model": MODEL, "messages": msgs, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS}).encode()
    req = urllib.request.Request(VLLM, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r: out = json.loads(r.read())
    return out["choices"][0]["message"]["content"], out.get("usage", {})

ACTOR = "weak model"
def continue_episode(history, utils):
    """The harness's loop (MedAgentBench.start_sample), continued from `history`, for up to MAX_ROUND_AFTER rounds."""
    usage = []; rounds = 0
    for _ in range(MAX_ROUND_AFTER):
        try:
            text, u = chat(history)
        except urllib.error.HTTPError as e:                  # v0.8: the harness's rule — an input over the model's context
            body = e.read().decode("utf-8", "ignore")         # ends the episode as 'agent context limit' (scored a failure)
            if e.code == 400 and "maximum context length" in body:
                return "agent context limit", None, rounds, usage
            raise
        usage.append(u); rounds += 1
        history.append({"role": "agent", "content": text, "actor": ACTOR})
        r = text.strip().replace("```tool_code", "").replace("```", "").strip()
        if r.startswith("GET"):
            g = utils.send_get_request(r[3:].strip() + "&_format=json")
            history.append({"role": "user", "actor": "harness", "content": f"Here is the response from the GET request:\n{g['data']}. Please call FINISH if you have got answers for all the questions and finished all the requested tasks" if "data" in g else f"Error in sending the GET request: {g['error']}"})
        elif r.startswith("POST"):
            try: json.loads("\n".join(r.split("\n")[1:])); history.append({"role": "user", "content": ACCEPTED, "actor": "harness"})
            except Exception: history.append({"role": "user", "content": "Invalid POST request", "actor": "harness"})
        elif r.startswith("FINISH("):
            return "completed", r[len("FINISH("):-1], rounds, usage
        else:
            return "agent invalid action", None, rounds, usage
    return "task limit reached", None, rounds, usage

def main():
    global MODEL, ACTOR
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="/mnt/hdd/jonathan/runs/mab/doctor_continuations_v01")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default=MODEL, help="served model name (weak run: Qwen/Qwen2.5-7B-Instruct; strong run: Qwen/Qwen2.5-72B-Instruct-AWQ)")
    ap.add_argument("--actor", default="weak model", help="actor tag for the continuing model's turns")
    ap.add_argument("--doctor-stage", default="first", choices=["first", "trainer"], dest="doctor_stage",
                    help="first = the first decision stage incl. order attempts embedded in a lookup (v0.6 behaviour); trainer = the "
                         "trainer's decision stage (tworouter_trainer.stage_type: an embedded attempt counts as a lookup), i.e. for "
                         "task 9 the END of the weak attempt, as for task 5")
    ap.add_argument("--handover", default="full", choices=["full", "clean"],
                    help="full = the model continues from the weak model's transcript (v0.8 behaviour); clean = v0.9: only the task "
                         "prompt, the doctor's orders and note and the closing instruction")
    ap.add_argument("--answer-form", action="store_true", dest="answer_form",
                    help="v0.9.1, with --handover clean: also state the form of the final answer (HANDOVER_FORM)")
    ap.add_argument("--tasks", default="5,9", help="comma list of tasks to generate (5, 9)")
    ap.add_argument("--split", default="all", choices=["all", "test", "calibval"], help="test = the 30 high-risk instances of the 150 held-out test (the board); calibval = the other 30")
    a = ap.parse_args()
    MODEL = a.model
    assert not (a.answer_form and a.handover != "clean"), "--answer-form needs --handover clean"
    W = load_eps(WEAK); data = json.load(open(DATA)); case = {c["id"]: c for c in data}
    utils, refsol = load_refsol()
    ACTOR = a.actor
    idxs = [i for i in list(range(120, 150)) + list(range(240, 270)) if str(5 if i < 240 else 9) in a.tasks.split(",")]
    if a.split != "all":
        T = {t["idx"]: t["split"] for t in json.load(open("/mnt/hdd/jonathan/runs/mab/training1_table.json"))}
        idxs = [i for i in idxs if (T[i] == "test") == (a.split == "test")]
    if a.smoke: idxs = [140, 240]          # one order-due task 5, one no-order task 9
    if a.dry_run: idxs = [140, 240]
    if not a.dry_run:
        assert not os.path.exists(a.outdir), f"{a.outdir} exists — refusing to overwrite"
        os.makedirs(a.outdir)
    results = []; t0 = time.time()
    for i in idxs:
        rec = W[i]; task = 5 if i < 240 else 9; cid = data[i]["id"]; rs = walk(rec)
        if a.doctor_stage == "trainer":                                    # v0.7: trainer's decision stage
            # same rule as tworouter_trainer.stage_type (copied: the trainer imports torch, this script runs without it)
            k = next((k for k, act, _ in rs if act.strip().startswith(("POST", "FINISH"))), None)
        else:
            k = next((k for k, act, _ in rs if decision_kind(act)), None)     # doctor's stage: first decision stage
        # prefix = history up to (not including) the agent turn of round k; task 5 (no decision): the whole attempt
        h = rec["history"]; agent_pos = [p for p, m in enumerate(h) if m["role"] == "agent"]
        cut = agent_pos[k - 1] if k else len(h)
        if a.handover == "clean": cut = agent_pos[0]                        # v0.9: keep only what precedes the first model turn (the task prompt)
        prefix = [dict(m, actor=("weak model" if m["role"] == "agent" else "harness")) for m in h[:cut]]
        lab_value, due, orders = gold(task, case[cid]["eval_MRN"], FHIR)
        hist = prefix + doctor_turns(task, lab_value, orders, clean=(a.handover == "clean"), form=a.answer_form)
        if a.dry_run:
            print(f"\n===== index {i} {cid}: doctor stage = {'round '+str(k) if k else 'end of attempt'}; prefix {len(prefix)} msgs; decision = {'ORDER' if due else 'no order'} =====")
            for m in hist[len(prefix):]: print(f"[{m['role']}] {m['content'][:400]}")
            continue
        status, result, rounds, usage = continue_episode(hist, utils)
        ok = False
        if result is not None:
            try: ok = refsol.__dict__[f"task{task}"](case[cid], Res([Msg(m["role"], m["content"]) for m in hist], result), FHIR) is True
            except Exception as e: print(f"refsol error on {cid}: {e}")
        status_full = status + ("Correct" if ok else "Incorrect") if status == "completed" else status
        results.append({"index": i, "id": cid, "status": status_full, "result": result, "history": hist,
                        "doctor_round": k, "doctor_decision": "order" if due else "no order", "lab_value": lab_value,
                        "n_orders": len(orders), "continuation_rounds": rounds, "usage": usage})
        print(f"{cid}: {status_full}  rounds after doctor {rounds}  ({time.time()-t0:.0f}s)", flush=True)
    if a.dry_run: return
    man = {"script": os.path.abspath(__file__), "actor": ACTOR, "split": a.split, "doctor_stage": a.doctor_stage, "handover": a.handover, "handover_guide": HANDOVER_GUIDE if a.handover == "clean" else None, "handover_form": HANDOVER_FORM if a.answer_form else None, "tasks": a.tasks, "sha": hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:12],
           "weak": WEAK, "model": MODEL, "temperature": TEMPERATURE, "max_tokens": MAX_TOKENS, "max_round_after": MAX_ROUND_AFTER,
           "doctor_note_order": DOCTOR_NOTE_ORDER, "doctor_note_no_order": DOCTOR_NOTE_NO_ORDER, "n": len(results), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump({"custom": {"raw_results": results}, "manifest": man}, open(f"{a.outdir}/overall.json", "w"))
    c = {}
    for r in results: c[(r["id"][:5], r["status"])] = c.get((r["id"][:5], r["status"]), 0) + 1
    print("\nsummary (task, status): count"); [print(f"  {k}: {v}") for k, v in sorted(c.items())]
    print(f"wrote {a.outdir}/overall.json")

if __name__ == "__main__": main()
