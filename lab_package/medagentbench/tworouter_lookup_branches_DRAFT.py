#!/usr/bin/env python3
# tworouter_lookup_branches_DRAFT.py v0.1 DRAFT (8 Dec 2026) — for Jonathan's three checks; nothing has been run with it.
# Purpose: the outcomes the LOOKUP router needs for its S option, under the per-stage rule (Jonathan, 8 Dec):
#   weak model first at every stage; a lookup can be escalated to the STRONG model only (never to a human);
#   the strong model does that ONE lookup; its result is the input to the next stage; the weak model goes first again.
# Two passes, because the lab GPU holds one model at a time:
#   --pass strong  (72B served): for every lookup round k of every stored WEAK attempt, the strong model receives the
#                  transcript up to round k (the task and the earlier rounds; NOT the weak model's own attempt at round k
#                  unless --show-weak-attempt) and writes ONE turn. If that turn is a lookup (GET) it is executed read-only
#                  against the record system and the reply is stored. Nothing else is executed.
#   --pass weak    (7B served): for every branch whose strong turn was a lookup, the weak model continues from
#                  [transcript up to round k] + [strong model's lookup] + [record system's reply] under the harness's
#                  own rules, with the rounds that remain (8 minus k), and the finished attempt is scored with the
#                  benchmark's checker for that task.
# The trainer is NOT changed by this file. Human escalation is not touched (decision stage only, known outcome).
# Reuses the tested loop of tworouter_doctor_continuations.py v0.9.2 (chat, record-system rules, scoring).
# Output: <outdir>/strong.jsonl and <outdir>/weak.jsonl, one line per (instance, round); a line is written as soon as
# it is finished, and a finished (index, round) is skipped on a restart. Never overwrites a finished line.
# USAGE: --dry-run [--pass strong|weak]   no model calls: prints counts and the exact input for two branches
#        --smoke                          4 branches only
#        --split trainval | test | all    (default trainval = the 150 instances used for training and validation)
import os, sys, json, time, argparse, collections, urllib.error
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tworouter_doctor_continuations as G            # v0.9.2: chat(), continue_episode(), load_refsol(), Msg, Res
from tworouter_doctor_stage import walk, load as load_eps

VERSION = "tworouter_lookup_branches v0.1 DRAFT 2026-12-08"
TABLE   = os.environ.get("LB_TABLE", "/mnt/hdd/jonathan/runs/mab/training1_table.json")
WEAK    = os.environ.get("LB_WEAK", G.WEAK)
DATA    = os.environ.get("LB_DATA", G.DATA)
STRONG_MODEL, WEAK_MODEL = "Qwen/Qwen2.5-72B-Instruct-AWQ", "Qwen/Qwen2.5-7B-Instruct"
ROUND_CAP = 8                                        # MedAgentBench agent round limit (whole attempt)

def is_lookup(action):                                # same rule as tworouter_trainer.stage_type
    return action.strip().startswith("GET")

def clean(text):                                      # the harness's cleaning of a model turn
    return text.strip().replace("```tool_code", "").replace("```", "").strip()

def branches(W, split_of, which, show_weak_attempt):
    """One branch per lookup round of each stored weak attempt: (index, round k, transcript the strong model receives)."""
    out = []
    for i in sorted(W):
        sp = split_of[i]
        if which == "trainval" and sp == "test": continue
        if which == "test" and sp != "test": continue
        h = W[i]["history"]; agent_pos = [p for p, m in enumerate(h) if m["role"] == "agent"]
        for k, action, _ in walk(W[i]):
            if not is_lookup(action): continue
            cut = agent_pos[k - 1] + (2 if show_weak_attempt else 0)      # +2 = also the weak attempt at round k and its reply
            prefix = [dict(m, actor=("weak model" if m["role"] == "agent" else "harness")) for m in h[:cut]]
            out.append((i, k, prefix))
    return out

def done_keys(path):
    if not os.path.exists(path): return set()
    return {(r["index"], r["round"]) for r in map(json.loads, open(path))}

def pass_strong(a, B, utils):
    path = f"{a.outdir}/strong.jsonl"; done = done_keys(path); t0 = time.time(); c = collections.Counter()
    G.MODEL = STRONG_MODEL
    with open(path, "a") as f:
        for i, k, prefix in B:
            if (i, k) in done: continue
            rec = {"index": i, "round": k}
            try:
                text, usage = G.chat(prefix)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "ignore")
                if e.code == 400 and "maximum context length" in body:
                    rec.update(kind="context limit", action=None, reply=None, usage={})
                    f.write(json.dumps(rec) + "\n"); f.flush(); c["context limit"] += 1; continue
                raise
            r = clean(text)
            if r.startswith("GET"):
                g = utils.send_get_request(r[3:].strip() + "&_format=json")
                if "data" in g:
                    reply = (f"Here is the response from the GET request:\n{g['data']}. Please call FINISH if you have got answers "
                             "for all the questions and finished all the requested tasks")
                    kind = "lookup answered"
                else:
                    reply = f"Error in sending the GET request: {g['error']}"; kind = "lookup rejected"
            else:
                reply = None; kind = "not a lookup (" + (r.split("(")[0].split()[0] if r else "empty") + ")"
            rec.update(kind=kind, action=text, reply=reply, usage=usage)
            f.write(json.dumps(rec) + "\n"); f.flush(); c[kind] += 1
            if sum(c.values()) % 25 == 0: print(f"{sum(c.values())} branches  {dict(c)}  ({time.time()-t0:.0f}s)", flush=True)
    print("strong pass finished:", dict(c))

def pass_weak(a, B, utils, refsol, case, data):
    spath = f"{a.outdir}/strong.jsonl"; assert os.path.exists(spath), "run --pass strong first"
    S = {(r["index"], r["round"]): r for r in map(json.loads, open(spath))}
    path = f"{a.outdir}/weak.jsonl"; done = done_keys(path); t0 = time.time(); c = collections.Counter()
    G.MODEL = WEAK_MODEL; G.ACTOR = "weak model"
    with open(path, "a") as f:
        for i, k, prefix in B:
            if (i, k) in done or (i, k) not in S: continue
            s = S[(i, k)]
            if not s["kind"].startswith("lookup"): continue             # the strong turn was not a lookup: no branch to continue
            hist = prefix + [{"role": "agent", "content": s["action"], "actor": "strong model"},
                             {"role": "user", "content": s["reply"], "actor": "harness"}]
            G.MAX_ROUND_AFTER = ROUND_CAP - k                              # the rounds that remain in the attempt
            if G.MAX_ROUND_AFTER > 0: status, result, rounds, usage = G.continue_episode(hist, utils)
            else: status, result, rounds, usage = "task limit reached", None, 0, []
            cid = data[i]["id"]; task = cid.split("_")[0]; ok = False
            if result is not None:
                try: ok = refsol.__dict__[task](case[cid], G.Res([G.Msg(m["role"], m["content"]) for m in hist], result), G.FHIR) is True
                except Exception as e: print(f"refsol error on {cid}: {e}")
            status_full = status + ("Correct" if ok else "Incorrect") if status == "completed" else status
            f.write(json.dumps({"index": i, "round": k, "id": cid, "status": status_full, "result": result, "history": hist,
                                "strong_kind": s["kind"], "continuation_rounds": rounds, "usage": usage}) + "\n"); f.flush()
            c[status_full] += 1
            if sum(c.values()) % 25 == 0: print(f"{sum(c.values())} branches  {dict(c)}  ({time.time()-t0:.0f}s)", flush=True)
    print("weak pass finished:", dict(c))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pass", dest="which_pass", choices=["strong", "weak"], default="strong")
    ap.add_argument("--split", default="trainval", choices=["trainval", "test", "all"])
    ap.add_argument("--outdir", default="/mnt/hdd/jonathan/runs/mab/lookup_branches_v01")
    ap.add_argument("--show-weak-attempt", action="store_true", dest="show_weak_attempt",
                    help="the strong model also receives the weak model's own attempt at this lookup and the record system's reply")
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    W = load_eps(WEAK); data = json.load(open(DATA)); case = {c["id"]: c for c in data}
    split_of = {t["idx"]: t["split"] for t in json.load(open(TABLE))}
    B = branches(W, split_of, a.split, a.show_weak_attempt)
    per_round = collections.Counter(k for _, k, _ in B)
    print(f"{VERSION} | pass {a.which_pass} | split {a.split} | instances with a lookup {len({i for i, _, _ in B})} | "
          f"branches (lookup rounds) {len(B)} | by round {dict(sorted(per_round.items()))} | strong model receives the weak attempt at this lookup: {a.show_weak_attempt}")
    if a.dry_run:
        for i, k, prefix in (B[:1] + [b for b in B if b[1] == 3][:1]):
            print(f"\n===== index {i} ({data[i]['id']}), lookup round {k}: the strong model receives {len(prefix)} messages =====")
            for m in prefix: print(f"[{m['actor']}] {m['content'][:300]}{' ...' if len(m['content']) > 300 else ''}")
            print("[strong model] <- writes ONE turn here; a GET is executed read-only; then the weak model continues for up to", ROUND_CAP - k, "rounds")
        return
    if a.smoke: B = B[:2] + [b for b in B if b[1] == 3][:2]; a.outdir += "_SMOKE"
    os.makedirs(a.outdir, exist_ok=True)
    utils, refsol = G.load_refsol()
    if a.which_pass == "strong": pass_strong(a, B, utils)
    else: pass_weak(a, B, utils, refsol, case, data)
    json.dump({"version": VERSION, "split": a.split, "show_weak_attempt": a.show_weak_attempt, "branches": len(B), "weak": WEAK,
               "strong_model": STRONG_MODEL, "weak_model": WEAK_MODEL, "temperature": G.TEMPERATURE, "max_tokens": G.MAX_TOKENS,
               "time": time.strftime("%Y-%m-%d %H:%M:%S")}, open(f"{a.outdir}/manifest_{a.which_pass}.json", "w"))
    print(f"wrote {a.outdir}")

if __name__ == "__main__": main()
