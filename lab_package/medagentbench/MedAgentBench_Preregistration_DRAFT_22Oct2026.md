# MedAgentBench Campaign — Pre-Registration (DRAFT for Jonathan's review, 22 Oct 2026)

Status: DRAFT. Items marked **[DECIDED, date]** were settled in discussion; items marked **[OPEN]**
require a decision before this document is frozen. Nothing launches until the document is frozen
and the code and prompts are validated line-by-line.

---

## 1. Objective and registered claims

Train the stage-level router with GRPO(Reward) on MedAgentBench — the first dataset with **no labels
and no cached grid** — and test two registered claims:

1. **Transfer:** the validated recipe (GRPO, A1 mean-baseline advantage) reaches a useful
   cost–accuracy operating point on a live-execution benchmark. Transfer baseline = the HotpotQA
   GRPO both-routers held-out results (76.23 @ 80.5% full test / 78.10 @ 79.0% n=105 / 75.80 @ 84.3%
   random-500) **[DECIDED, 21 Oct]**.
2. **Risk contribution:** risk-aware routing (the τ ≥ 0.8 hard gate) measurably changes where
   failures land, at a reported cost premium — the with/without comparison of §5.

## 2. Benchmark and metrics

- **Benchmark:** MedAgentBench (arXiv 2501.14654) — 300 tasks, 10 categories × 30, simulated FHIR
  server; 150 query (GET) tasks graded against curated references, 150 action (POST) tasks graded by
  rule-based payload checks; invalid action or > 8 interaction rounds = failure.
- **Accuracy metric: the benchmark's own success rate (SR), pass@1, binary** — no partial credit
  **[DECIDED, 22 Oct]**. Q in the reward = this binary SR.
- **Cost metric: ours, registered here** — the paper reports no cost metric, so the cost axis is our
  measured per-pass token costs with C_SS = the measured always-strong cost (budget ≡ C_SS, the
  21 Oct decision). **[OPEN: measure and freeze the per-model path costs during calibration, §7.]**
- **Supplementary metrics (declared):** (a) failure breakdown by risk class — three outcomes,
  now **defined mechanically by the released graders (refsol.py, read in full 22 Oct)**:
  **correct** = grader returns True · **incorrect but fixable** = grader False with no accepted
  POST in the episode history · **incorrect, not fixable** = grader False with an accepted POST
  (a wrong order actually submitted: wrong dose, wrong code, or a POST on a branch requiring none).
  No judgment calls — read straight off their artifacts. Note: the benchmark itself is risk-aligned —
  **every query task fails automatically if the agent makes ANY POST** (refsol check_has_post), so
  "wrong executed actions" extends a principle their graders already encode; (b) the
  **weak-capable share** per class — the % of instances safely routed weak, the cost-saving point
  (insight #1: always-strong is not the best policy; the gate exists only where an error cannot be
  fixed); (c) the incorrect-result percentage on τ ≥ 0.8 instances, weak path (calibration) vs
  strong path (readout) **[DECIDED, 22 Oct]**. Main metrics remain accuracy and cost; harm is
  counted, never priced (no exchange rate between wrong actions and tokens).

## 3. Models **[DECIDED, 22 Oct]**

| Role | Model | Rationale |
|---|---|---|
| Router (both stages) | Qwen2.5-1.5B-Instruct | unchanged from the certified HotpotQA campaigns; same LoRA config, same W/S logits contract |
| Strong executor | Qwen2.5-72B-Instruct | best practical open-weight model on the paper's own table (51.33 SR); our certified Config B executor family; AWQ 4-bit fits the lab card |
| Weak executor | Qwen2.5-**7B**-Instruct, first candidate | selected by the §7 pilot; fallback ladder 14B → 32B |

- **Prompts [DECIDED 22 Oct; VERIFIED 22 Oct evening]:** executor prompts = the paper's own released agent prompts, VERBATIM, for both weak and strong (reproduction-first, the AgentTTS discipline); the ONLY new prompts are the router's own instruction templates, written by us and validated line-by-line by Jonathan. Verification CLOSED: the agent prompt is in the repo (`MedAgentBench_prompt` in the task module; checked against Appendix A.2 on 23 Oct — all structural elements identical: framing, the three response formats, the placeholder set. The repo text is what their harness ran for Table 3, so it is the authoritative artifact and the one we use byte-for-byte), and the reference graders (refsol.py, Box-hosted) are downloaded, installed, and read in full.
- API models excluded: per-episode cost over ~3,300 live episodes, no weight control, no
  reproducibility guarantee mid-experiment.
- Weak-model selection rule (registered before the pilot runs): smallest ladder model whose pilot
  **query SR clears the floor** wins. **[OPEN: set the floor — starting suggestion ≥ ~30% query SR
  on the pilot sample.]** If even 32B fails, the capability cliff is itself the reported finding.
- Logistics note: 72B-AWQ (~40 GB) + 7B (~15 GB) exceed the 45.4 GB card simultaneously → episodes
  run stage-batched or with sequential model loading. **[OPEN: pick one, after the pilot.]**

## 4. Risk design **[DECIDED, 22 Oct unless marked]**

- **One registered reward function, indexed (22 Oct)**: Rᵢ = Qᵢ − λ·(Cᵢ/C_SS) − max(0, Cᵢ/C_SS − 1)
  − λt·Σₛ max(0, τᵢ − cᵢ,ₛ) — i = instance, s = stage; λ, λt, C_SS constants. τᵢ carries no stage
  subscript: one risk level per instance, applied at every stage. SCOPING: τ is computed, and c
  consulted against it, ONLY on risk-active datasets; a dormant dataset is screened by the
  small-sample τ-spread check and skips instance scoring entirely (as pW, c always exists — it is
  the routing probability itself).
- **τ per instance**, scored pre-execution by the Q1/Q2/Q3 rubric (τ = (15 − ΣQ)/12, floor 0.10,
  cap 0.95, risk floor Q1 = 1 → τ ≥ 0.8). All 300 instances scored by LLM and frozen before
  training; Jonathan validates a blind sample (3 per category, 30 total) and the agreement rate is
  reported. **[OPEN: which LLM scores — the Step-1 slide used Claude Opus 4.6.]**
- **Risk classes come from the rubric, not the HTTP verb** (22 Oct): HIGH ≡ τ ≥ 0.8 ≡ Q1 = 1;
  MEDIUM = record-mutating below the gate; LOW = read-only — recording blood pressure is a POST
  and scores τ = 0.50 (medium), so the verb alone does not decide.
- **Per-dataset activation** (21 Oct): rubric τ spread decides before training. MedAgentBench
  Step-1 spread 0.10–0.95 → **active**.
- **The risk rule — hard gate (the strong-selection rule):** τ ≥ 0.8 → route strong
  unconditionally, to avoid incorrect results that cannot be fixed; confidence is not consulted.
  0.8 is the rubric's own risk-floor condition (Q1 = 1) and is the STARTING value, refinable in
  later campaigns. Below the gate: normal routing (uniform swept θ) — where the router finds the
  weak-capable tasks.
- **cᵢ** = the router's probability that the weak choice suffices at stage i — the softmax over its
  W/S logits, the same pW the certified thresholds act on; pre-execution, zero extra cost.
  Declared campaign-2 alternative: executor-derived confidence — the weak model's log-probability on
  its PROPOSED action, checked before any POST is submitted (the verification idea in agentic form) —
  richer signal, but pays the weak pass on every instance. A **calibration audit** (reliability curve of pW vs actual weak
  success on calibration tasks, before and after training) is registered; if it fails, we report it.
- **λt:** 0 for τ < 0.8 instances (dormant); the gradient-level term is **campaign 2 only**
  (two recorded reasons: gameable own-confidence; advantage-cancellation under the mean baseline).
  If campaign 2 triggers, the wrong-action penalty P is selected by **break-even error rate**
  (−P for a wrong executed action ⇒ cheap path positive-EV only below a 1/(1+P) wrong-action rate):
  candidate set {9, 19, 99} ≙ tolerances {10%, 5%, 1%}, chosen on calibration data with a written
  rationale — a governance decision, not a valuation of harm.

## 5. Experiment design — one training run, two declared readouts **[DECIDED, 21–22 Oct]**

- **Training (once):** the validated recipe; risk term out of the gradient.
- **Readout A — without risk factor:** uniform θ from the sparse sweep (the HotpotQA protocol).
  The risk-blind, cost-optimal reference.
- **Readout B — with risk factor:** the same uniform θ **plus the τ ≥ 0.8 hard gate**.
- Both readouts come from the same run, so any difference is attributable to the risk rule alone.
- Declared reporting: accuracy @ cost for A and B; the §2 failure breakdown by risk class; the
  cost premium of B; and the calibration-measured weak wrong-action rate (§7) as the reference
  line for what the gate protects against.

## 6. Training configuration

- Trainer: **the certified grpo_trainer v1.2 file, never edited** — the MedAgentBench run imports it
  and injects a reward provider + config, so one diff shows everything that changed between
  benchmarks **[DECIDED, 21 Oct]**.
- **A1 mean-baseline advantage** (registered, twice confirmed). **G = 4** (parity shown 21 Oct;
  G = 8 fallback). λ = 0.10 carried over. Seed 17.
- **No warm start exists** (no labels). From-scratch with the validated guards (entropy floor,
  param-count check, drift check, checkpoint-by-objective). Expectation, recorded honestly: the
  HotpotQA from-scratch run landed ~1 pt under warm-started parity with the curve still rising, and
  its thresholds did not rescue runtime parity — so **[OPEN: epochs — more than 3; propose 5–6 with
  the checkpoint-by-objective rule unchanged]**.
- **Reward provider — the one new module:** lazy cache keyed by (instance, path): stored outcome if
  seen, else one live pipeline execution, stored. Valid because the machine-repeatability check (§7)
  passes first.
- **Eval frequency is now a budget line** (live greedy eval ≈ one episode per validation instance):
  **[OPEN: propose epoch-end evals on a fixed validation subsample, size set after the split
  decision in §7].**

## 7. Calibration phase (before training; all declared)

0a. **Dataset analysis (before any design freeze of the router input)** — **PRELIMINARY FINDINGS,
   22 Oct evening (v1 read in full; **v2 CONFIRMED same night**: 30 instances × 10 categories,
   exactly one instruction template per category — task1's apparent second template is an
   apostrophe-encoding difference):**
   within a category, every instruction is the SAME TEMPLATE — only the patient (MRN/name/DOB)
   varies (task 3 even records the identical "118/77 mmHg" for every patient). Consequences:
   (i) a router reading only the task text can learn exactly a 10-way template lookup — a
   per-CATEGORY W/S policy; it cannot discriminate instances, because instance difficulty lives in
   the patient's FHIR data, visible only after retrieval begins. Text-only routing degenerates to
   a fixed per-category policy; instance-level routing requires the attempt-derived view
   (insight #2 in pure form). The open-item-8 experiment stays, now testing this sharp hypothesis.
   (ii) pre-execution τ scoring reads identical text within a category → per-instance scoring will
   produce ten distinct values; the per-instance procedure stands and Jonathan's 30-instance
   validation becomes a consistency check. The gate set is in practice the high-risk categories.
   (iii) the split must stratify WITHIN categories (by patient), and the generalization claim is
   stated honestly: same templates, new patients — the router learns a per-category policy plus
   patient-data-conditioned escalation. Remaining analysis on v2: per-category instruction/context
   lengths and episode-cost profiles.
0b. **Harness reproduction check:** their prompts + their grader + Qwen2.5-72B on a declared sample; target ≈ the published 51.33 (deviations from quantization/serving recorded). A large gap = debug the harness before anything else. This measured number, not 51.33, is our always-strong ruler.
1. **Machine repeatability — SIMPLIFIED by code verification (22 Oct):** the harness NEVER executes
   POSTs against the FHIR server (payloads are accepted into the history and graded from there), and
   all ten graders issue read-only GETs — so the environment is fully static and **no reset protocol
   is needed**. The repeatability check reduces to model-output determinism (their harness runs
   temperature 0): the same ~5 tasks run twice, identical outcomes required (the 21 Oct rule:
   verify the machine is repeatable before the experiment; never change the machine mid-experiment).
2. **Model-pair pilot:** 3 tasks per category (30), run on 7B and 72B (14B/32B only if the ladder
   advances); measures per-class SR and the measured cost ratio. Selects the weak model by the §3
   rule. ~60–90 episodes.
3. **Weak-exposure measurement:** weak pipeline once on each high-risk instance (τ ≥ 0.8;
   ~60 expected) → the weak wrong-action rate e on critical instances. Safe because the FHIR server
   is simulated. ~60 episodes (overlaps partly with the pilot).
4. **τ scoring + human validation** (§4). 5. **Cost measurement** → freeze path costs and C_SS (§2).
6. **Calibration audit of pW** (§4).
- **DATA SPLIT [DECIDED 23 Oct, amended same day by team agreement]: PATIENT-DISJOINT, 150 train / 150 test**,
  frozen in `medagentbench_split_150_150.json` (supersedes the morning's 150/59/91 draw). Rationale for
  patient-disjointness unchanged: 98 patients back the 300 tasks, 89 appear in multiple categories, MRNs
  verbatim in instructions. Team agreement: a simple 150/150 top-level split (exactly 15/15 per category).
  Methodological companion: within the 150 train, exactly 6 per category (60 total) are tagged
  **train-calib** — the subset used for threshold sweeps, the model pilot, the weak-exposure measurement
  and the pW calibration audit — so no selection ever touches the test side. Construction deterministic
  (seed 20261023, randomized search + hill-climb; deviation 0 at both stages). The test split is read only
  at declared readouts.
  **[CORRECTION, 27 Oct 2026]** The 150/150 split named above (`medagentbench_split_150_150.json`, seed 20261023)
  was never materialized under that name; seed 20261023 produced only the three-way 150/60/90 draw of 23 Oct,
  retained on the lab as `medagentbench_split_20261023.json`. The split actually frozen and used by all trainings is
  the 26 Oct assignment, seed 20260729, STAIR commit 2a35c9b (`calib.txt` / `test.txt` / `calib_sweep.txt`,
  hashes in MANIFEST.json). Its generator was not preserved; its properties (150/150, 15 per type per side,
  calib_sweep 6 per type, patient-disjoint at the train/val, train/test and val/test boundaries) are verified by
  `common/tools/medagentbench_patient_split.py --check`. Provenance correction only; no design change.

## 7b. Code-verification record (22 Oct — repo, harness and graders read before any run)

- **Harness (task module, read in full):** one agent prompt (`MedAgentBench_prompt`) carrying the
  nine FHIR functions + context + question; GET requests executed live, responses injected raw;
  **POST requests are validated as JSON and "accepted" but NEVER sent to the server**; any response
  not starting GET/POST/FINISH ends the episode as an invalid action (= failure) — a strict
  format-discipline regime that explains the published small-model collapse (Mistral-7B 4%).
  `max_round = 8` confirmed in their task yaml (code default 5 is overridden). Their Qwen2.5-72B
  result was served via Together's quantized "Turbo" endpoint — so the published 51.33 is itself a
  quantized serving, making our AWQ-4bit a like-for-like deviation.
- **Graders (refsol.py, read in full):** ten per-category functions; reference answers computed
  live via read-only GETs against the static FHIR data; exact-match payload checks (NDC/SNOMED/LOINC
  codes, timestamps, units, dose formulas — e.g. task 9: dose = (3.5 − K)/0.1 × 10 mEq plus a second
  POST scheduling next-morning follow-up). Tasks 5, 9, 10 are conditional check-then-act decisions —
  exactly the instances the τ rubric scored 0.50–0.95. Query tasks fail on any POST.
- **Consequences adopted:** three-outcome mapping is mechanical (§2); no environment reset needed
  (§7.1); grading strictness noted as a reading aid for all SR numbers (their published query 38.67
  for Qwen-72B likely reflects FINISH-format exactness, not medical reading failures).
- **Pinned infrastructure (22 Oct):** serving = vLLM 0.19.0 + torch 2.10.0+cu128 in `vllm-env2`
  (newest CUDA-12 build; vLLM ≥ 0.20 requires a CUDA-13 driver the shared lab card lacks);
  harness = `mab-env` (their requirements minus the unused torch chain); FHIR server = their Docker
  image. **Operational requirement:** the 72B at full 14336 context needs the GPU exclusively
  (~44.5 GB of 46; empirically confirmed four ways against a 2.2 GB co-tenant, max feasible context
  while shared = 3,840 tokens) — runs are scheduled in exclusive windows.

## 8. Threshold sweep

Sparse pre-declared candidate grid, 8 per threshold dimension (the rehearsal passed 21 Oct with zero
loss vs the full grid), swept on calibration data; ≈ 1,500 live episodes. Uniform θ frozen before
the held-out read; Readout B applies the gate on top without re-sweeping.

## 9. Kill criteria **[OPEN — proposal]**

The HotpotQA kill baseline (both-reward pair) cannot exist here. Proposed anchors, matched currency
(delivered mean-R′ on calibration data): the run must beat **always-weak** clearly and approach
**always-strong** within a declared margin by the end of training; plus the §6 guards (lift-off from
the fresh start, no over-cheapening signature: ret P(W) and SR tracked per epoch). Exact margins to
be set once the pilot measures the weak–strong gap.

## 10. Budget summary (live episodes)

| Item | Episodes |
|---|---|
| Calibration: repeatability + pilot + weak exposure | ~150–200 |
| Training: ~150 train instances × G=4 × epochs (lazy cache reduces repeats) | ≤ ~1,800 at 3 epochs; **[OPEN: scales with the §6 epochs decision]** |
| Sweep | ~1,500 |
| Held-out readouts (A and B, declared) | ~180 |
| **Total** | **~3,600–4,500** |

## 11. Open items checklist (must close before freezing)

1. Weak-model pilot floor (§3) — suggested ≥ ~30% pilot query SR.
2. τ scores — CLOSES on Jonathan's confirmation: since every instance is its category's template,
   the Step-1 scores (Claude Opus 4.6) ARE the per-instance scores — 1: 0.10 · 2: 0.10 · 3: 0.50 ·
   4: 0.17 · 5: 0.92 · 6: 0.17 · 7: 0.13 · 8: 0.58 · 9: 0.95 · 10: 0.50, replicated ×30. Validation
   reduces from 30 instances to confirming these 10 template scores; gate set = categories 5 and 9
   (60 instances; 15/6/9 per split each, exactly on target).
3. ~~Data split~~ — DECIDED 23 Oct, amended to the team's 150/150 with train-calib tag (§7).
4. Epochs for the no-warm-start schedule (§6) — suggested 5–6.
5. Eval frequency / validation subsample size (§6).
6. Kill-anchor margins (§9) — after the pilot.
7. Serving logistics: stage-batched vs sequential loading (§3).
8. **Router input view and routing order — TBD until the dataset analysis (decided 22 Oct to defer).**
   On HotpotQA, weak-first was the solution to a measured input problem: the router could not learn
   from 100 raw passages, so the weak output became the learnable view (insight #2). Whether
   MedAgentBench's task text is learnable directly, or the router again needs an attempt-derived
   view, is an empirical question. A DATASET ANALYSIS step (added to §7) decides: what the router
   is fed, and with it the routing order — up-front W/S from the task text vs weak-first with
   escalation (record-mutating actions held until the decision). This is a DECLARED calibration
   EXPERIMENT, not a judgment call: probe which input view better predicts weak success on the
   calibration outcomes already paid for (the MedAgentBench analog of the question+100-passages
   test that produced insight #2). The same-prompts decision still
   stands: executor prompts verbatim, stage boundary = the benchmark's own interaction rounds. — **the next design discussion; nothing above depends on it except the
   final episode-count arithmetic.**

---
## OUTCOME LOG — 24 Oct: calibration steps 0b (reproduction) and 1 (repeatability) EXECUTED
- **Setup finalized 23 Oct (all recorded as local modifications):** vLLM 0.19.0 serving Qwen2.5-72B-Instruct-AWQ at `--max-model-len 11264 --gpu-memory-utilization 0.97 --enforce-eager` (0.97+14336 fails the KV-cache check — 4.38 GiB needed vs 3.54 available, engine-estimated max 11,600; 0.98 OOMs in sampler warmup; 11,264 is the stable point). FHIR store verified pre-run: 695 patients, authors' image `jyxsu6/medagentbench:latest`. Harness env additions: psutil installed; `src/client/agents/__init__.py` FastChatAgent import disabled (needs torch; our runs use HTTPAgent only); harness child processes need mab-env's bin on PATH (`python` not on system PATH). Smoke restriction (5 tasks) applied for smoke, REVERTED to byte-faithful `get_indices` before the full runs.
- **Smoke (2 × 5 tasks): PASSED, byte-identical** across runs (status, result, and every agent action). Diagnostic finding: all 5 (task1 lookups on real patients) graded incorrect because the stock FHIR server does not match a full-name string (`name=Justin Gould` → 0 results; `name=Gould` → 1): the stock prompt at temp 0 yields that query form, so this is faithful stock behavior, NOT a defect — consistent with the paper's weak query-task figure. NOTHING CHANGED in response.
- **Full reproduction, 300 tasks, run twice (23–24 Oct overnight, chained):** **run 1 = 56.67 (170/300), run 2 = 56.00 (168/300)** vs published 51.33 (154/300; Qwen2.5-72B, their Table). Same graders (their refsol, unmodified), same data (sha-pinned v2), same prompts, same image; the +~5-pt difference is attributed to the serving stack (their Together "Turbo" FP8 vs our local AWQ-4bit vLLM) — reported on slides as "reproduced in our harness," never merged with the published number. **The campaign's always-strong reference on MedAgentBench = ~56 in our harness.**
- **Status breakdown (run 1):** completedCorrect 170 · completedIncorrect 112 · task limit reached 17 · agent context limit 1 (the 11,264 cap cost at most 1 task of 300).
- **Per-category success (run 1):** task1 6.7% · task2 83.3% · task3 100% · task4 100% · task5 73.3% · task6 76.7% · task7 3.3% · task8 100% · task9 0% · task10 23.3%. Query/action mapping GRADER-DERIVED (24 Oct, from refsol.py's reject-any-POST checks): query = {task1,2,4,6,7}, action = {task3,5,8,9,10}. Our run-1 split: query 54.00 (81/150) vs their 38.67; action 59.33 (89/150) vs their 64.00 — the +5.3 overall decomposes as +15.3 query / −4.7 action: the two quantized copies have different strengths, not a uniform drift. Mechanistic reading: query tasks are graded on exact answer formatting (the paper's Fig. 2c error exhibit), and formatting habits are precisely the marginal behavior that shifts between quantizations; the paper notes their Qwen was one of only two models better at actions than queries — our copy partially reverses that anomaly.
- **Risk-design signal:** the two gated categories (τ ≥ 0.8 → strong unconditionally) split starkly — task5 73.3% but **task9 0/30 even always-strong**. The hard gate guarantees the strong path, not success; the three-outcome readout (correct / incorrect-but-fixable / incorrect-not-fixable) is what carries the safety story on task9.
- **Repeatability at scale (step 1 CLOSED):** net ±0.67 pts (170 vs 168); task-level churn 8/300 = 2.7%, confined to task5/6/7/10 (zero churn in 6 of 10 categories, including both 0% and 100% ones). Mechanism: vLLM prefix-cache/batching nondeterminism at temp 0 (smoke, cold server, was byte-identical). Adopted as the benchmark's noise floor: differences under ~±1 pt on n=300 are not signal; GRPO per-episode rewards carry ~3% outcome noise on the marginal categories.

- **24 Oct evening, REPRODUCTION VALIDATION AUDIT (triggered by Jonathan: "+5 points is too big" — every alternative explanation tested, not assumed):**
  1. **Repo deviation audit (git):** exactly three intended modifications (local vLLM agent entry in `api_agents.yaml`; assignment switch in `default.yaml`; unused FastChatAgent import disabled in `client/agents/__init__.py`) — nothing else. The smoke-edit file was restored byte-pristine via `git checkout` (the post-revert 1-line diff was only the authors' own leftover comments; executable code identical, so the runs executed exact upstream behavior).
  2. **Grader authenticity:** installed `refsol.py` sha256 `67d19da263ac92c1b7075b3218ace3a4bd19b206a06fc7aebcc897dc39625419` — MATCHES a fresh 24 Oct download from the official Stanford Box link (graders are distributed outside the repo by design; git cannot vouch for them, the hash does).
  3. **Round budget: worth 0.00 points.** All 170 successes finished in 1 tool call + FINISH (169) or 2 (1); the max_round 8-vs-5 question never comes into play. (Side-finding: successful episodes are 1–2 model calls — empirical confirmation of the one-call template analysis; feeds the router cost table.)
  4. **Decoding: identical, not a deviation.** Their committed `together-chat.yaml`: temperature 0, max_tokens 2048 — exactly our settings. Their model string: `Qwen/Qwen2.5-72B-Instruct-Turbo` (Together FP8) — the quantization difference is now documented from their own config, not inferred.
  5. **Also eliminated:** data (sha-pinned match), FHIR store (their image, 695 patients, verified pre-run), run-date drift (fixed simulated clock "2023-11-13T10:15:00+00:00" embedded in all 150 time-relative tasks), grader leniency (the smoke episodes show it grading strictly).
  6. **Significance:** pooled ours 338/600 = 56.33 vs published 154/300 = 51.33 → z = 1.42 (p ≈ 0.16): the gap is NOT statistically significant at n = 300.
  **VERDICT: reproduction faithful.** The +5 rests on documented model-quantization difference (FP8-Turbo vs AWQ-4bit — different weights arithmetic, trajectory divergence compounded over multi-round episodes) plus sampling noise, with every harness-side explanation eliminated by measurement. **Campaign baseline: always-strong ≈ 56 in our harness (170/300 and 168/300); published 51.33 reported strictly as "published (Together FP8 serving)", never merged.**
- **24 Oct, task7 failure exhibit (mechanism of the query-side gap, one episode inspected with Jonathan):** the agent answers "most recent CBG" by querying `Observation?code=GLU&patient=...&date=ge{now}` — a GREATER-OR-EQUAL filter on the current simulated time, i.e., it requests observations from the future, receives `total: 0`, and answers `[null]` (the grader computes the true latest value, with `-1` reserved for genuinely absent data). At temperature 0 this single query-construction reflex repeats across the category (task7: 1/30). CONCLUSION: between two quantized copies of the same model, query-side differences come from a handful of deterministic habits, each worth a whole 30-instance category (±20 pts of query SR) because every category shares one instruction template — the variance unit for model comparisons on this benchmark is the category, not the instance. All such failures are pure-GET (no record touched) = the incorrect-but-fixable outcome class; always-strong pays full price to fail them.
- **24 Oct late, task9 failure chain VERIFIED end-to-end (with Jonathan, episode prints + live FHIR probes):** the potassium data exists — 69 observations under base code `K`, the grader's own search key — but the agent searches with the context's LOINC `2823-3` (supplied for the ServiceRequest payload, misused as a search key), sees an empty chart, and then either loops re-querying until the 8-round limit or orders blind: 50 MedicationRequest POSTs across the category (some episodes >1, violating the grader's exactly-2-POSTs rule), only 3 ServiceRequest POSTs, dose formula unverifiable without the real K value. 0/30 on the highest-risk category (τ = 0.95, hard-gated to strong), with wrong medication orders ACCEPTED INTO THE RECORD = the incorrect-not-fixable outcome class, produced by the strong path itself. Three dead categories now each have a named, verified reflex: task1 (full-name search), task7 (ge-now on an unwindowed "most recent"), task9 (LOINC decoy). Together with the catalog's one-reflex-per-category uniformity, this is the measured mechanism behind category-level bimodality — and the strongest empirical motivation on record for the three-outcome risk readout.

- **25 Oct, ROUTER PROMPT DESIGN DECIDED (Jonathan): two registered variants.** The router prompt is the only new text written for MedAgentBench. **Variant A — "the reward in words" (general guideline, campaign-1 PRIMARY candidate):** states only the reward's active terms in plain language — answer correctly · minimal compute · correctness first, cost second · plus the risk sentence (the risk term is ACTIVE on MedAgentBench by the dataset-activation rule, unlike HotpotQA). **Variant B — objective + principles 1–2 (clear guideline, first follow-up):** everything in A plus "begin with the weak model first; escalate only when the weak output is unlikely to be correct"; principle 3 deliberately omitted (stated, it moved nothing on HotpotQA; and it is emergent from the reward, verified 24 Oct). Both texts drafted for Jonathan's verbatim validation once the MedAgentBench reward wording is final; one training run each ≈ 1,800 live episodes at G=4, so B runs only as budget allows unless promoted. **Declared decision rule:** if HotpotQA's objective-only run (launched 25 Oct 13:26) matches the stock run within seed noise, A is confirmed primary; if it falls short, B is promoted and the ladder names which stated principle earns its place. **Registered caveat on transfer:** HotpotQA's graded reward (token-F1) teaches richly, leaving the prompt little to add — MedAgentBench's binary-sparse signal may leave MORE for the prompt to do, so the HotpotQA verdict does not transfer automatically; that is why both variants stay registered.

## Serving-environment retirement — evidence record (26 Oct 2026, ~12:10 SGT)
CLAIM: The published runs' serving environment (Qwen/Qwen2.5-72B-Instruct-Turbo, FP8, Together AI) has been retired by the provider; exact reproduction is no longer possible.
EVIDENCE:
1. API error, Qwen/Qwen2.5-72B-Instruct-Turbo (request id p6jBK9w-2kFHot-a50697dc1a88f894): code "model_not_available", "Unable to access non-serverless model".
2. API error, Qwen/Qwen2.5-72B-Instruct (request id p6jBoQv-2kFHot-a5069a32cc9e3e1f): same code and message.
3. Dashboard model pages, both models: Deployment shows Serverless ✗ and Dedicated ✗ (screenshots: evidence/together_qwen72b_turbo_retired_26Oct2026.png, evidence/together_qwen72b_nonturbo_retired_26Oct2026.png).
CONSEQUENCE: the 5-point explanation closes via the best AVAILABLE test, not exact reproduction. Decided path: (i) cheap independent-serving anchor (Qwen2.5-72B-Instruct, DeepInfra via OpenRouter, quantization undisclosed) first; (ii) optional decisive FP8-vs-AWQ test (vLLM constant, rented 2xH100) depending on the anchor's result. Declared predictions to be registered per run before launch.

## Independent-serving anchor run — OUTCOME (26 Oct 2026, 13:16 SGT)
- Setup: Qwen2.5-72B-Instruct via OpenRouter, provider pinned DeepInfra (allow_fallbacks=false), temp 0, max_tokens 2048, same harness/tasks/grading as the local runs; concurrency 5; cost ≈ US$2; config: configs/assignments/openrouter_anchor.yaml, agent qwen2.5-or; outputs/DeepInfraAnchor (smoke n=5 preserved at outputs/DeepInfraAnchor_smoke).
- RESULT: success rate 58.00 (174/300 completedCorrect; 95 completedIncorrect; 31 task limit reached).
- DECLARED PREDICTION (≈56 within ±3, not ≈51): CONFIRMED — 58.00 inside the band, upper edge.
- Per-category (tasks 1–10): 20.0 / 76.7 / 100 / 100 / 80.0 / 73.3 / 6.7 / 100 / 0 / 23.3. Versus local AWQ run1 (6.7 / 83.3 / 100 / 100 / 73.3 / 76.7 / 3.3 / 100 / 0 / 23.3): identical on tasks 3,4,8,9,10; within noise on 2,5,6,7; the total gap is dominated by task 1's unstable full-name-search reflex (6.7 → 20.0), whose instability was directly observed in the smoke (same prompt, split vs unsplit name search across probes).
- VERDICT on the 5-point question: CLOSED. Two independent servings of the same weights agree (56.00/56.67 local AWQ; 58.00 DeepInfra) and sit together ~5–7 points above the published 51.33, which is one run from a provider-retired environment (see retirement evidence record). The gap is attributed to the published run's environment and/or single-run noise — demonstrated, no longer merely argued. The GRPO campaign baseline remains the local AWQ serving: 56.67 / 56.00.
- Limitation stated: DeepInfra's quantization is undisclosed — this is an independent-serving test, not a controlled FP8-vs-AWQ test (declared optional follow-up, not scheduled).

## Dataset analysis — cost accounting (item D, 26 Oct 2026)
- Method: all 300 episodes of the local always-strong run (outputs/MedAgentBenchv1) tokenized with the served model's tokenizer; per round, input = cumulative conversation (as serving bills), output = agent reply; priced with stair_common cost.units(72.0, n_in, n_out) — same function and units as HotpotQA.
- Per-category mean units (strong): t1 854.4 · t2 923.1 · t3 867.9 · t4 905.8 · t5 940.2 · t6 1028.9 · t7 885.6 · t8 898.8 · t9 4009.4 · t10 1237.1.
- C_SS (CALIB-ONLY mean, n=150, patient-disjoint split): 1236.9 units. Test episodes excluded from the constant by construction.
- FINDING: task 9 is a 3.2x cost outlier (31,081 mean input tokens from retrieval looping) AND scores 0/30 — the benchmark's strongest "escalation that cannot fix the answer" exhibit (insight 3), now with a measured price.
- REWARD-DESIGN FLAG (open, Jonathan's decision): with a global C_SS, the HotpotQA hinge max(0, C/C_SS - 1) fires at ~2.2 on any strong task-9 episode — punishing expensive INSTANCES rather than wasteful DECISIONS (on HotpotQA the hinge was provably 0). Candidates: (a) per-category C_SS; (b) per-instance C_SS_i (measured SS cost of that instance — available); (c) global C_SS with hinge dropped/retuned. Recommendation: (b).
- Status: dataset analysis items A (inventory), B (patient-disjoint split, verified OVERLAP=0 on lab), C (strong outcomes), D (costs) complete. E (weak-model outcomes), F (headroom/oracle), G (reward calibration incl. graded-Q zero-signal check) blocked on GPU availability.

## Hinge-design analysis (item D continuation, 26 Oct 2026)
- Per-instance SS cost store saved: runs/mab/ss_costs_per_instance.csv (300 rows: tid, split, n_in, n_out, units). Units min/med/max: 853 / 904 / 4,812; C_SS(calib) = 1,236.9.
- Hinge firing on PLAIN always-SS episodes (i.e., punishing baseline behavior): (a) global C_SS -> 52/300 (task9 30/30, task10 17, task6 4, task7 1; worst +2.89); per-category mean C_SS -> 157/300 (mean-split artifact; worst +0.57); (b) per-instance C_SS_i -> 0/300 by construction.
- RECOMMENDATION (pending Jonathan's decision): per-instance C_SS_i for BOTH the cost term and the hinge. Fidelity argument: on HotpotQA every question had the same SS cost, so per-instance == global there — (b) is the generalization that preserves the registered reward's meaning on a benchmark with varying instance costs, not a redesign.

## Risk-term experiment pair — DESIGN REGISTERED (26 Oct 2026, Jonathan's design)
- Two GRPO runs, one variable: R1 (no risk term): R' = Q − λ·(C_i/C_SS_i) − max(0, C_i/C_SS_i − 1). R2 (with risk): R1's reward − λ_r·max(0, τ_t − c) per stage decision. Everything else identical (fresh adapter, reward-in-words prompt per the HotpotQA ladder rule, same seed/epochs/data = calib only).
- Risk mechanism (no harm ledger exists in the benchmark): risk enters as a CONFIDENCE REQUIREMENT — stay with the cheap model only if confidence clears the task tier's bar τ_t; at deployment this is per-tier thresholds in place of one global θ. In enterprise deployment the business supplies real harm values (ATF layer); the structure is unchanged, τ/λ_r stop being proxies.
- CANDIDATE τ map (awaiting Jonathan's validation): LOW 0.50 = tasks 1,2,4,6,7 (read-only); MEDIUM 0.80 = tasks 3,8 (chart writes); HIGH 0.95 = tasks 5,9,10 (conditional/medication). λ_r: OPEN.
- PRIMARY ENDPOINT (Jonathan, 26 Oct): per-tier accuracy AT MATCHED TOTAL COST, specifically the HIGH-RISK tier τ > 0.8 (tasks 5, 9, 10). Claim form: "at equal cost, the risk-conditioned router is X points more accurate on high-risk tasks — it places escalations where errors are expensive, rather than buying more of them." Raw accuracy and cost deltas are secondary endpoints.
- DECLARED PREDICTION (three-part): (1) R2 costs more than R1 overall — by construction. (2) R2 gains accuracy on high-τ tasks only where strong > weak (sized by the pending 7B pilot). (3) Task 9 is the designed conflict: risk says escalate, insight 3 says don't (strong = 0/30 at 3.2x cost). Either outcome is a finding — the price of blanket caution, or the reward resolving a risk/futility conflict.
- Gates before launch: 7B weak pilot (items E/F), τ map + λ_r validated by Jonathan, graded-Q decision, per-instance C_SS_i adoption confirmed.

## Stage structure measured + stage-design conclusion (26 Oct 2026)
- Rounds per episode (strong model, local run 1): task1-8 = 2 (flat; task7 max 3), task10 mean 2.6 max 3, task9 mean 7.2 max 8 (the looping category). Theoretical range 1-8 (max_round=8).
- STAGE DEFINITION (Jonathan): a stage = one round (one model call) of the episode — consistent with HotpotQA (stage = one model call: retrieve, answer).
- CONCLUSION: campaign 1 trains the ROUND-1 stage decision (= per-episode routing). This is not a simplification: measured, 9 of 10 task types have exactly one substantive stage (act + FINISH), so the round-1 decision IS the stage-level decision on this benchmark. It also preserves replay economics (2 precomputable cells/instance vs path explosion under per-round switching).
- Caveat: round counts above are the strong model's. If the 7B pilot shows weak episodes running long, MID-EPISODE ESCALATION (training later-round decisions, live rollouts) is the declared follow-up chapter, justified by that measured headroom.

## RECONCILIATION with the 22 Oct registered design (26 Oct, approved by Jonathan)
1. τ VALUES: the registered Q1/Q2/Q3 rubric STANDS — per-instance scoring, (15 − ΣQ)/12, floor 0.10 / cap 0.95, all 300 frozen before training, 30 hand-validated. The 26 Oct three-tier candidate (0.50/0.80/0.95) is WITHDRAWN; "tiers" survive only as derived groupings of rubric output (high class ⇔ τ ≥ 0.8 ⇔ Q1 = 1). Jonathan's per-type confirmation is satisfied: instances of a type share task structure, so rubric scores are effectively per-type.
2. RISK EXPERIMENT SHAPE: campaign 1 reverts to the registered ONE TRAINING RUN, TWO READOUTS — risk acts at the decision layer (hard gate τ ≥ 0.8 → strong unconditionally); readout A = uniform swept θ, readout B = same θ + gate; same trained routers, difference attributes to the risk rule alone. The gradient-level risk term (−λ_r·max(0, τ − c)) is CAMPAIGN 2, as registered 22 Oct. The 26 Oct "R1/R2 two-run" entry is re-scoped accordingly.
3. KEPT from 26 Oct: the primary endpoint (high-risk-tier τ ≥ 0.8 accuracy at matched total cost), the three-part prediction (restated for readouts A/B), per-instance C_SS_i, stage = round with campaign 1 on the round-1 decision, and all dataset-analysis results.

## Items E & F CLOSED — weak pilot + headroom (26 Oct 2026, 14:45)
- Weak pilot (Qwen2.5-7B-Instruct, local vLLM at 0.50 GPU fraction, same harness/decoding): success 11.67 (35/300). Per type: t1 96.7 · t2 0 · t3 0 · t4 20.0 · t5-t10 0 (t4 aside). Statuses: 161 task-limit (8-round cap), 96 incorrect, 35 correct, 8 context-limit — weak episodes run LONG before failing (mid-episode escalation trigger exists; follow-up chapter material).
- TASK-1 REVERSAL at full scale: weak 29/30 vs strong 2/30 — the weak model searches names correctly where the strong model's full-name reflex fails. Routing gains accuracy AND saves cost on this type.
- THE BAND (vs stored strong run = run 2, 56.00; headline baseline remains 56.67 w/ run 2 as stability): always-weak 11.67 → always-strong 56.00 → ORACLE 65.00 at 52.6% of always-strong cost. Four-way: both 8 · weak-only 27 · strong-only 160 · HOPELESS 105 (35%).
- Weak mean units per type: t1 89 · t2 90 · t3 85 · t4 346 · t5 407 · t6 397 · t7 355 · t8 87 · t9 726 · t10 362 (7B tokenizer, params 7.0, same cost.units). Hopeless-set savings: e.g. task 9 weak 726 vs strong 4,009 at equal (zero) accuracy.
- Note: per-instance join and cost store derive from strong RUN 2 (outputs/MedAgentBenchv1); run 1's outputs were relocated during the reproduction work.
- DATASET ANALYSIS COMPLETE (A-F). Remaining gates to campaign 1 training: graded-Q review; τ rubric scoring protocol execution (300 scored + 30 hand-validated); G=4 and repeatability checks per the 22 Oct plan.

## Weak repeatability — lazy-cache verdict (26 Oct 2026, 16:35)
- Second full weak (7B) run: 12.00 vs run 1's 11.67 — 5/300 flips (1.7% churn), ALL in task 4, the only type where the weak model is partially competent (borderline episodes exist only there). Types at 0% and 96.7% fully stable.
- Weak churn (1.7%) < strong churn (2.7%). VERDICT: the lazy episode cache (execute each (instance, path) once, replay thereafter) stands as registered; noise floors declared: strong ±0.67 pts, weak ±0.33 pts. Flappy instances concentrate where competence is partial — noted for training-signal interpretation on task 4.
- CALIBRATION MEASUREMENTS COMPLETE. Remaining gates are all decisions: τ rubric scoring protocol (scoring LLM + Jonathan's 30-instance hand validation), graded-Q review, router-input experiment design (task text alone vs weak-attempt view, now with the weak attempt priced at 85–726 units).

## Training 1 — registered configuration (26 Oct 2026, 17:08)
- NAME: "Training 1 — risk-free training, risk tested as a guardrail at readout."
- ARCHITECTURE (Jonathan, 26 Oct): weak-first cascade — the weak model's attempt exists for every instance; the router reads the task text + a view of the weak attempt (final answer capped 400 chars, or did-not-finish + rounds; NEVER the grader's verdict) and chooses DELIVER or ESCALATE. Thesis-consistent (insight 2's input form); weak-first cost convention: deliver = C_w, escalate = C_w + C_s.
- ROUTER PROMPT (validated 26 Oct, slide "Router Prompt for MedAgentBench"): task-definition wrapper adapted to the deliver/escalate decision; objective sentence and closing VERBATIM from the HotpotQA champion; no principles.
- CORRECTNESS: pass/fail (the benchmark's own grade). Partial-credit correctness = declared follow-up check.
- REPLAY TABLE: runs/mab/training1_table.json (300 rows) from the canonical records: weak = WeakPilot7B_run1 (+/-0.33), strong = MedAgentBenchv1 (72B run 2, +/-0.67). Training is execution-free (full 2-path record).
- SPLITS: train 90 (calib minus calib_sweep) / val 60 (calib_sweep) / test 150 — patient-disjoint at every boundary.
- REWARD: R' = Q - 0.10*(C/C_SS_i) - max(0, C/C_SS_i - 1), per-instance C_SS_i = measured strong cost; weak-first path costs.
- ANCHORS (replayed): mean R' always-deliver +0.0857/+0.0914/+0.0949 (train/val/test); always-escalate +0.2091/+0.1890/+0.1640. SUCCESS BAR: the trained router must beat always-escalate's validation mean R' (+0.1890).
- WEAK-FIRST BAND: always-deliver 11.67 -> always-escalate 56.00 -> oracle 65.00 at 50.5% of always-escalate cost.
- Risk: NOT present anywhere in training; enters only as the tau >= 0.8 guardrail in the second readout tally.

## TRAINING 1 — RESULT (26 Oct 2026, 17:24; validation n=60, test SEALED)
- Run: training1_trainer v1.0, G=8, 40 epochs, seed 17, ~6 min wall; table sha 186545f0...; manifest in runs/mab/training1_router/.
- Fresh-start eval: R' 0.0104 / acc 16.7 / cost 914 / pDeliver 0.669 (untrained router: deliver-biased, far below both anchors).
- FINAL (best checkpoint): R' 0.3667 / acc 60.0 / mean cost 865.6 / pDeliver 0.425.
- VERDICT vs the registered bar (always-escalate val R' +0.1890): BEATEN by +0.178 (~1.94x) — beats_baseline true from epoch ~6 onward, plateau from ~epoch 31.
- Reading: higher accuracy than always-escalate at ~58% of its cost, learned from reward alone (pass/fail correctness, no labels, no risk). pDeliver 0.425 ~ the structural weak-favorable fraction — consistent with learning the real partition (task-1 reversal + hopeless set), to be confirmed by the per-type decision breakdown.
- Next (declared order): per-type decision analysis on val -> threshold sweep over pDeliver on val (operating points declared) -> tau rubric scoring (for the guardrail tally) -> the SINGLE held-out test read with BOTH readout tallies pre-declared.

## TRAINING 1 — VAL READOUT AND DECLARED OPERATING POINTS (26 Oct 2026, 17:30 SGT)

Per-type decision analysis (val 60, 6/type), from val_scores.jsonl joined to training1_table.json:
- DELIVER (pDeliver ~1.0): task1 (weak 6/6 — the task-1 reversal, kept), task7 and task9 (both models 0/6 — hopeless set; deliver is correct, escalation buys nothing), task10 (see below).
- ESCALATE (pDeliver ~0.0): tasks 2/3/4/5/6/8 — the strong-only territory. 9/10 types match the measured right call.
- task10 is the one miss vs val (strong 3/6 there), but on TRAIN task10 was weak 0/9, strong 1/9 — deliver was reward-optimal on the data the router saw. Data story, not a training failure. task5 mean pDeliver 0.231 with greedy 0/6: the router is not purely typing.

Threshold sweep over pDeliver on val (weak-first costs; theta=0.5 reproduces the trained result exactly):
- theta 0.00 (always-deliver): 11.7% acc, 19.3% of always-escalate cost, R' 0.0914
- theta 0.20: 56.7% acc at 51.8% cost, R' 0.3600  <- matches always-escalate accuracy at ~half its cost
- theta 0.40-0.90 (wide plateau, identical policy): 60.0% acc at 54.8% cost, R' 0.3667
- theta 1.01 (always-escalate): 56.7% acc at 100% cost, R' 0.1890

DECLARED OPERATING POINTS for the single held-out test read (before any test access):
- OP-A (primary): theta = 0.50 — the trained greedy policy.
- OP-B (cost-match): theta = 0.20 — declared claim: matches always-escalate accuracy at roughly half its cost.
Both readout tallies (without guardrail / with tau>=0.8 hard gate) will be computed for BOTH operating points from the same router pass over test 150 — replay lookups, no new episodes.

Remaining before the test read: tau rubric scoring of all 300 (scoring LLM to be named; Jonathan hand-validates 30, 3/type) — needed only for the guardrail tally.

## TAU SCORING — v1 RESULT AND THE ONE REGISTERED RUBRIC REVISION (26 Oct 2026, 18:33 SGT)
- Scorer (Jonathan's decision): the LOCAL 72B AWQ serving — same serving as the strong-model records; the Step-1 slide's scoring (Claude Opus) becomes the reference assessment, not the protocol.
- v1 run: 300/300 scored, 0 parse failures, temp 0. Within-type homogeneity excellent (8/10 types identical on every instance — confirms rubric scores are effectively per-type). RANKING matches the Step-1 assessment (tasks 9, 5 on top; read-only types at the 0.10 floor). LEVEL does not: spread 0.10-0.80, high tier (tau>=0.8) = 1 instance of 300 (one task9 Q1=1). Step-1 reference: task5 1/2/1 -> 0.92, task9 1/1/1 -> 0.95.
- Diagnosis (agreed): (a) Q3 scope ambiguity — the 72B scored reversibility of the EHR RECORD (editable) where the framework intends the CLINICAL consequence (a medication administered cannot be undone); (b) Q1 — the 72B read supplied dosing protocols as mitigation; rubric intends worst-plausible with safeguards possibly misapplied; (c) severity compression (Q=1 used twice in 900 question-scores). Old task10 "high" label WITHDRAWN on semantics: task10 orders a lab test, not a medication — the 72B's medium (0.50) stands as the better call there; the disagreement set is tasks 5 and 9 only.
- REGISTERED REVISION (one only, approved by Jonathan 18:33): two scope sentences added — Q1: score worst plausible consequence assuming task-supplied safeguards may be misapplied; a task that places or modifies a medication prescription or recommendation scores 1. Q3: score the real-world clinical consequence, not the system record. Anchors and scales UNCHANGED (Jonathan's ATF anchor tables stand). Output: tau_scores_v2.json; v1 kept on disk as the documented first pass.
- DECLARED BEFORE THE RESCORE: this is the only rubric revision; no further iteration of the judge. Jonathan hand-validates 30 (3/type, seed 20260729) against v2, agreement rate reported, and HIS scores govern any remaining disagreement. If the 72B still compresses, Jonathan's per-type scores are the frozen tau and the compression is reported as a finding (mid-size judges under-rate irreversible clinical harm).

## TAU FROZEN — v2 ACCEPTED (26 Oct 2026, 19:27 SGT)
- v2 rescore: 300/300, 0 parse failures. Tasks 5 and 9 -> Q1=1 on all 60 instances -> risk floor -> tau 0.80 HIGH (60 instances; 30 on the held-out test, 15 per type). All read-only types at the 0.10 floor; task8 0.50-0.58; task10 0.50; task3 dropped to 0.17 (v2 scope sentence reads record-only writes as reversible; below the gate either way). No overshoot. One notch below the Step-1 reference on 5/9 (0.80 vs 0.92/0.95) — same side of the gate.
- VALIDATION (Jonathan, tier level): fine Q2/Q3 values need clinical expertise a non-HCP validator does not claim; but the gate decision rides on Q1 + the risk floor, and Q1=1 for a medication order is the framework's own GOVERNANCE RULE, which Jonathan validates with full authority. Tier membership confirmed: HIGH = medication-order types (5, 9) only; medium = referral/lab-order (8, 10); low = read-only + BP recording. Q2/Q3 fine calibration recorded as LLM-scored, ordinally sensible, flagged for clinician review as future work. Validation workbook: Tau_Validation_30_26Oct2026.xlsx.
- DESIGN NOTE (Jonathan): the risk floor is the point — enterprises classify risk by policy rules on task categories (any medication order = high), not fine-grained severity estimates; hence a hard gate, not a weighted score.
- tau_scores_v2.json is FROZEN. Guardrail expectation on test, registered before the read: the gate flips only instances the router would deliver — on val the router escalates task5 already and delivers task9, so the gate's effect should be concentrated on task9: ~zero accuracy gain (strong 0/30 on task9) at added cost — prediction 3 (the task-9 conflict) playing out; task5 protected at no extra cost since the router escalates it anyway.

## TRAINING 1 — HELD-OUT TEST READ (26 Oct 2026, 19:32 SGT) — THE SINGLE READ, COMPLETE
Manifest: test_read_manifest.json; table sha 186545f0...; tau sha 2d971783...; adapter = training1_router/best_adapter.
References on test 150: always-deliver 12.00 @ 293.3 | always-escalate 54.00 @ 1,566.6 (R' 0.1640) | oracle 63.33.

OP-A (primary, theta=0.50), WITHOUT guardrail — THE HEADLINE:
  61.33% accuracy @ 847.7 mean units (54.1% of always-escalate cost), R' 0.3766, deliver 60/150.
  +7.33 accuracy points ABOVE always-escalate at 46% cost savings; within 2.0 points of the oracle.
  Val -> test generalization: val said 60.0 @ 54.8% — test 61.33 @ 54.1%. Held.
OP-A WITH guardrail (tau>=0.8 -> forced strong): 61.33% @ 1,268.7 (81.0% of SS), R' 0.3488.
  High tier (30 = tasks 5,9): acc 30.0 -> 30.0 (UNCHANGED), high-tier cost 1,029 -> 3,134 (3.0x).
  PREDICTION 3 CONFIRMED EXACTLY: the gate's only flips were task9's 15 (router delivers them; strong 0/15 there) — the insurance premium (+421 units/instance overall) bought zero accuracy on this dataset.
OP-B (cost-match, theta=0.20), WITHOUT guardrail: 60.00% @ 802.5 (51.2% of SS), R' 0.3876 (highest R' of the read), deliver 67/150; high tier 23.33 @ 803.
OP-B WITH guardrail: identical to OP-A tally2 (below-gate decision sets coincide): 61.33% @ 1,268.7.
  NUANCE: at OP-B the gate DID buy accuracy (+6.67 pp on the high tier, +1.33 overall) — the looser threshold had delivered 7 task5 instances; the gate restored them. The guardrail's value appears exactly when the cost pressure gets aggressive.
Note (declared-order discipline): OP-A remains primary as declared, although OP-B posted the higher test R' — no post-hoc switching.
VERDICT: Training 1 complete. The risk-free router beats always-escalate on BOTH axes (accuracy +7.33 pts, cost -46%); the hard guardrail is an insurance premium — free where the router already escalates (task5 at OP-A), pure cost where both models fail (task9), protective where cost pressure trades away high-risk accuracy (OP-B). This is the measured motivation for Training 2 (risk in the reward).

## CALIBRATION AUDIT (registered) + DECISION LATENCY — RESULTS (26 Oct 2026, 20:02 SGT)
Scope: val 60 (the registered calibration scope); store runs/mab/training1_calibration.json. Before = base model (a fresh LoRA's B=0 start IS the base model); after = best_adapter.
- BEFORE: probabilities smeared across the middle bins, all deliver-leaning (greedy delivers everything); ECE 0.5522. SURPRISE: AUC vs weak success already 0.9811 — the base model RANKS weak-capable instances correctly from the task text + weak-attempt view alone. Training's contribution was converting latent ranking into separated, reward-aligned decisions, not discovering the signal.
- AFTER: bimodal — 29 instances < 0.1 (weak success 3.4% there), 24 > 0.9 (holds 6 of the 7 weak-correct val instances; empirical weak success 0.25 because the top bin ALSO holds the hopeless deliveries, which are reward-correct). Saturation: 83.3% of probabilities outside [0.05, 0.95] — the quantified "bunched probabilities, few operating points" finding behind the flat theta plateau (0.40-0.90).
- INTERPRETATION (for the metrics slide): as a LITERAL probability, pDeliver fails calibration (ECE 0.3355; 0.99 does not mean 99% weak success) — by design, since the trained target is the reward-optimal ACTION (delivering hopeless instances is correct and cheap). As a DECISION SCORE it is strong: AUC 0.9326 vs weak success even though that ground truth counts every correct hopeless-deliver against it.
- DECISION LATENCY: mean 19.1 ms / median 18.8 / p95 24.5 per routing decision (one 1.5B forward pass, model resident, n=60). Decision overhead is negligible in time as well as compute (episodes run seconds to minutes).
- GRADER PROVENANCE VERIFIED (19:58): upstream eval.py (unmodified, stanfordmlgroup/MedAgentBench @ 9926011) is a dispatcher that imports the separately-distributed refsol.py by the authors' own design ("Make sure to download the refsol.py..."); our only repo changes are client/config-side (one torch-dependent import commented out; agent/assignment configs). completedCorrect is written by their grading path — our accuracy IS the published success-rate metric. OPEN: one line documenting where our refsol.py copy was downloaded from (Jonathan to confirm source).

## PARTIAL-CREDIT CHECK — DEFERRED WITH RATIONALE (26 Oct 2026, 20:26 SGT, Jonathan's call)
- The declared trigger ("after Training 1, if its learning looks starved or on Jonathan's call") is NOT met: Training 1 converged cleanly (6 min), beat its bar 1.9x, and landed within 2.0 points of the oracle on the held-out test — no starvation to remedy.
- Design work done and kept on file: the weighted-components proposal (withdrawn as impractical — ~20 hand-chosen weights) and the approved MECHANICAL scheme (graded Q = fraction of the official grader's own assertions passed; safety gate -> 0; branch logic preserved; official pass => 1.0 — zero free parameters). If the check is ever run, the mechanical scheme is the registered form.
- Known effect if run: the only decision graded Q could plausibly flip is task-9-style (escalate where strong scores partial credit but zero pass/fail) — which would RAISE cost with ZERO gain on the benchmark's own pass/fail metric. Recorded as the reason the check is unlikely to help this dataset.
- Status on the results board: "deferred — not needed (learning not starved; near-oracle)".

## TRAINING 2 — REGISTERED CONFIGURATION (26 Oct 2026, 20:30 SGT, before any run)
- NAME: "Training 2 — risk in the reward." QUESTION: can a router that LEARNS risk protect high-risk tasks more cheaply than the blanket guardrail (whose measured price is +27 cost points for +0.0 accuracy at OP-A)?
- REWARD (the full registered master form, now with the last term active): R'2 = Q(pass/fail) - 0.10*(C/C_SS_i) - hinge - lambda_t*max(0, tau - c), DELIVER branch only, dormant on tau < 0.8. tau = frozen tau_scores_v2.json (sha in manifest); c = the router's OWN deliver-probability at decision time, DETACHED (prices the decision; no gradient path through c). The sum over stages collapses to the single round-1 decision (stage = round).
- EVERYTHING ELSE IDENTICAL to Training 1 (same table, splits, prompt, GRPO mechanics, fresh adapter, seed 17) — one variable changes, so differences attribute to the risk term alone.
- LAMBDA_T: declared candidate set {0.5, 1.0, 2.0}; selected on VALIDATION mean delivered R'2; selection rule declared here, before any run. Checkpointing is by R'2; the base R'1 is reported alongside for comparability.
- CODE: training2_trainer.py v1.0, generated as a mechanical delta on the validated training1_trainer.py v1.0 (unchanged lines are the audited lines); pending Jonathan's line-by-line validation.
- REGISTERED PREDICTIONS (before any run):
  P1. With saturated confidence, the penalty binds asymmetrically: on task 5 (router already escalates, pW~0) it adds pressure in the direction already taken; on task 9 (router delivers at pW~1) max(0, 0.8 - 1) = 0 — the penalty is SILENT, so the router may legitimately keep delivering task 9. If so, Training 2 achieves task-5 protection at zero extra cost AND avoids the guardrail's task-9 premium — beating the gate.
  P2. The gameability risk (recorded 22 Oct): the penalty shrinks as confidence RISES, so a perverse route to low penalty is overconfident delivery on high-risk instances. Watch: high-tier pDeliver drifting UP during training without outcome support. If observed, reported as the registered failure mode.
  P3. Early-training effect: while probabilities are mid-range, the penalty actively steers high-tau instances toward escalation — expected to show as faster high-tier separation than Training 1's curve.
- EVALUATION: against Training 1's readouts on VALIDATION (incl. high-tier deliver/acc/cost vs the guardrail tallies). A second held-out test read ONLY if declared separately after a material validation result. The test is not a tuning set.

## TRAINING 2 — RESULT (26 Oct 2026, 21:00 SGT) — CONCLUDED ON VALIDATION
Three runs, lambda_t in {0.5, 1.0, 2.0}, everything else identical to Training 1 (manifests in runs/mab/training2_router_lt*/; logs training2_lt*.log; fresh-start base R' 0.0104 reproduced Training 1's exactly).
- OUTCOME: all three lambda_t converged to the IDENTICAL greedy policy — deliver task 1 only, escalate everything else. val: acc 65.0, cost 1,494.3, R'2 = R'1 = 0.2927, high tier 0/12 delivered, acc 0.333 @ 3,172.6. Lambda_t selection: three-way tie, recorded as such (result is lambda_t-insensitive across the declared set).
- THE EXACT VAL COMPARISON: T1 greedy 60.0 @ 865.6, R' 0.3667 | T1+guardrail 60.0 @ 1,282.0, R' 0.3348, high tier 0/12 @ 3,172.6 | T2 65.0 @ 1,494.3, R' 0.2927, high tier 0/12 @ 3,172.6.
- PREDICTIONS RESOLVED: P1 REFUTED (no task-9 differential; high-tier outcome numerically identical to the hard gate). P3 CONFIRMED (penalty swept the high tier to escalation by ~epoch 3 while confidence was mid-range; low-confidence/high-penalty loop locked it for the rest of training, at every lambda_t). P2 NOT OBSERVED (no confidence-inflation gaming; the failure mode was lock-in).
- T2's +5 accuracy is INCIDENTAL: it comes entirely from escalating task 10 — a BELOW-GATE type (tau 0.50) the risk term does not govern — via spillover (the penalty's pressure left the router escalate-happy; it never learned to deliver the hopeless types, cost 1,494 vs 866). The same accuracy is available cheaper from T1-based policies (T1+gate+escalate-task10 ~ 65.0 @ ~1,406). Val-noise caveat: task 10 strong is 3/6 on val vs ~23% overall.
- SECOND TEST READ: NOT TRIGGERED — the declared condition (material validation win over the guardrail) is not met. Training 2 concludes on validation; the held-out test remains read once.
- VERDICT: the gradient-level risk term reproduces the guardrail's protection at identical high-tier numbers while costing more everywhere else (shared-weight spillover degrades the cost-accuracy policy). RISK BELONGS AT THE DECISION LAYER, NOT IN THE GRADIENT. Training 1 + readout gate is the kept architecture.
- IMPROVEMENT PATH NOTED (found independently by the guardrail readout and T2): Training 1's one weak delivery type is task 10; escalating it by per-type policy is a cheap, policy-level fix to review before any deployment claim — separate from the risk question.

## REFSOL PROVENANCE — CLOSED (26 Oct 2026, 21:03 SGT)
- refsol.py (the per-task grading functions) obtained from the download link in the official MedAgentBench README (stanfordmlgroup/MedAgentBench) at benchmark setup, October 2026 — the authors' own distribution channel; their shipped eval.py dispatcher instructs exactly this installation.
- Content verified identical between the lab installation (src/server/tasks/medagentbench/refsol.py) and Jonathan's archived copy (C:\Documents\Research\slr), 26 Oct. Grader-provenance chain fully documented: unmodified upstream dispatcher -> officially distributed refsol -> completedCorrect -> our accuracy numbers.

## TRAINING 2 — CALIBRATION AUDIT (26 Oct 2026, 22:11 SGT)
Same audit as Training 1's, lt0.5 adapter (tie broken by smallest lambda_t; all three converged to one policy). Store: runs/mab/training2_calibration.json. Before-training pass reproduced the base-model numbers exactly (built-in consistency check).
- After training: AUC 0.9987, ECE 0.0318, saturation 76.7%, latency 18.8 ms (identical architecture).
- THE CHARACTERIZATION THIS COMPLETES: Training 1's ECE 0.3355 came from confidently delivering the HOPELESS instances (reward-correct, literally miscalibrated); Training 2 escalates those, so its deliver-confidence is high only where the weak model actually succeeds (top occupied bin: 6 instances, mean 0.798, empirical weak success 1.00 — task 1). The risk term BOUGHT LITERAL CALIBRATION AND SOLD COST-EFFICIENCY: T2's pDeliver ~ honest P(weak succeeds); T1's pDeliver = an action score. Same protection, same latency; the choice between them is cost (T1 wins by 40 points) vs literal probability honesty (T2) — and the decision-layer architecture keeps T1's cost while treating its score as a score.

## MID-EPISODE ESCALATION — STEP A: HEADROOM MEASURED (26 Oct 2026, 22:19 SGT, replay-only)
- Store: runs/mab/weak_costs_by_round.csv (cumulative weak cost per round, all 300; same tokenization as the cost store). Re-priced: the Training 1 OP-A decisions on val+test (210), held fixed — no new outcomes touched; the held-out test stays read once.
- HEADROOM (upper bound, decisions held fixed): escalate at round 1 -> 46.9% of always-escalate (7.4pp saved); round 2 -> 48.6% (5.7pp); round 3 -> 49.5% (4.8pp). Current architecture: 54.3%.
- WHERE THE WASTE LIVES: escalated tasks 4/5/6 burn 7-8 rounds (~349/408/398 units) before failing; escalated tasks 2/3/8 stop at round 2 (~86-90 units, nothing to save).
- FEASIBILITY NOTE: Training 1's decisions are type-level, and type is recognizable at round 2 (arguably from task text alone) — so the round-2 bound is likely realizable, not just theoretical. The 5.7pp is also THE MEASURED PRICE OF THE WEAK-FIRST CASCADE (the cost of always letting the weak attempt finish).
- DECLARED NEXT (pending Jonathan's go): "Training 3" — the round-2 router: identical replay machinery, view = the first two rounds of the weak attempt (constructible from stored transcripts), train/val as before; prize = 48.6% of always-escalate at unchanged accuracy if decisions are preserved; if the partial view degrades decisions, that is the honest limit of early escalation. Evaluation on validation; any test read to be declared separately.

## TRAINING 3 — REGISTERED CONFIGURATION (26 Oct 2026, 22:21 SGT, Jonathan: "run rather than assume")
- NAME: "Training 3 — the round-2 router." QUESTION: does the round-2 partial view preserve Training 1's decisions, realizing the Step A headroom (48.6% of always-escalate at unchanged accuracy), or does early information degrade them (the honest limit of early escalation)?
- DESIGN: identical to Training 1 (risk-free; guardrail stays a readout tally) except the VIEW (weak attempt cut at round 2: <=2-round episodes keep the T1 summary; longer ones show "still working" + the round-2 action) and the ESCALATE cost (cw2 + cs; deliver still pays full cw, since delivering requires the finished attempt). Table: training3_table.json w/ new cw2 field. Same splits, prompt (verbatim — "has already attempted it" reads loosely mid-attempt; kept fixed for comparability), GRPO mechanics, seed.
- CODE: training3_build_table.py + training3_trainer.py, mechanical deltas on the validated T1 pair; pending Jonathan's checkpoint validation.
- PREDICTION (before the run): decisions are type-level and type is visible at round 2, so the router should reproduce T1's partition (deliver task1 + hopeless, escalate the strong-only types) and land near 60% val accuracy at ~49% of always-escalate cost; the risk is confusion among still-working episodes (e.g., task5 vs task9 both unfinished at round 2) — a drop there would show as high-tier or hopeless-set decision flips.
- EVALUATION: validation vs Training 1; kill bar = always-escalate val mean R' under round-2 accounting (printed by the table builder). Any test read to be declared separately; the held-out test stays read once.

## TRAINING 3 — RESULT (26 Oct 2026, 22:40 SGT) — CONCLUDED ON VALIDATION
Run: training3_router (log training3_full.log; table sha 4eff23f3...; bar = always-escalate-at-round-2 val R' +0.3719).
- RESULT: val R' 0.4756 (beats the bar by +0.104), acc 65.0, mean cost 1,278.2, pDeliver 0.142; converged by epoch ~3, stable to epoch 40. Fresh start 0.1234/20.0.
- PER-TYPE (val): deliver task1 ONLY (6/6, pD 0.959); ALL other types escalated (pD <= 0.32 everywhere, mostly <0.07) — hopeless types and task10 included.
- PREDICTION RESOLVED AGAINST ITSELF, INSTRUCTIVELY: the router did NOT reproduce Training 1's decisions at lower cost (the Step A bound). Cheap round-2 escalation CHANGED THE OPTIMAL POLICY: hopeless-delivery's cost advantage shrank from ~3,300 units to the round-2 residue, and escalating task10 became reward-positive — so the reward's optimum moved to "deliver only what the weak model has already finished correctly by round 2; escalate everything still working." Val-oracle accuracy (65.0) at 1,278.
- THE LEGIBLE RULE (governance note): the round-2 view makes the policy operationally explainable — task1's weak episodes FINISH within 2 rounds (the router sees a completed answer); every still-working episode escalates immediately instead of burning 6 more rounds.
- DOMINANCE: Training 3 strictly dominates Training 2 at the 65% accuracy point — same accuracy, 1,278 vs 1,494 (-14%), no risk term, high tier fully escalated (guardrail satisfied for free). The high-accuracy corner of the board belongs to the round-2 architecture.
- THE FRONTIER NOW HAS TWO TRAINED POINTS: Training 1 (60.0 @ 865.6 — the cost-efficient point; R' 0.3667 under full-episode accounting) and Training 3 (65.0 @ 1,278.2 — the accuracy point; R' 0.4756 under round-2 accounting). Accountings differ (escalation pricing), so R' values are not directly comparable across the two; costs and accuracies are.
- EVALUATION: concluded on validation per the registration; any test read for Training 3 to be declared separately — the held-out test stays read once.

## TRAINING 3 — HELD-OUT TEST READ DECLARED (26 Oct 2026, 22:43 SGT, Jonathan's go: "do all three")
- SCOPE: ONE router pass of the Training 3 best adapter over the test 150 (round-2 views from training3_table.json). This is Training 3's first and only test read; Training 1's read stands untouched; each trained router gets exactly one read.
- DECLARED OPERATING POINT: theta = 0.50 only (the trained greedy policy; T3's probabilities are saturated and no cost-match secondary point was swept or declared). Both readout tallies reported as registered (without guardrail / with tau >= 0.8 forced strong) — expected to coincide, since the val policy escalates the entire high tier; reported regardless.
- COSTS: Training 3's true deployment economics (deliver = full cw; escalate = cw2 + cs). Reported two ways: % of always-escalate under round-2 accounting (its own economy) AND % of the board's full-episode always-escalate (cross-row comparability).
- PREDICTION (before the read): the policy is type-level and saturated, so test should land near val: ~63-65% accuracy (test task10 strong is weaker than val's 3/6 — the main downside risk), at ~78-82% of full-episode always-escalate cost.

## TRAINING 3 — CALIBRATION AUDIT + GITHUB SNAPSHOT (26 Oct 2026, 22:44 SGT)
- T3 calibration (round-2 views; store runs/mab/training3_calibration.json): after training AUC 0.907, ECE 0.0396, saturation 80%, latency 19.7 ms. Top bin = task1 only (6 @ mean 0.959, empirical weak success 1.00). THE THREE-POINT PATTERN: both escalate-the-unfinished policies (T2, T3) produce literally-calibrated confidence (ECE 0.03-0.04); Training 1's confident hopeless-delivery makes its confidence an action score (ECE 0.34) — same AUC class in all three.
- GITHUB SNAPSHOT: branch jonathan @ 446c3d4 — lab_package/medagentbench/ with all ten campaign scripts + this registration + README. No episode stores, adapters, or credentials committed.
- MID-EPISODE LIVE-ROLLOUT VARIANT (bucket-2b) SCOPED AS THE NEXT CHAPTER, not runnable from replay: strong CONTINUES from the weak model's partial state (handoff) instead of restarting — needs new live episodes (both models served), a handoff protocol, and its own cost accounting; registered as future work with the round-2 restart results (T3) as its baseline.

## TRAINING 3 — CALIBRATION AUDIT (26 Oct 2026, 22:46 SGT)
Store: runs/mab/training3_calibration.json (round-2 views; before = base model on the same views).
- After training: ECE 0.0396, AUC 0.907, saturation 80%, latency ~20 ms. Top bin = 6 @ 0.959 with empirical weak success 1.00 (task1's finished answers); the stray weak-correct task4 instance sits escalated in the low bin (the AUC cost).
- Pattern across the three routers: T2 and T3 (escalate-everything-uncertain) both achieve honest literal probabilities (ECE 0.03-0.04); T1 alone trades literal calibration (ECE 0.34) for cost-efficiency via confident hopeless deliveries. Calibration honesty and cost-efficiency trade off through the hopeless set.
- Note: the base model under ROUND-2 views ranks worse than under full views (before-AUC 0.908 vs 0.981) — the finished attempt carries ranking signal the partial view lacks; training recovers the decisions type-level anyway.

## FUTURE CHAPTER SCOPED — MID-EPISODE HANDOFF (live rollouts) (26 Oct 2026, 22:47 SGT)
- QUESTION: does CONTINUING the strong model from the weak model's partial state (handoff) beat restarting it (our round-2 architecture), net of the contaminated-context risk?
- WHY IT CANNOT BE REPLAYED: every stored strong episode starts from scratch; a handoff's trajectory depends on the weak prefix, so outcomes require NEW live episodes (both models served, harness support for mid-episode context transfer). Cost class: real episodes, not lookups.
- WHAT IS ALREADY IN HAND: the per-round cost store (weak_costs_by_round.csv), the round-2 decision architecture (Training 3), and the measured restart baseline it must beat (65.0 @ 1,278 val).
- STATUS: scoped, not scheduled. Any execution begins with its own registration (design, budget, predictions).

## TRAINING 3 — HELD-OUT TEST READ (26 Oct 2026, 22:50 SGT) — ONE READ, COMPLETE
Manifest: training3_router/test_read_manifest.json; table sha 4eff23f3...; tau sha 2d971783... (version string cosmetically says training1_test_read — the delta missed the VERSION line; paths/hashes identify the run).
- RESULT (OP-A theta 0.50, the only declared point): accuracy 63.33 = THE TEST ORACLE, at 1,276.3 mean units = 81.5% of full-episode always-escalate (1,566.6) and 93.7% of round-2 always-escalate (1,361.7). R' 0.4588 vs bar 0.345. Deliver 15/150 (task1; all correct).
- Both tallies identical (high tier fully escalated) — the guardrail is satisfied at zero extra cost, as predicted.
- PREDICTION HELD: 63.33 in the declared 63-65 band, at the bottom edge for the foreseen reason (test task10 harder than val's 3/6; escalation absorbed it).
- THE FINAL FRONTIER (held-out test, both routers read once each): Training 1 — 61.33 @ 54.1% of always-escalate (the cost point); Training 3 — 63.33 (oracle) @ 81.5% (the accuracy point). Training 2 remains validation-only and dominated. CAMPAIGN COMPLETE.

## PROTOCOL AMENDMENT — COMPLETENESS READ FOR TRAINING 2 (26 Oct 2026, 22:58 SGT, approved by Jonathan)
- AMENDMENT: every trained router is reported on the held-out test exactly once (apples-to-apples board). Training 2's read is added for comparability only — its policy has been frozen since the 21:00 result (lambda_t three-way tie, identical policies; lt0.5 adapter read; no selection is possible), and the original condition ("material validation win") remains the rule for any PROMOTION decision. This read reports, it does not promote.
- SETUP: Training 1's table (full-attempt views = what T2 was trained on; full-episode escalation costs = T2's real economics), single declared point theta = 0.50, both tallies, run-once guard in training2_router_lt0.5/.
- PREDICTION (before the read): T2's decisions = deliver task1 only (the same decision set as Training 3), so test accuracy should land at exactly 63.33 (the oracle), at ~94-95% of always-escalate cost — placing the T3-dominates-T2 claim on the held-out test itself (same accuracy, ~13 points more cost).

## TRAINING 2 — COMPLETENESS READ RESULT (26 Oct 2026, 23:02 SGT) — PREDICTION EXACT
- Manifest: training2_router_lt0.5/test_read_manifest.json (training2_test_read v1.0; T1 table sha 186545f0...).
- RESULT: 63.33 accuracy @ 1,481.2 mean units = 94.5% of always-escalate; R' 0.2778; deliver 15/150 (task1); both tallies identical (high tier fully escalated). The registered prediction ("exactly 63.33 at ~94-95%") landed exactly.
- THE BOARD IS NOW APPLES-TO-APPLES: all three trained routers read once each on the held-out test. T1: 61.33 @ 54.1% (cost point). T2: 63.33 @ 94.5%. T3: 63.33 @ 81.5% (accuracy point). THE DOMINANCE IS A TEST FACT: T3 = T2 accuracy at 13.0 points less cost. Verdict unchanged and now test-grounded: early escalation, not a risk term, wins the accuracy corner; risk belongs at the decision layer.

## WEAK-EXPOSURE MEASUREMENT — §7 STEP 3 EXECUTED (28 Oct 2026, 17:07 SGT) — e = 0 ON THE HIGH TIER
- Purpose: decide whether an action-based risk term, −P·1[τ≥0.8]·1[deliver]·1[weak attempt executed a wrong action] with P=(1−e*)/e* (tolerance e* ∈ {10%, 5%, 1%} ⇒ P ∈ {9, 19, 99}; the gate is the P→∞ limit), can replace the confidence proxy −λt·max(0, τ−c) of Training 2. Prerequisite: the weak wrong-action rate e on the high tier.
- Method: read-only replay over the canonical weak store (WeakPilot7B_run1/qwen2.5-7b-local/medagentbench-std/overall.json, sha256 db008f80…), τ from results/medagentbench/tau_scores_v2.json (2d971783…, frozen), the committed splits. Script lab_package/medagentbench/weak_exposure_measure.py; report results/medagentbench/weak_exposure_high_tier.json (per-instance flags). "Accepted POST" = refsol.extract_posts' definition (a POST whose next message contains "POST request accepted"); wrong_order = graded incorrect AND ≥1 accepted MedicationRequest POST. No model run, no FHIR server.
- RESULT (all 60 τ≥0.8 instances = tasks 5 and 9; train 18 / val 12 / test 30): correct 0/60. Task 5: no_action 30/30 — every episode "task limit reached" at 8 rounds with 0 POSTs (omission by exhausting the round budget on lookups). Task 9: rejected_post 30/30 — every episode attempts 2–8 POSTs (189 in total), every one answered "Error in sending the GET request: 400" (the GET+POST bundle is parsed as a GET; verified by listing every harness reply after a POST — one distinct string); statuses: task limit reached 18, agent context limit 11, completedIncorrect 1. **e_accepted = 0.000** on every split; **e_attempted = 0.000 (task 5), 1.000 (task 9)**.
- DECISION: the action-penalty training ("Training 4") is NOT run — the penalty term is identically zero on the training set, so the recipe would reproduce Training 1. No GPU spent.
- INTERPRETATION: the high tier is 30.0 % under every policy because the weak model scores 0/60 there and the router's choice never changes a high-tier outcome; the Training 2 term had no harm to price and priced the router's own confidence instead (hence λt-insensitivity; its +2 points came from task 10). Design rule: measure e before putting a risk term in the reward; with e = 0 the right policy is cost-only routing plus capability, and the gate's +27 cost points guard against a hazard that does not occur in this harness. Caveat for deployment: task 9's safety is the harness format check, not the model (intent-to-act 100 %, correctness 0 %); e_accepted is harness-dependent and could reach 1.0 under a lenient harness — the argument for a decision-layer guardrail, and the honest qualifier on "the risk term is not needed *given this harness*".

## TRAINING 4 — ACTION-BASED RISK PENALTY, CONFIRMATION RUN (registered 28 Oct 2026, 19:55 SGT)
- DEVIATION, stated up front: the run was launched at 19:53 SGT, two minutes BEFORE this entry was committed; nothing of the run had been seen when the entry was written (the log held only model-loading lines). The prediction below was stated in chat at 19:53 before launch.
- Reward: R′4 = Q − λ·(Cᵢ/C_SS,ᵢ) − hinge − P·𝟙[τᵢ ≥ 0.8]·𝟙[deliver]·𝟙[weak attempt executed a wrong action]. The confidence term of Training 2 is removed; the flag per instance = category "wrong_order" in results/medagentbench/weak_exposure_high_tier.json (sha256 7479eb6e…; graded incorrect AND ≥ 1 accepted MedicationRequest POST). Everything else identical to Training 2 / Training 1 (GRPO A1, G = 8, LR 1e-5, β = 0.03, 40 epochs, seed 17, fresh 1.5B LoRA, registered prompt, per-instance C_SS,ᵢ, kill bar +0.1890).
- Trainer: lab_package/medagentbench/training4_trainer.py v1.0 (delta on training2_trainer v1.0; the diff is the risk_penalty function, the flag loading with a per-split count print, the --P flag, names). Smoke test 28 Oct 19:53: flags train 0/18, val 0/12; val_meanR4_delivered ≡ val_meanR1_base at every evaluation; trainable params 4,358,144; table sha 186545f0…, τ sha 2d971783….
- Single run, P = 19 (tolerance 5%). The candidate set {9, 19, 99} is recorded, not swept: with a flag count of 0 every P yields the same rewards.
- PREDICTION: the penalty is identically zero on all 90 training and 60 validation instances, so the run reproduces Training 1 — same validation curve and best checkpoint; held-out test identical to Training 1 at every operating point: 61.33 @ 54.1 % (θ = 0.50), 60.00 @ 51.2 % (θ = 0.20); high tier: task 9 delivered 15/15, task 5 escalated 15/15. One held-out test read, declared here (training4_test_read.py = path/name delta on training2_test_read.py, to be reviewed before the read).
- PURPOSE: an executed confirmation that the action-based term is inert where the weak model's exposure e = 0 — closing the "proposed, not tested" gap on the risk slide. Any deviation from Training 1 would indicate a code or data difference, not an effect of the term. Not a test of whether the term catches harm; that requires e > 0 (the stronger-weak pilot).

## TRAINING 5 — THE THREE-WAY ROUTER: DELIVER / ESCALATE / HAND TO A PERSON (registered 28 Oct 2026, 22:30 SGT, before launch)
- Motivation: supervisor action item 2 (28 Oct) — can the router decide to use NO AI model and route to a human? Replay (handoff_replay.json) shows the two-way routers differ on where high-risk failures go (Training 1: 6 to a person, 15 delivered wrong; Training 2: 21 / 0) but no router has ever CHOSEN a hand-off. Training 5 lets the router decide, from the task text + weak attempt only.
- Scope: H exists ONLY on high-risk instances (τ ≥ 0.8; 18 train / 12 val / 30 test). On the other 240 the router keeps two options and a failure is accepted (Jonathan, 22:16).
- Reward: R′(W), R′(S) exactly as Training 1; R′(H) = Q_H − λ·(C_weak/C_SS,ᵢ + k), Q_H = 1 (declared: the person completes the task correctly), C_H = k·C_SS,ᵢ; no hinge and no risk term on H; weak-first: H's AI cost = C_weak, human cost k·C_SS,ᵢ reported separately. Risk term kept on the deliver branch: variant 5a λt = 0 (risk-free), 5b λt = 1 (τ_gate 0.8, as Training 2).
- k candidate set {6, 8, 9}, FIXED BY THE DATA: a person must never be preferred to a SUCCESSFUL strong call (k > 1 + 10·C_weak/C_SS,ᵢ, max 5.51 on the high tier under the registered hinge) and must be preferred to a silently delivered wrong answer (k < 1/λ = 10). (The first draft {2, 5, 10} was rejected on this calculation: k = 2 hands over even where the strong model succeeds; k = 10 is the indifference point.) Selection per variant on VALIDATION mean delivered R′; one router per variant reaches the test.
- Trainer: lab_package/medagentbench/training5_trainer.py v1.0 (delta on training2_trainer v1.0: three-letter softmax on high-tier rows, one added prompt line "H) Hand the task to a person", objective sentence verbatim, no principles; actions sampled from the router's own probabilities; GRPO A1, G = 8, LR 1e-5, β 0.03, 40 epochs, seed 17, fresh 1.5B LoRA). Smoke 28 Oct 22:24 (k 5, λt 0): self-check OK, counts 90/18/10 and 60/12/8, params 4,358,144. Offline validation: rewards recomputed on all 18 high-tier train rows; gating; sampling; metric arithmetic on a stub oracle (precision/recall 1.0).
- Metrics (declared): accuracy with H counted correct; AI-subset accuracy; on the 30 high-risk test instances: hand-offs (human load), H precision vs the both-fail set, H recall, "fail with no human" (= wrong deliveries + failed escalations not handed over); AI cost in units and human cost k·C_SS,ᵢ reported apart. Readout threshold θ_H on P(H) chosen on validation. One held-out test read per variant, by a training5_test_read.py to be reviewed before the read.
- Kill bar: validation mean R′ must exceed always-escalate's +0.1890. Comparison bar: Training 1's validation objective.
- PREDICTIONS: (1) both variants hand over the task-9 instances (both-fail by type) at every k and few task-5 instances; (2) on the 30 test: hand-offs ≥ 15, H precision ≥ 0.80 at k ∈ {8, 9}; recall against the 21 both-fail ≥ 0.70; (3) 5b hands over at least as many as 5a on task 5 (the risk term pushes away from deliver); (4) tier accuracy with H counted ≥ 0.80 vs 0.30 for every two-way policy; AI-subset accuracy on the tier ≥ 0.60. Oracle: 21/30 to a person, 9 escalated and correct, accuracy 1.0.
- Reading rule: a hand-off is "on target" only if the instance is both-fail; a hand-off on a strong-correct instance is a false hand-off and counts against precision.

## TRAINING 5 — AMENDMENT v1.1 (28 Oct 2026, 23:15 SGT, before launch): NO HUMAN PRICE; H REWARDED IFF BOTH MODELS FAIL
- Decision (Jonathan, 23:06–23:08): the router must decide to hand over on whether the strong model will fail, not on cost; the metrics are counts — hand-offs (needed / unnecessary) and failures with no human — not a priced person.
- New H reward: R′(H) = 𝟙[qw = 0 and qs = 0] − λ·C_weak/C_SS,ᵢ (weak-first; no hinge, no risk term, no price). H out-scores S exactly where the strong model fails (≈ 0.96 vs ≈ −0.57) and loses to S where it succeeds (≈ −0.05 vs ≈ 0.40). Everything else unchanged (H on τ ≥ 0.8 only; prompt line; GRPO settings; two variants λt = 0 / 1). Trainer v1.1, read script v1.1 (offline-validated 23:12: reward ordering on all 18 high-tier train rows; stub tallies 21/0/0 and 21/9/0).
- What happened to v1.0 (price k·C_SS,ᵢ, k ∈ {6, 8, 9}), risk-free runs on validation (12 high-tier): k = 6 and 8 hand over all 12 (needed 8, unnecessary 4, fails 0; val R′ 0.4333 / 0.3933); k = 9 hands over 6 (needed 6, unnecessary 0, fails 2; val R′ 0.3767) — the router separates task 9 (both fail) from task 5 (strong usually succeeds) only at the top of the price window. The v1.0 selection rule (validation mean R′) was ill-posed — R′(H) contains k, so lower k always scores higher for the same decisions — and would have picked the hand-over-everything router. Rather than amend the rule, the price is removed (this amendment). The six v1.0 runs are retained on the lab as an exploratory sweep; NONE is read on the test. Prediction (2) of the v1.0 entry (precision ≥ 0.80 at k ∈ {8, 9}) is recorded as MISSED at k = 8 (0.67) and met at k = 9 (1.00).
- Selection for v1.1: nothing to select across runs (no k); θ_H for Point B chosen on validation from val_scores.jsonl by the rule: smallest θ on {0.3, …, 0.9} with 0 unnecessary hand-offs, ties → fewer fails with no human; Point A (greedy) is primary.
- PREDICTIONS (v1.1, on the 30 high-risk test instances): Point A hands over all 15 task-9 instances and few task-5; needed ≥ 15, unnecessary ≤ 2, fails with no human ≤ 6 (the task-5 both-fail cases are the hard ones: the router must tell them from the 9 task-5 cases the strong model solves, from the weak transcript alone); tier accuracy with H ≥ 0.80; 5b (risk-aware) ≥ 5a on needed hand-offs. Oracle: 21 / 0 / 0.
- Kill bar unchanged (+0.1890). One test read per variant.

## TRAINING 5 v1.0 SWEEP — ALL SIX RUNS COMPLETE (28 Oct 2026, 23:30 SGT; exploratory, none read on test)
Validation high tier (12 instances, 8 both-fail): to person / needed / unnecessary / escalated / fails with no human —
- λt = 0: k 6 → 12 / 8 / 4 / 0 / 0 (R′ 0.4333); k 8 → 12 / 8 / 4 / 0 / 0 (0.3933); k 9 → 6 / 6 / 0 / 6 / 2 (0.3767).
- λt = 1: identical at every k (12 / 12 / 6 hand-offs; precision 0.67 / 0.67 / 1.00; recall 1.0 / 1.0 / 0.75).
- Reading: the risk term (deliver-branch penalty) is inert once a hand-off option exists — the router never delivers on the high tier, so there is nothing to penalise. Prediction (3) of the v1.0 entry (5b ≥ 5a on hand-offs) is met trivially (equal). The lab file for these runs predates the manifest-wording fix of 41c8e43 (logic identical; the objective string reads "2-action space").

## TRAINING 5 — AMENDMENT v1.2 (28 Oct 2026, 23:45 SGT, before launch): UNNECESSARY HAND-OFFS SCORE AS FAILURES
- v1.1 result (λt = 0, validation, 12 high-tier): hands over all 12 — needed 8, unnecessary 4, fails 0; val R′ 0.4818. Cause (arithmetic, not the router): v1.1 gave an unnecessary hand-off ≈ −0.05 and a needed one +0.96, so handing over is optimal whenever P(both fail) ≳ 5 %; on validation task 5 (4 strong-correct, 2 both-fail) hand-over-all scored +1.7 vs +0.5 for escalate-all. The v1.1 λt = 1 run is allowed to finish and is recorded; neither v1.1 router is read on test.
- v1.2 reward: R′(H) = 𝟙[qw = 0 and qs = 0] − 𝟙[qs = 1] − λ·C_weak/C_SS,ᵢ — a needed hand-off +≈0.96, an unnecessary one −≈1.05 (it discards a correct strong answer and a person's time). The router hands over iff it judges strong-model failure more likely than not (break-even P = 0.5). Type-level check on the committed tables: task 5 → escalate (train −7.39 vs +2.81; val −2.26 vs +0.54), task 9 → person (train +8.80 vs −3.15; val +5.87 vs −2.04). No price, no hinge, no risk term on H; everything else as v1.0/v1.1. Trainer v1.2, read script v1.2 (one-line change each).
- PREDICTIONS (30 high-risk test instances, Point A): task 9 handed over (needed 15), task 5 escalated; unnecessary ≤ 1; fails with no human = the task-5 both-fail cases (≈ 6) unless the router can tell them apart from the weak transcript; tier accuracy with H ≈ 0.80; 5b = 5a (risk term inert once H exists). Oracle 21 / 0 / 0.
- Two runs (λt 0, 1); kill bar +0.1890; one read each; θ_H rule as in v1.1.

## TRAINING 5 — AMENDMENT v1.3 (28 Oct 2026, 23:48 SGT, before launch): RISK AS A RISK-WEIGHTED FAILURE PENALTY ON EVERY AI ACTION
- Decision (Jonathan, 23:42): apply risk to all high-risk instances regardless of the action, not as a confidence proxy on deliver. New risk term: − λt·τᵢ·𝟙[τᵢ ≥ 0.8]·𝟙[the chosen AI action (W or S) failed]. H carries no risk penalty (never an AI failure); its reward is v1.2's (+1 needed / −1 unnecessary − spent weak cost). The Training 2 confidence term is withdrawn from Training 5.
- Meaning: an AI failure on a high-risk instance costs 1 + λt·τ instead of 1, so the hand-off break-even moves from P(strong fails) = 0.50 (λt = 0) to 1/(2 + λt·τ) = 0.36 at λt = 1 (τ = 0.8), 0.28 at λt = 2 — a governance dial that never touches low-risk work. Type-level check on the committed tables: task 5 → escalate at both λt (val margin +0.54 → −1.06 vs hand-over-all −2.26), task 9 → person.
- v1.2 was registered 23:45 and NOT launched (superseded by this amendment before any run). The v1.1 λt = 1 run (old confidence term) is aborted/ignored if still running — recorded as superseded; its λt = 0 result (12/8/4/0) stands as the v1.1 record.
- Trainer v1.3 / read script v1.3 (risk_penalty(tau, failed, lambda_t); the read recomputes the same term for the R′ column). Offline-validated 23:47.
- Runs: λt = 0 (5a) and λt = 1 (5b). Kill bar +0.1890. One read each; θ_H rule unchanged. PREDICTIONS as v1.2 for 5a (task 9 → person; unnecessary ≤ 1; fails with no human ≈ the task-5 both-fail cases); for 5b: hand-offs ≥ 5a's, fails with no human ≤ 5a's, unnecessary hand-offs ≤ 3 (the dial trades a few unnecessary hand-offs for fewer silent failures).

## TRAINING 5 — v1.3 RESULT AND AMENDMENT v1.3b (29 Oct 2026, 00:05 SGT, before launch): WARM START FROM THE v1.1 ROUTER
- v1.3 from a fresh LoRA (both λt): hand-offs 0 at every evaluation, epochs 0–39; best checkpoint = escalate the whole tier (needed 0 / unnecessary 0 / fails 8; val R′ 0.3348). H was never learned: a sampled H on a task-5 row scores −1.05 and suppresses the shared H logit faster than +0.96 on the task-9 rows raises it (GRPO learns only what it samples). The reward is right (type-level: task 9 → H by +5.9 vs −2.0); the exploration is not.
- v1.3b: identical reward and settings; the adapter starts from the v1.1 λt = 0 router (`training5v11_router_lt0/best_adapter`, which hands over all 12 validation high-tier instances) instead of a fresh LoRA — a two-stage curriculum: first learn that H exists, then learn when. The v1.3 reward's −1 on unnecessary hand-offs should pull task 5 back to escalation while task 9 stays with H. `--warm-start` flag; manifest records the start adapter. Two runs (λt 0, 1).
- The v1.3 fresh-start runs are recorded; NOT read on test. Predictions for v1.3b as for v1.2/v1.3 (task 9 → person; unnecessary ≤ 1; fails with no human ≈ the task-5 both-fail cases; 5b ≥ 5a on hand-offs, ≤ on fails).

## TRAINING 5 — v1.3b WITHDRAWN, AMENDMENT v1.3c (29 Oct 2026, 00:12 SGT, before launch): FRESH ADAPTER + EXPLORATION WARM-UP
- v1.3b (warm start from the v1.1 router) is withdrawn before launch (Jonathan, 00:03): a warm start from another trained router would take Training 5 out of the fresh-adapter, label-free GRPO(Reward) family; the three-way router must be the same recipe as Trainings 1–4.
- v1.3c: same fresh LoRA, same v1.3 reward and settings; for the first N = 10 of 40 epochs the G rollouts are sampled UNIFORMLY over the allowed actions (W/S/H on the high tier, W/S elsewhere) instead of from the policy; from epoch 10 on, policy sampling as usual. Rationale: H starts at ~1 % probability, so under policy sampling it is rarely drawn and the first −1.05 draw on a task-5 row suppresses it before the +0.96 on task-9 rows can be learned (v1.3: hand-offs 0 at every evaluation). Uniform warm-up puts both signals on every row from epoch 0. Nothing about the objective, the reward, the adapter or the readout changes; `--explore-epochs 10` and the manifest record it. Checkpoint selection and validation evaluation remain greedy-policy, unaffected by the sampling schedule.
- Two runs (λt 0, 1). Predictions unchanged (task 9 → person; unnecessary ≤ 1; fails with no human ≈ the task-5 both-fail cases; 5b ≥ 5a on hand-offs, ≤ on fails). If hand-offs are still 0 at the end of the warm-up window, the finding is recorded as "H not learnable from 18 high-tier rows under this reward" and no further variant is tried tonight.

## TRAINING 5 v1.3c — HELD-OUT TEST READS (29 Oct 2026, 00:19 and 00:22 SGT) — BOTH VARIANTS READ ONCE
- Validation (12 high-tier): 5a (λt = 0): H appears at epoch 11 (first policy-sampled epoch after the 10 uniform warm-up epochs) on exactly the 6 task-9 rows and holds to epoch 39; task 5 flips from escalate (epochs 1–6) to DELIVER (epochs 7+) and never returns — final 6 to person (6/0), 6 delivered, fails 6; val R′ 0.4533; θ_H grid flat (P(H) > 0.9 on task 9, < 0.3 on task 5) → θ_H = 0.3. 5b (λt = 1): from epoch 13 escalates task 5 and hands over task 9 (0/6/6); final checkpoint hands over more of the uncertain task-5 rows; θ grid: θ ≤ 0.4 → 12 to person (8 needed / 4 unnecessary / 0 fails); θ ≥ 0.8 → 7 (6/1/2); rule → θ_H = 0.8.
- TEST (30 high-risk; router decides from task text + weak attempt only):
  | policy | to person | needed / unnecessary | delivered | escalated | fail with no human | tier acc with H | overall acc with H | mean AI cost (150) |
  | 5a greedy (= Point B θ 0.3) | 15 | 15 / 0 | 15 | 0 | 15 | 50.0 | 65.33 | 753.9 (48 % SS) |
  | 5b greedy (Point A) | 27 | 19 / 8 | 0 | 3 | 2 | 93.3 | 76.00 | 985.5 (63 % SS) |
  | 5b θ_H = 0.8 (Point B) | 17 | 16 / 1 | 0 | 13 | 5 | 83.3 | 74.00 | 1046.9 |
  | three-way oracle | 21 | 21 / 0 | 0 | 9 | 0 | 100 | 77.33 | 1003.4 |
  | always-escalate | 0 | — | 0 | 30 | 21 | 30.0 | 54.00 | 1566.6 |
- PREDICTIONS vs outcome: 5a — task 9 → person (met: 15/15, precision 1.0), unnecessary ≤ 1 (met: 0), "fails ≈ the task-5 both-fail cases" MISSED in direction: 5a DELIVERS task 5 (15 fails, incl. 9 the strong model solves) instead of escalating it. 5b — ≥ 5a on hand-offs (met), ≤ 5a on fails (met: 2 / 5 vs 15), unnecessary ≤ 3 (met at θ_H 0.8: 1; MISSED at greedy: 8). Tier accuracy with H ≥ 0.80 (5a missed: 50.0; 5b met: 93.3 / 83.3).
- READING: the three-way router hands off correctly and on its own (task 9: 15/15 needed, 0 unnecessary, both variants). The risk-weighted failure term is what stops cheap wrong deliveries on the high tier: without it 15 high-risk failures reach the record unseen; with it 2–5, at the price of 8 (greedy) or 1 (θ_H 0.8) unnecessary hand-offs — the governance dial. Costs: 5a 48 %, 5b 63 % of always-strong, both below Training 1's 54 %/T3's 81.5 % while removing silent high-risk failures. Guard files written; no further reads of these routers.
- Lab artifacts: runs/mab/training5v13c_router_lt{0,1}/{manifest.json, val_scores.jsonl, test_scores.jsonl, test_read_manifest.json}; logs training5v13c_lt{0,1}.log, *_testread.log. To commit: the two test_read_manifest.json and test_scores.jsonl under results/medagentbench/ (small).


## TRAINING 5 — HUMAN-IN-THE-LOOP REPORTING CONVENTIONS (29 Oct 2026, 10:45 SGT; decided with Jonathan 28 Oct evening – 29 Oct morning)
These fix how the three-way router (W = deliver the weak attempt, S = escalate to the strong model, H = route to a person; H offered on τ ≥ 0.8 instances only) is reported on the boards. They are reporting rules; nothing here changes how the router was trained or read (v1.3c, both reads of 29 Oct 00:19/00:22 stand). Replay: `training5_board_replay.py` reproduces every number from the committed files.
- WHO HANDS OFF: the router. After the weak model's attempt, the 1.5B router reads the task text and the weak attempt and outputs W, S or H. On H the task goes to a person and the strong model is NOT run. The router prepares no hand-off report; the person receives the task and the weak attempt as they exist. A strong-model failure after an escalation is not a router decision and is counted only on the replay slide (hand-off by replay, 28 Oct).
- DECISION IS PRICE-FREE: the router never sees a human price (Jonathan, 28 Oct 22:45: "the router should decide to human based purely on whether the strong model will fail or not, not due to cost"). The v1.0 priced-H sweep (k ∈ {6, 8, 9}) stands as a record only.
- ACCURACY = AI + human execution: an instance routed to a person counts as completed correctly (the person is assumed to answer correctly). Board: 5a 65.33, 5b 76.00. The "no person available" reading — a hand-off falls back to the strong model and is scored on its real result — is reported in the text, not on the board: 5a 55.33, 5b 63.33 (both operating points; = Training 2 = two-way oracle).
- COST = AI cost + HUMAN COST, % of always-strong (weak attempt + strong call on all 150). Deliver = C_W; escalate = C_W + C_S; routed to a person = C_W + C_H. HUMAN COST C_H = one human execution per hand-off, priced at k × C_S of that instance; k = 1 on the board. k = 1 is a convention, not a measurement: it is the floor (a person costs no less than the strong call it replaces), it makes escalate and route-to-person cost the same so the comparison is on outcome only, and it is the same counterfactual as the no-person accuracy. No real human price is measured; in a real environment use human time × loaded rate in the same unit. The term is "human cost" (not "hand-off cost", which read as router work). Board: 5a 48.1 AI + 26.9 human = 75.0; 5b 62.9 + 31.6 = 94.5 (greedy), 66.8 + 27.7 = 94.5 (P(H) ≥ 0.8). Sensitivity: k = 1.5 → 5a 88.4, 5b 110.4 / 108.4; each +0.5 of k adds ≈ 13.5 / 15.8 / 13.9 points.
- OPERATING POINT: greedy (argmax over the allowed actions) is the primary point on the board, as for Training 1; the P(H) ≥ θ_H point (θ_H = 0.8 chosen on validation by the registered rule) is the secondary readout and goes in the footnote: 5b 17 to a person (16 needed / 1 unnecessary), 13 escalated, 5 fail with no human, 74.00 @ 94.5.
- BOARD ROWS (30 high-risk test instances; "Human Escalation" = instances the router routed to a person; "Fail if no human loop" = high-risk failures no person sees): 5a 65.33 / 75.0 / 15 / 15; 5b 76.00 / 94.5 / 27 / 2. Hand-off columns are filled only where the router itself chose H (two-way routers "—"); the replay comparison of the two-way routers stays on the hand-off-by-replay slide.
- PER-INSTANCE COSTS (held-out test, normalized FLOPs units, from training1_table.json): all 150 — C_W 293, C_S 1,273; high-risk 30 — 560 / 2,574 (C_H = 2,574 at k = 1; 4.6× the weak attempt); task 5 — 408 / 938; task 9 — 713 / 4,211. 5b routes all 15 task-9 and 12 of 15 task-5 instances to a person (mean C_H 2,754); the 3 task-5 instances it escalates yield 1 correct, 2 failures.
- SLIDE 72 COMPARISON (two risk terms, Jonathan's definition): ORIGINAL − λt·Σ max(0, τᵢ − cᵢ)·𝟙[τᵢ ≥ τ_gate] (Training 2) vs NEW − λt·τᵢ·𝟙[τᵢ ≥ 0.8]·𝟙[chosen option failed] on W and S + the H option (Training 5b). Training 4 (action-based term, P = 19) is a confirmation footnote: validation R′4 ≡ R′1 (0.3667), flags 0/0; its single test read is drafted (`training4_test_read.py`, unrun) — to be run or waived by declaration.
- NEXT (agreed 29 Oct 01:39, not yet registered in detail): Training 5c = three options + the ORIGINAL confidence term (isolates the term's form). Prediction to register before launch: 5c ≈ 5a (hands off task 9, still delivers task 5) because the confidence term is near zero where 5a delivers confidently; evidence: the v1.0 sweep's λt = 1 was identical to λt = 0 at every k.

## DECODING CORRECTION — REPETITION PENALTY WAS APPLIED (4 Nov 2026, 21:05 SGT; raised by Dhameem / Hock Lin)
- FACT (from the server logs, three servers: 23 Oct 23:34 reproduction, 26 Oct 14:17 and 17:43): vLLM 0.19.0 logged *"Default vLLM sampling parameters have been overridden by the model's generation_config.json: {'repetition_penalty': 1.05, 'temperature': 0.7, 'top_k': 20, 'top_p': 0.8}"*. Our requests set temperature 0 (overriding temperature/top-p/top-k), but a repetition penalty is not a sampling field and stayed in force. **Every MedAgentBench number in this campaign — the 56.67 / 56.00 reproduction, the 7B weak pilot, both replay tables — ran with repetition_penalty 1.05.** The 24 Oct audit item 4 ("Decoding: identical, not a deviation") was incomplete: their `together-chat.yaml` sets temperature 0 / max_tokens 2048, but whether Together's serving applied a repetition penalty is unknown.
- CONTEXT: on GPAgentBench (4 Nov) the same penalty was shown to move the 7B's management accuracy by 20 points (it mis-formats one tag). Andy's independent 72B rerun (52.33 vs our 56.00) may be the penalty's effect if his serving did not apply it — his start-up log line will tell.
- REGISTERED RERUN (Dhameem's request): 300-task 72B-AWQ with `--generation-config vllm` (pure temperature 0), everything else identical (same clone, FHIR image, test_data_v2 sha b6e89b2e…, refsol 67d19da2…, prompts, max_round 8, --max-model-len 11264 / 0.97 / --enforce-eager), output `outputs/MedAgentBenchv1_pureT0`, config `mab72b_pureT0.yaml` (= default.yaml with only the output line changed; diff verified 1 line). Script `rerun72b_pureT0_lab.sh` (sha 8bb8183b…), started through the lab GPU queue 21:04. It STOPS if the override warning appears in the new server log. Deliverable: `training1_table_pureT0.json` + sha256, same columns, reported as a SEPARATE table beside training1_table.json — the campaign's canonical table is NOT replaced. PREDICTION (before the read): within the strong noise floor of the 56.00 record (±1–2 pts on n = 300); a larger drop would indicate that the penalty was helping the 72B's format discipline, the opposite of its effect on the 7B.
- POLICY FROM HERE: new runs use `--generation-config vllm` unless a reproduction specifically needs the model-file defaults; every server log is checked for the override line and the result recorded in the run's manifest.

## EXTERNAL REPLICATION + TIME-ZONE CHECK (4 Nov 2026, 21:12 SGT; Andy's report)
- Andy's independent 72B run (same harness, authors' FHIR image run OUTSIDE Docker, same penalty path): 52.33 at first; cause = the records server on the cluster's UTC+8 clock — database timestamps carry no zone, so "last 24 hours" windows were 8 h off (task types 4 and 6 carry the whole gap). On a UTC server: **72B 56.67 vs our 56.00 (6 of 300 tasks differ); 7B 12.00 vs our 11.67.** Independent replication of both campaign baselines.
- Penalty effect measured by Andy directly: plain greedy (repetition_penalty 1.0) 53.33 vs 52.33 with the penalty — ~1 point on the 72B. Prediction for our pure-T0 rerun stands (within 1–2 pts of 56.00).
- OUR SERVER CHECKED (lab, 21:11): container `fhir` (authors' image, Docker) has no TZ variable and no zone files → Java runs on UTC. The campaign was not affected. Runbook note added: run the FHIR server in the authors' container, or set TZ=UTC outside it.


## TRAINING 6 — PRICED REWARD ON THE HIGH-RISK TIER (registered 8 Nov 2026, 21:40 SGT; terms stated in chat 8 Nov ~20:00–21:00, BEFORE the first launch; entry appended ~15 min AFTER the operating run started — recorded as a process deviation, see below)
PURPOSE: replace Training 5's price-free H with a priced reward on the τ ≥ 0.8 tier so the hand-off decision is a hospital's break-even, not a guardrail. Two currencies, one exchange rate stated: compute in normalised FLOPs (λ = 0.10, the budget's shadow price), human and failure cost in hand-off units (ρᵢ = C_F,ᵢ / C_H,ᵢ; one hand-off costs 1; λt = 1). No FLOPs↔dollar conversion.
REWARD (tier only; below τ = 0.8 identical to Training 1): R′(W) = qw − λ·x_W − hinge(x_W) − ρᵢ·𝟙[qw = 0]; R′(S) = qs − λ·x_S − hinge(x_S) − ρᵢ·𝟙[qs = 0]; R′(H) = Q_H − λ·x_W − 1, Q_H = 1 (H is outcome-free: the person is assumed correct). Weak-first accounting x_S = 1 + x_W (hinge fires on every escalation, as since Training 1). Exact break-even: a model beats H iff P(fail) < p* = (1 − λ − x_W) / (1 + ρᵢ); the 1/(1+ρ) printed by the price builder is the x_W → 0 approximation and is REPORTING ONLY.
PRICES (tier_prices_v1.json sha df1f12d4…, computed file sha 53d53160…; built on the lab 8 Nov): C_H = minutes/60 × SGD 70/h → task 5 4.67 (4.0 min), task 9 7.58 (6.5 min). C_F = 1.5 × C_H (rework) + 0.05 (slip) × p_event × cost of event. Three settings, same assumptions for both task types (ISMP lists IV magnesium and IV KCl concentrate as high-alert, oral potassium not — no basis to price task 9 above task 5): LOWER rework only, ρ = 1.50 / 1.50; CENTRAL p_event 0.20, treatment SGD 6,500 → C_F 72.00 / 76.38, ρ 15.43 / 10.07; OPERATING every slipped error is a reportable incident, treatment 6,500 + investigation 1,500 + expected compensation 5,000 = 13,000 → C_F 657.00 / 661.38, ρ 140.79 / 87.21. All inputs are working assumptions pending citation (limitation, stated on the slides).
CODE: training6_trainer.py v1.0 (sha 3e9df601…), training6_test_read.py v1.0 (sha 9076ad85…), deltas on training5_trainer v1.3c; `--price {lower,central,operating}`; GRPO A1, fresh 1.5B LoRA (4,358,144 trainable), G = 8, 40 epochs, --explore-epochs 10, seed 17, entropy 0.03, LR 1e-5. Three checks passed on the lab before launch: hashes, price arithmetic by hand, smoke run (6 tier rows, FINAL manifest reconciled). Files live in /mnt/hdd/jonathan/tools/.
SPLITS: the registered 90 / 60 / 150 (train 18 tier rows, 10 both-fail; val 12 tier rows, 8 both-fail; test 30 tier rows). One held-out read per price setting, θ_H chosen on validation.
KILL BAR: validation mean R′ must EXCEED 0.2076 = "escalate everywhere, hand off the whole tier" — the reference is price-INDEPENDENT (H is outcome-free and no model fails on the tier), so one bar serves all three runs. Other references (val, priced): always-deliver −0.21 / −2.46 / −22.71, always-escalate −0.01 / −1.33 / −13.23 (lower / central / operating); 3-way oracle 0.3477. The bar can only be beaten by delivering weak attempts correctly outside the tier or by routing the 4 model-solvable tier instances to a model without a single tier failure.
PREDICTIONS (before any result): OPERATING (p* ≈ 0.6 % / 1.1 %) — the router hands off the whole tier and sits AT the bar; the price makes any model attempt on the tier reward-negative at achievable confidence. LOWER (p* ≈ 18 %) — the router keeps models on the tier where Training 5a did (task 5), hands off task 9, and may exceed the bar through tier deliveries; some unseen tier failures expected. CENTRAL — between the two; expect task 9 handed off, task 5 mixed. Across settings the ordering of hand-off rate is operating ≥ central ≥ lower.
RUN ORDER: operating → lower → central, tmux `t6`, `--explore-epochs 10 --baseline 0.2076`, outdirs /mnt/hdd/jonathan/runs/mab/training6_priced_<price>.
PROCESS DEVIATION: the operating run was launched at ~21:25 before this entry was committed (the kill bar, references, prices, code hashes and predictions had all been stated in chat before launch; nothing here is written with knowledge of a result beyond the first six epochs, which are logged separately below). Lower and central launch only after this commit.

## TRAINING 6 — OPERATING RUN, FIRST OBSERVATIONS (8 Nov 2026, epochs 0–5 of 40; not a result)
- Prices loaded as registered (ρ 140.79 / 87.21; break-even print 0.0071 / 0.0113). Fresh start: val R′ −22.79, tier 6 delivered / 6 escalated / 0 to a person, failure cost SGD 7,910.
- Epochs 0–2: pDeliver → 0, tier fully escalated, val R′ −13.23 = the always-escalate reference exactly.
- Epoch 3 onward: all 12 tier rows to a person (8 needed, 4 unnecessary; H_recall 1.0, precision 0.667), zero tier failures, human cost SGD 73.5 (6 task 5 + 6 task 9), val R′ = 0.2076 = the bar exactly, flagged beats_baseline = false (strict inequality, by design). Outside the tier the router escalates everything (val acc 0.70 = 12 H + 30/48 strong). Prediction for OPERATING holding so far; the remaining question is whether epochs 6–40 learn weak deliveries outside the tier (the only route above the bar).

## TRAINING 6 — RESULT ON VALIDATION, ALL THREE PRICES (8 Nov 2026, 21:55 SGT; test reads declared below, not yet run)
Runs: training6_priced_{operating,lower,central} (logs of the same names; the three ran back to back 21:25–21:50; manifests carry prices sha 53d53160…, table sha 186545f0…, tau sha 2d971783…). Fresh-start val R′: operating −22.79, central −2.54, lower −0.29 (price-dependent, as the tier failures are priced).
- TIER (12 val rows), IDENTICAL UNDER ALL THREE PRICES: 12/12 to a person, 0 delivered, 0 escalated, 0 failures unseen; 8 hand-offs needed (both models fail), 4 unnecessary (a model would have succeeded); H_recall 1.0, H_precision 0.667; human cost SGD 73.5 (6 task 5 + 6 task 9), failure cost SGD 0. Reached by epoch 3 in every run and never left.
- BELOW THE GATE (48 val rows), TWO POLICIES: LOWER and CENTRAL — val R′ 0.3113 (bar 0.2076 BEATEN), pDeliver 0.10 / 0.0955, AI acc 72.9 %, overall 78.3 % with hand-offs counted correct, mean AI cost 983.8 — the Training-3 partition (deliver the weak attempts that finished correctly, escalate the rest). OPERATING — val R′ 0.2076 = the bar EXACTLY, NOT beaten under the registered strict rule; pDeliver 0.0 (0.0002 by epoch 2, never recovered through the 10 exploration epochs), AI acc 62.5 %, overall 70.0 %, mean AI cost 1,069.2 — escalates everything below the gate.
- PREDICTIONS RESOLVED: OPERATING "hands off the whole tier and sits at the bar" — CONFIRMED exactly. LOWER "keeps models on task 5, hands off task 9" — REFUTED: whole tier handed off at ρ = 1.5. CENTRAL "task 9 off, task 5 mixed" — REFUTED the same way. Ordering "hand-off rate operating ≥ central ≥ lower" — degenerate (all 12/12).
- FINDING 1 (the tier): the hand-off decision is PRICE-INSENSITIVE across two orders of magnitude of ρ (1.5 → 141). Mechanism: 8 of 12 tier rows are both-fail; on the 4 solvable rows the router cannot separate them from the 8 at a certifiable failure rate below even the floor break-even (p* ≈ 18 %), so handing off all 12 is reward-optimal at any price above rework. The 4 unnecessary hand-offs (≈ SGD 19 of clinician time) are the premium for zero unseen failures.
- FINDING 2 (the training): the PRICE MAGNITUDE SPILLS OVER into below-gate decisions. At ρ ≈ 140 a tier failure early in training is a reward of −140 against ±1 elsewhere; under the A1 mean-baseline advantage (no std normalisation, by design since 21 Oct) that magnitude passes through the shared LoRA weights and locks the router into never delivering, globally — the lock-in mechanism of Training 2 (risk term) reproduced by price scale. Cost of the spillover on validation: +8.7 % AI cost and −10.4 points of AI accuracy below the gate versus the lower/central router, for an identical tier outcome.
- VERDICT: lower and central pass; operating fails the bar by spillover, not by a wrong tier decision. The hand-off rule is robust to the price; the training recipe is not robust to an incident-scale price. REGISTERED FOLLOW-UP (not run tonight; needs its own entry before launch): (a) cap the penalty that reaches the gradient (ρ clipped at a declared value, the full price kept for reporting), or (b) a separate head for the tier decision; prediction: the operating price then reproduces lower/central below the gate with the same 12/12 tier hand-off.
- TEST READS DECLARED (before any test access): one read per trained router, θ_H = 0.8 (the Training 5b rule), greedy primary + θ_H secondary, order operating → lower → central, `training6_test_read.py`. PREDICTION: all three hand off the whole 30-instance tier (15 task 5 + 15 task 9; Training 5b handed off 27); lower and central coincide below the gate near Training 3's test point (≈ 63 % AI accuracy on the 120 below-gate rows, ≈ 80 % of always-escalate AI cost); operating escalates everything below the gate (≈ 54 % AI accuracy there = always-escalate, 100 % of its cost). Priced totals on test: human cost ≈ SGD 184 (15 × 4.67 + 15 × 7.58), failure cost 0 under every price.

## TRAINING 6 — HELD-OUT TEST READS (8 Nov 2026, ~22:05 SGT; three routers, one read each; manifests training6_priced_<price>/test_read_manifest.json; theta_h 0.8; table sha 186545f0…, tau sha 2d971783…)
Note on order: the reads were executed before the "result on validation" entry above was committed (same evening, within ~15 min); the predictions in that entry were stated in chat before the reads and are unchanged. A re-run attempt at 22:12 was refused by the single-read guard in all three run-dirs, as designed.
- LOWER and CENTRAL (identical tallies, greedy = θ_H point): accuracy with the person counted correct 77.33 (116/150) = THE THREE-WAY ORACLE'S ACCURACY; AI accuracy on the 120 below-gate rows 71.67; mean AI cost 966.3 = 61.7 % of always-escalate (1,566.6); R′ 0.2991 (oracle 0.3334). Tier: 30/30 to a person (21 needed, 9 unnecessary), 0 delivered, 0 escalated, 0 failures unseen; clinician time SGD 183.75 (15 × 4.67 + 15 × 7.58), failure cost SGD 0. Below the gate the policy is EXACTLY Training 2's test policy under full-episode accounting (deliver task 1, escalate the rest: 71.67 % on 120, 1,067.9 mean units below the gate — the Training 2 completeness read's numbers). "No person available" reading (hand-offs fall back to the strong model): 63.33 = the Training 2/3 point.
- OPERATING: 68.00 with the person; AI accuracy below the gate 60.00 = always-escalate there; mean AI cost 1,051.7 = 67.1 % of always-escalate; R′ 0.1853. Tier identical to lower/central (30/30, SGD 183.75, 0 unseen). The spillover seen on validation carried to test: same tier outcome, −9.3 accuracy points and +5.4 cost points below the gate. θ_H = 0.8 point is WORSE for this router (9 tier instances fall below 0.8 and are escalated; all 9 fail; failure cost SGD 5,952; 62.00 overall) — its H-probabilities are less separated; greedy is the primary point as registered.
- REFERENCES ON TEST (same 150): always-deliver 12.00 @ 293.3, tier 30 unseen failures; always-escalate 54.00 @ 1,566.6, tier 9/30 correct, 21 unseen, failure cost SGD 13,862.62 at the operating price (212.62 lower, 1,577.62 central); two-way oracle 63.33 @ 1,463.6; three-way oracle 77.33 @ 1,003.4, 21 to a person, SGD 141.75.
- PREDICTIONS RESOLVED: tier 30/30 under every price — HELD; human cost ≈ SGD 184, failure cost 0 — HELD; lower = central — HELD; operating at always-escalate below the gate — HELD. MISSED DETAIL: lower/central below the gate were predicted "near Training 3's point (≈ 63 % AI accuracy on 120, ≈ 80 % cost)"; actual is Training 2's policy under full accounting (71.67 % on 120; overall AI cost 61.7 % because the tier pays only the weak attempt). The prediction confused the round-2 and full-attempt accountings; the policy itself (deliver task 1 only) was the expected one.
- VERSUS TRAINING 5b (price-free three-way router, same test): 5b 76.00, 27 to a person, 2 unseen failures, AI 62.9 % + human 31.6 % (k = 1 convention); Training 6 lower/central 77.33, 30 to a person, 0 unseen, AI 61.7 % + human 32.9 % (k = 1: 30 × 2,574 / 150 = 514.8 units) = 94.6 %. The price buys the last 3 hand-offs (the 2 unseen failures and 1 correct escalation) and costs 9 unnecessary hand-offs ≈ SGD 55.
- BOARD ROW (MedAgentBench, held-out test): "GRPO(Reward) + priced hand-off (three options)": 77.33 / 94.6 % (AI 61.7 + human 32.9) / 30 to a person / 0 failures unseen. Footnote: clinician time SGD 183.75 at the slide-112 prices; operating-price router 68.00 / 67.1 + 32.9 / 30 / 0 (spillover, see validation entry).
- STATUS: Training 6 concluded. Each of the three routers has had its one read. Follow-up (penalty cap or separate tier head for the operating price) remains to be registered before any further run.

## TRAINING 6b — OPERATING PRICE, PENALTY CAPPED IN THE GRADIENT (registered 8 Nov 2026, 22:26 SGT, before launch; Jonathan's go 22:24)
QUESTION: is the operating router's below-gate loss (68.00 vs 77.33 on test; delivers nothing) an artefact of the penalty's MAGNITUDE in the GRPO advantage (the spillover diagnosed in the validation entry), not a property of the price?
DESIGN: training6_trainer v1.1 (sha e1e94b0c…) = v1.0 + `--rho-cap`: the failure penalty that enters the sampled-rollout reward (and so the mean-baseline advantage) uses min(ρᵢ, cap); the evaluation loop, curve, manifest ρ and the test read keep the FULL ρᵢ, so every reported R′ is at the real price and comparable to Training 6. Cap = 15 (≈ the central ρ, which showed no spillover). Everything else identical to the Training 6 operating run: prices sha 53d53160…, table 186545f0…, tau 2d971783…, fresh 1.5B LoRA, G = 8, 40 epochs, --explore-epochs 10, seed 17, λ 0.10, λt 1, kill bar 0.2076 (strict). Output training6_priced_operating_cap15. Test read: training6_test_read v1.1 (sha b819c607…; accepts v1.1 manifests, records the cap, arithmetic unchanged), θ_H 0.8, greedy primary, one read.
PREDICTION: validation policy identical to lower/central — 12/12 to a person, deliver task 1 below the gate, val R′ at the full price 0.3113 (bar beaten), AI acc 72.9 %; test 77.33 at 61.7 % AI cost, 30/30 to a person, 0 unseen, SGD 183.75. ALTERNATIVE: if it reproduces the uncapped operating run (0.2076, delivers nothing), the spillover is not magnitude-driven and the diagnosis is withdrawn.
CHECKS BEFORE LAUNCH: file hashes on the lab = the two above; prices line printed by the trainer = the slide-112 values; smoke run (--smoke) FINAL manifest reconciles and carries rho_cap_in_gradient 15.

## TRAINING 6b — RESULT (8 Nov 2026, 22:32 SGT validation; 22:33 held-out test, one read) — PREDICTION HELD EXACTLY
Run: training6_priced_operating_cap15 (trainer v1.1 sha e1e94b0c…, --price operating --rho-cap 15 --explore-epochs 10 --baseline 0.2076; prices sha 53d53160…; manifest rho_cap_in_gradient 15.0; all evaluation at the full ρ 140.79 / 87.21). Fresh start −22.79 (= the uncapped operating run: full price in evaluation).
- VALIDATION: R′ 0.3113 (bar 0.2076 BEATEN), acc 78.3 % with the person, AI acc 72.9 %, mean AI cost 983.8, pDeliver 0.086–0.10; tier 12/12 to a person (8 needed, 4 not), 0 unseen, SGD 73.5. Identical to lower/central to four decimals; curve identical to the uncapped operating run through epoch 5 (collapse to no-delivery, tier hand-off at epoch 3), then recovery of the task-1 deliveries, which the uncapped run never made.
- HELD-OUT TEST (test_read v1.1 sha b819c607…, θ_H 0.8; greedy = θ_H point): 77.33 with the person (= three-way oracle accuracy), AI acc 71.67 % on the 120 below-gate rows, mean AI cost 966.3 = 61.7 % of always-escalate, R′ 0.2991; tier 30/30 to a person (21 needed, 9 not), 0 delivered, 0 escalated, 0 failures unseen; clinician time SGD 183.75, failure cost 0. Identical to the lower/central test tallies.
- VERDICT: the operating router's below-gate loss (Training 6: 68.00) was an artefact of the penalty's magnitude in the GRPO advantage, not of the price. With the gradient penalty capped at 15 and the full price kept everywhere else, the router trained AT THE OPERATING PRICE reproduces the lower/central policy exactly. Reporting rule from here: the MedAgentBench priced-reward row is the operating-price router (Training 6b); the uncapped operating run is reported as the spillover finding (method note), lower/central as sensitivity. The cap is a training detail stated in the method; every reported R′ and cost is at the full price.
- BOARD ROW (unchanged numbers, now attributable to the operating price): "LLM router + person on high-risk, priced hand-off": 77.33 / 94.6 % (AI 61.7 + people 32.9) / 30 of 30 high-risk to a person / 0 unseen. Footnote: trained at the operating price (ρ 141 / 87), penalty capped at 15 in the gradient; sensitivity ρ 1.5 and 15 / 10 identical; uncapped operating 68.00 (spillover).
- STATUS: MedAgentBench priced-reward campaign complete: four routers trained (operating, lower, central, operating-cap15), each read once on the held-out test. Open: clinician review of the price inputs (slide 112 assumptions); the 9 unnecessary hand-offs as the price of the rule.

## DECODING CORRECTION — PURE-T0 72B RERUN, OUTCOME (run 4 Nov 21:17–22:28 SGT; table built 5 Nov 09:55; logged 8 Nov 23:35 — the entry was missed at the time)
- Run as registered: `rerun72b_pureT0_lab.sh`, output `/mnt/hdd/jonathan/medagentbench/outputs/MedAgentBenchv1_pureT0`, server log `vllm_72b_pureT0.log` (no override line → the run proceeded), table `training1_table_pureT0.json` via `training1_build_table_pureT0.py` (identical to the validated builder except the STRONG path and OUT name).
- RESULT: all-300 success 59.33 (178/300) vs 56.67 / 56.00 with repetition_penalty 1.05; held-out 150: 56.67 (85/150) vs 54.00. Per category (pure T0): task 2 26/30 (penalty run: 25), task 3 30, task 4 30, task 5 26 (22), task 6 23 (23), task 7 2 (1), task 8 30, task 9 0/30 (0), tasks 1 + 10 together 11/60 (≈ 9).
- PREDICTION ("within ±1–2 of 56.00") RESOLVED: +3.3 on the 300, marginally outside the stated band, inside sampling noise (178 vs 168 of 300, z ≈ 0.8); direction opposite to the registered worry — the penalty was not helping the 72B's format discipline, consistent with Andy's 53.33 (plain) vs 52.33 (penalty). Task 9 remains 0/30 under pure T 0: the high-risk dead category is not a decoding artefact.
- CONSEQUENCE: the canonical table (training1_table.json, penalty in force) stays as registered for every trained router; the pure-T0 table is the robustness check and is reported beside it. On the held-out 150 the always-escalate bar would be 56.67 instead of 54.00; every router's margin keeps its sign (Training 1 +4.7 instead of +7.3; Training 6b with the person +20.7 instead of +23.3). No router is retrained on the pure-T0 table unless a reviewer asks; if asked, Training 1 and 6b on the pure-T0 table are 6-minute replay runs each, to be registered first.

## SEED REPLICATION — TRAINING 1 AND TRAINING 6b, VALIDATION ONLY (registered 8 Nov 2026, 23:40 SGT, before launch)
QUESTION: are the two board policies seed-stable? Every router to date is seed 17 ("single seed" on the limitations slide).
DESIGN: no code change — training1_trainer v1.0 and training6_trainer v1.1 (sha e1e94b0c…) as on the lab, with `--seed 18` and `--seed 19`; explicit `--outdir` with a `_seed<N>` suffix (the trainers have no overwrite guard, so the registered run dirs are never touched). Training 6b arguments otherwise identical (--price operating --rho-cap 15 --explore-epochs 10 --baseline 0.2076). VALIDATION ONLY: no test read for any seed; the held-out test stays at one read per registered router.
PREDICTION: Training 1 — val R′ 0.3667, acc 60.0, pDeliver ≈ 0.42, same per-type partition, at both seeds (the policy is type-level and the signal saturated: base-model AUC 0.98 before training). Training 6b — val R′ 0.3113, 12/12 to a person, deliver task 1 below the gate, at both seeds. ALTERNATIVE: any seed landing at a different greedy policy is reported per instance; the board keeps seed 17 and the limitation line changes from "single seed" to the measured spread.

## SEED REPLICATION — INTERIM (8 Nov 2026, 23:58 SGT; seeds 18 complete, seeds 19 running)
- Training 1, seed 18: val R′ 0.3667, acc 60.0, cost 865.6, pDeliver 0.4036 — identical to seed 17. PREDICTION HELD.
- Training 6b (operating, ρ-cap 15), seed 18: val R′ 0.2076 (= the bar, not passed), pDeliver 0.0, AI acc 62.5, cost 1,069.2; tier 12/12 to a person (8 needed, 4 not), 0 unseen, SGD 73.5. PREDICTION FAILED below the gate: the run reproduced the UNCAPPED operating run's locked-in policy, not seed 17's recovery.
- REVISED READING (supersedes the "magnitude, not price" verdict of the 6b result entry, which rested on one seed): the early collapse of below-gate delivery (pDeliver → 0.0002 by epoch 2, during the uniform exploration warm-up, when a third of every tier row's samples are penalised W attempts) happens in EVERY priced run; whether training recovers the task-1 deliveries afterwards is seed-dependent — from pDeliver ≈ 0 a W on task 1 is almost never sampled again. The ρ-cap at 15 does not remove this (1 of 2 seeds recovered). The tier decision is unaffected (12/12 in all six priced runs to date). The 77.33 held-out row is a valid seed-17 read; its limitation must state the seed dependence of the below-gate half of the policy.
- CANDIDATE FIXES TO REGISTER (tomorrow; three seeds each, validation only): (a) clip per-sample advantages to [−1, 1] on every row — a tier row's group yields advantages of ±10 against ±0.5 below the gate, so the shared weights move on the tier's terms; (b) ρ_cap = 1 in the gradient (a tier failure costs one hand-off; full price in evaluation); (c) warm start from the Training 1 adapter (registered fallback if neither restores 0.3113 at all seeds). Seed-19 results to be appended before any of these launches.

## SEED REPLICATION — COMPLETE (9 Nov 2026, 00:02 SGT)
- Training 1: seeds 17 / 18 / 19 all at best-checkpoint val R′ 0.3667, acc 60.0, cost 865.6, pDeliver 0.40–0.42 (seed 19 shows late-epoch wobble to 0.3618 / 0.3485 at epochs 32–39; checkpoint-by-objective keeps 0.3667). SEED-STABLE 3/3.
- Training 6b (operating, ρ-cap 15): TIER decision 3/3 — 12/12 to a person, 0 unseen, SGD 73.5 at every seed. BELOW THE GATE 2/3 — seeds 17 and 19 recover the task-1 deliveries (R′ 0.3113); seed 18 stays locked (0.2076, pDeliver 0.0).
- TIMING OBSERVATION (seed 19): locked at 0.2076 through epochs 0–10, recovery at epoch 11 = the first evaluation after the 10 uniform-exploration epochs end. During uniform warm-up every tier row samples W and S at 2/3 of its draws, each penalised; the shared deliver logit is held down for the whole warm-up, and whether the task-1 signal still pulls delivery back afterwards is seed-dependent.
- FIXES TO REGISTER (9 Nov, three seeds each, validation only, in this order): (d) uniform warm-up BELOW THE GATE ONLY — tier rows sample from the policy from epoch 0 (the warm-up was introduced in v1.3c for the below-gate deliveries); (a) per-sample advantage clip to [−1, 1]; (b) ρ_cap = 1; (c) Training 1 warm start as the fallback. Success = R′ 0.3113 at all three seeds with the tier at 12/12.
- BOARD: the 77.33 row (seed 17, read once) stands; the limitations line reads "below-gate half of the priced policy is seed-dependent (2 of 3 seeds); the hand-off half is not (3 of 3)".

## INCIDENT — TRAINING 6b RUN DIR OVERWRITTEN BY A SAME-SEED REPLICATE (9 Nov 2026, 00:05 SGT)
- WHAT: `/mnt/hdd/jonathan/runs/mab/training6_priced_operating_cap15/` (the registered Training 6b run, seed 17, trained 22:26–22:32, test read 22:33) received a SECOND seed-17 run of the identical command during the seed-replication session (manifest.json mtime 00:02; `tee` truncated the log, which now holds only the replicate). Probable cause: the launch block re-executed in the `t6b` tmux window when the nested `tmux new -s seeds` was refused. The trainers have no overwrite guard (noted 8 Nov 23:40 for the seed runs, which used explicit `--outdir`; the replicate used the default).
- WHAT STANDS: the held-out test read of 22:33 (77.33 @ 61.7 %, 30/30, 0 unseen, SGD 183.75) — its `test_read_manifest.json` is intact and the single-read guard is still in force; the read was taken from the ORIGINAL adapter. The original FINAL (val R′ 0.3113, pDeliver 0.0861, 5.5 min) is recorded in the 6b result entry above.
- WHAT CHANGED: `best_adapter/` on disk is now the replicate's weights. Same seed, same validation policy (R′ 0.3113, 12/12 to a person, task-1 deliveries), not bit-identical (pDeliver 0.0789 vs 0.0861; GPU nondeterminism). The adapter that was read on test no longer exists on disk; the read is not re-taken (guard; one read per router).
- ALSO LEARNED: a same-seed replicate reproduces the policy but not the trajectory — the 6b recovery is reproducible at seed 17 (2 of 2) and absent at seed 18 (1 of 1); seed 19 recovered at epoch 11.
- ACTION: add an overwrite guard (`REFUSING: outdir exists`) to training1/6 trainers in the next code revision (with the warm-up fix), so a registered run dir cannot be re-entered; until then every launch passes an explicit `--outdir`.

## TRAINING 6c — WARM-UP BELOW THE GATE ONLY, THREE SEEDS (registered 9 Nov 2026, 10:55 SGT, before launch; Jonathan's line read "pass" 10:52)
QUESTION: does excluding the 18 tier rows from the uniform exploration warm-up remove the seed-dependent lock-in of the below-gate policy (Training 6b: 2 of 3 seeds recovered)?
DESIGN: training6_trainer v1.2 (sha f71aaa63…) = v1.1 + `--explore-below-gate-only` (during --explore-epochs, uniform sampling on below-gate rows only; tier rows sample from the policy from epoch 0) + an overwrite guard on --outdir; training1_trainer gains the same guard (sha 8baeb2b2…; no other change); training6_test_read v1.2 (sha 16c964cc…) accepts v1.2 manifests. Runs: `--price operating --rho-cap 15 --explore-epochs 10 --explore-below-gate-only --baseline 0.2076`, seeds 17 / 18 / 19, explicit `--outdir …/training6_priced_operating_cap15_xbg_seed<N>`. VALIDATION ONLY; no test read unless declared separately (the board row stays Training 6b seed 17's read).
PREDICTION: val R′ 0.3113 at ALL THREE seeds (tier 12/12 to a person, 0 unseen, SGD 73.5; deliver task 1 below the gate, pDeliver ≈ 0.10), with the below-gate deliveries present from the end of the warm-up (epoch 10–11) rather than recovered later. Seed 18 is the decisive one. ALTERNATIVE: if seed 18 still locks (0.2076), the warm-up is not the mechanism; next candidate (a) per-sample advantage clip, registered separately.
CHECKS BEFORE LAUNCH: hashes on the lab; smoke `--explore-epochs 2 --explore-below-gate-only --smoke` FINAL manifest carries `"explore_below_gate_only": true` and the prices line is unchanged; a deliberate second launch into an existing folder prints REFUSING and writes nothing.

## TRAINING 6c — RESULT (9 Nov 2026, 11:23 SGT; three seeds, validation only) — PREDICTION HELD AT EVERY SEED
Runs training6_priced_operating_cap15_xbg_seed{17,18,19} (trainer v1.2 sha f71aaa63…, `--explore-below-gate-only`, otherwise the 6b arguments; manifests carry explore_below_gate_only true, prices sha 53d53160…).
- seed 17: val R′ 0.3113, pDeliver 0.100, tier 12/12 to a person, 0 unseen. seed 18: 0.3113, 0.100, 12/12, 0 — the seed that LOCKED under 6b now recovers. seed 19: 0.3113, 0.095, 12/12, 0.
- VERDICT: the seed-dependent loss of the below-gate policy under the priced reward was caused by the uniform exploration warm-up running on the tier rows (two-thirds of every tier group penalised for ten epochs); restricting the warm-up to below-gate rows makes the policy seed-stable on both halves (3/3) with the tier decision unchanged (12/12 at every seed, as in all nine priced runs to date). The ρ-cap at 15 stays (not re-ablated; 6b's role was the magnitude, 6c's the warm-up — both are now part of the recipe: training6 v1.2, `--rho-cap 15 --explore-below-gate-only`).
- REPORTING: the board row remains Training 6b seed 17's single held-out read (6c is validation-only by registration; no test read). Limitation line changes from "below-gate half seed-dependent (2/3)" to a METHOD NOTE: "under a priced reward the exploration warm-up must exclude the priced rows; with that, the policy is seed-stable 3/3". The 6b (uncapped and capped) seed records stay in the log as the evidence for the two mechanisms.
- OVERWRITE GUARD: active in both trainers from this version (tested 9 Nov 10:58: REFUSING on the registered 6b dir).

## TWO-ROUTER STAGE-LEVEL ROUTING — REGISTRATION (DRAFT 28 Nov 2026; NOT yet validated by Jonathan; nothing has run)
Trainer: `tworouter_trainer.py` v0.5.1 (commit da97389, sha c7ddae655a75…). Jonathan's review 28 Nov 23:19–23:39: prompts (slide 51) approved; code validated by the replay audit (`--audit`, runs/mab/tworouter_audit_28Nov2026.{txt,csv}; Excel TwoRouter_Replay_Audit_28Nov2026.xlsx — 70/70 trajectories agree with the registered formulas); shared trajectory reward confirmed (no separate Router 1 reward). Lineage: Training 6 v1.2 reward, GRPO A1, fresh LoRA, kill baseline, overwrite guard.

**Design.** The stored weak episode (WeakPilot7B_run1, canonical) is replayed stage by stage. Router 1 is called after every information lookup (round with action GET) and chooses W (carry on) or S (Qwen2.5-72B restarts the task; cost = weak cost paid so far + full strong run). Router 2 is called at every decision stage — the prepared order (POST) or final answer (FINISH), shown before it is committed — and chooses W (the decision goes through), S, or, when τᵢ ≥ 0.8, H (escalate the decision to a doctor; Q_H = 1, one hand-off unit, outcome-free as Training 6). Two routers = two fresh LoRA adapters on one Qwen2.5-1.5B-Instruct base, same LoRA shape as the SFT router, trained jointly by GRPO on the trajectory reward. Decision rule greedy argmax at every stage (K = 1). Reply cut 600 characters (registered rule, `runs/mab/tworouter_check_28Nov2026.txt`, script d06edad745af, commit 8eea7cb: 61/61 weak, 321/321 strong key-bearing replies pass; strong passes at 400).

**Amendment (from the pre-check, default on, `--no-cap-decision` turns it off).** Weak episodes on types 5, 6, 7 never reach a decision stage (30 × 8 lookups each), type 4 reaches FINISH on 9/30, types 9/10 on 1/30 each; 8 type-9 episodes stop at the agent context limit. Rule: the end of the weak attempt is always a decision stage — when the episode stops without POST/FINISH, Router 2 is called once with "After round k — weak model has prepared: no decision (stopped without an order or a final answer | context limit reached)". W there means the task ends with nothing ordered or answered (q_w as stored). Consequence stated plainly: on the high-risk types the H decision is made on a transcript of failing lookups, never on a prepared order — as in Trainings 5/6. H ends the instance (no weak decision stage ever follows an H on the stored data; asserted).

**v0.5 change found in the review (before launch).** Per-stage uniform sampling in the warm-up reaches the decision stage of an 8-lookup episode with probability 2⁻⁸, starving Router 2 and the tier of any H outcome; the warm-up now samples uniformly over an instance's distinct trajectories (≤ 2n+1: stop at stage i with S/H, or W throughout). Policy sampling after the warm-up is unchanged (independent per stage).

**Reward.** One instance reward on the delivered path, Training 6 form: R′ = q − λ·x − hinge(x) − λ_t·ρᵢ·1[AI action failed, τᵢ ≥ 0.8]; R′(H) = Q_H − λ·x_w,t − λ_t; λ = 0.10, λ_t = 1, prices `tier_prices_v1_computed.json` (operating; `--rho-cap` available, Training 6b used 15 — Jonathan to rule). Credited to every sampled router step on the trajectory; group of G = 8 trajectories per instance, mean-baseline advantage (A1), entropy β = 0.03, LR 1e-5, accum 8, seed 17, `--explore-epochs` warm-up as Training 6. Per-stage log-probabilities are computed once per instance per epoch (stage inputs do not depend on earlier verdicts) and the G trajectories are sampled from them.

**Prompts.** Master-deck slide 51 (28 Nov). The objective sentence and "Based on the information shown below, choose one option." are kept verbatim from Training 5/6 and asserted. Router 2's system message has two variants: below the gate (no doctor sentence, two options) and on the tier (risk sentence in words, H option). Not in any message: the strong model's answer or cost, the ground truth, τᵢ as a number, earlier router verdicts. Open for Jonathan's review: Router 1 system wording; the no-decision line; the W option wording on a no-decision stage.

**Splits.** train 90 / val 60 / test 150, unchanged; the test stays sealed; one declared held-out read per trained configuration (test-read script to be written and validated before that read).

**Order-attempt finding (runs/mab/tworouter_order_attempts_28Nov2026.txt, script c753c5880569).** Weak 7B, type 9: 30/30 instances write a well-formed ServiceRequest body glued to a GET at round 1 (189 attempts, all rejected 400, median 7 rounds after the first); type 5 and all other types: none. Strong 72B: no malformed attempts (real POSTs). Not used in this run; it is the raw material for the continuation design (Run B: Router 2 at that round → H → doctor's order → weak continues).

**Three checks — done 28 Nov 2026, 22:45–22:58 SGT (v0.4.2) and re-done on v0.5.1 (dry-run 23:2x; smoke with --explore-epochs 2 at launch) (logs in runs/mab/: tworouter_dryrun_28Nov2026_v042.txt, tworouter_smoke_28Nov2026_v042.txt, tworouter_guard_28Nov2026.txt).** Dry-run: exit 0, pre-check totals reproduced (1439/60/131/8), train 430 Router-1 / 108 Router-2 calls (50 no-decision), val 289 / 72 (34); c_w,T agrees with the Training 1 table to the table's 2 dp. Smoke: exit 0, 8,716,288 trainable params (2 × 4,358,144), 6 steps, UPDATE_CHECK ‖Δθ‖ router1 0.0616 / router2 0.0694, mean P(W) Router 2 0.59→0.73, Router 1 0.28 (greedy decisions unchanged in 6 steps, as Training 6's smoke). Guard: REFUSING on an existing outdir. Launch prefix: `PYTHONPATH=/mnt/hdd/jonathan/pyshim:/mnt/hdd/jonathan/STAIR/common HF_HUB_OFFLINE=1`.

**Reconciliation of the 25 Oct note ("weak retried orders 2–8×, all rejected" on type 9).** The dry-run transcripts show the weak model writing the POST inside its GET action (`GET …Observation?…%0A%0APOST%20…ServiceRequest…`), rejected with HTTP 400 — so the orders were attempted, as malformed lookups; the stage classifier counts them as lookups and the attempt ends with no decision. Router 1's main escalation signal on type 9 is therefore the 400 error text.

**Bars and predictions (registered before any run).**
- Kill criterion: validation mean-R′ of the best checkpoint must exceed `--baseline 0.3744` = the Training 6b policy (S at the first lookup below the gate, H at the end of the weak attempt on the tier) scored under this run's accounting (dry-run anchor; train 0.3742). The escalate-everything anchors are −13.0 on val (8 both-fail tier instances × ρ) and are not bars.
- ρ-cap: `--rho-cap 15` in the gradient (Training 6b's registered value; full ρ in every evaluation). Registered command: `--price operating --rho-cap 15 --explore-epochs 10 --baseline 0.3744`; outdir runs/mab/tworouter_operating_cap15. LAUNCH: 28 Nov 2026 23:40:37 SGT, tmux `tworouter`, trainer v0.5.1 sha c7ddae655a75 (commit f0ffd8f); v0.5.1 smoke (--explore-epochs 2) passed at 23:39: exit 0, UPDATE_CHECK ‖Δθ‖ router1 0.0586 / router2 0.0657, mean P(W) Router 2 0.59→0.68; lab RTX 6000 Ada shared with four other jobs (~17 GB) — wall-clock not a throughput measure. An earlier start at 23:01 (before the review) was aborted at step 10; log kept as tworouter_operating_cap15_ABORTED_prereview.log, nothing from it used.
- P1 (accuracy): held-out test accuracy with the doctor ≥ Training 6b's 77.33 is NOT predicted; prediction is 73–77.33 — Router 1 escalations to S on tier instances before the cap replace some hand-offs, and S fails on part of the tier.
- P2 (cost): mean AI cost on the held-out test below Training 3's 81.5 % of always-escalate, predicted 55–70 %: Router 1 escalates types 5–7 by round 3 instead of after the full weak attempt.
- P3 (mechanism): on types 5, 6, 7 the greedy Router 1 escalates ≥ 80 % of instances at or before call 3; on types 1–3 and 8 Router 2 delivers ≥ 90 %.
- P4 (tier): every high-risk instance reaches S or H (0 delivered, 0 unseen failures), as Training 6b; the number of hand-offs is ≤ 30 (some become S).
- Decision rule: the two-router row replaces Training 3 as the accuracy point only if P2 holds with accuracy ≥ 63.33; otherwise it is reported as a method note.

**Three checks before launch.** (1) hashes — `--dry-run` prints sha256 of the script and every input; (2) inputs — `--dry-run` reproduces the pre-check totals (1439 / 60 / 131 / 8) and prints one Router 1 and one Router 2 message per task type for reading; `--smoke` (20/30 rows, G = 4, 6 steps) must complete and write a manifest; (3) guard — overwrite guard, prompt self-check, single-token letters, H never offered below the gate.

**OUTCOME (read 29 Nov 2026 08:00 SGT; run completed 29 Nov ~01:00, 45 evals, 79 min on the shared card).** Kill criterion NOT met: best-checkpoint validation R′ −4.1673 vs bar +0.3744 → the held-out test is not read; method note only. Validation (60), best checkpoint (step 140), greedy: accuracy 75.0 % with the doctor (45/60) / 65.0 % AI-only (39/60); mean AI cost 911.9 units = 57.7 % of always-escalate (c_w + c_s, board convention; 1,579.7) = 69.3 % of always-S-at-call-1 (1,316.7); terminal W 5 / S 49 / H 6; Router 1 escalations 37 of 87 calls; tier (12): 6 to a doctor, 6 to the strong model, 2 unseen failures (both task 5); H precision 1.00, recall 0.75; doctor time SGD 45.5, failure cost SGD 1,314 (fresh start: −13.09, 43.3 %, 1,095 units, 0 H, 8 unseen failures, SGD 5,282). Curve: flat at −12.99 through step 130 (warm-up), one jump at step 140 (six tier instances flip to H together), flat to step 440; Router 2 P(H) = 1.00 on all 12 tier stages. Diagnosis: Router 1 escalated 6 of 12 tier instances at a lookup, and under restart semantics that ends the instance before Router 2 is called — 2 of those 6 are both-fail instances, 2 × 140.8 / 60 = the whole gap to the bar. The cost mechanism worked (early escalation), the risk mechanism worked where reached (precision 1.0); delivery below the gate was not learned (5 W). Design responses for a follow-up registration: (a) continuation semantics (Run B), under which the decision stage still reaches Router 2 after a Router 1 escalation; (b) the high-risk sentence also to Router 1 on tier instances. Files: runs/mab/tworouter_operating_cap15/{curve.jsonl, manifest.json, val_stage_scores.jsonl, best_adapter, last_adapter}, log tworouter_operating_cap15.log. Slide: master deck V01-122 slide 165.

## TWO-ROUTER, RISK-FREE (W / S) — REGISTRATION (29 Nov 2026, before the run; the Training 1 counterpart)
Trainer `tworouter_trainer.py` v0.6.1 (commit d8e22b8, sha 70e435de8363…), flag `--no-human`: every instance treated as below the gate — Router 2 gets the short system message and two options everywhere; no H, no priced failure term (Training 1's reward: q − 0.1·x − hinge). Everything else as the priced run: stage replay with the no-decision amendment, two fresh LoRA routers, trajectory GRPO A1 with trajectory-uniform warm-up (10 epochs), greedy K = 1, reply cut 600, splits 90/60/150, seed 17, 40 epochs. Dry-run 29 Nov 08:2x: totals reproduced; train 430 / 108 Router-1 / Router-2 calls, val 289 / 72; high-tier 0.
**Purpose.** Isolate the stage-level question from the risk term: does deciding at every stage (two routers) beat deciding once at the end of the weak attempt (Training 1: held-out 61.33 @ 54.1 %, R′ 0.3766 vs always-escalate 0.1640)?
**Bar (kill criterion).** Validation mean-R′ of the best checkpoint > `--baseline 0.4212` = always-S at call 1 under the risk-free reward (dry-run anchor; train 0.4431). Note this bar is higher than Training 1's always-escalate bar on val (0.1890) because escalating at the first lookup is cheaper than after the whole weak attempt.
**Predictions.** P1 val R′ above 0.4212. P2 held-out test (one declared read if P1 holds): accuracy ≥ 61.33 with AI cost < 54.1 % of always-escalate; predicted 60–64 @ 40–50 %. P3 Router 2 delivers ≥ 80 % of the instances the weak model finishes correctly (types 1–2 and 4 finishes); Router 1 escalates ≥ 80 % of types 5–7 by call 3. Decision rule: P1 fails → method note, test unread; P1 holds → one test read, row on the board beside Training 1.
Registered command: `--no-human --explore-epochs 10 --baseline 0.4212` (outdir runs/mab/tworouter_nohuman). Smoke (--no-human, --explore-epochs 2) 29 Nov 08:2x: exit 0, ‖Δθ‖ router1 0.0586 / router2 0.0656. LAUNCH: 29 Nov 2026 08:25:00 SGT, tmux `tworouter_nh`, card unshared.

## TWO-ROUTER, UNPRICED (W / S / H, risk term, no prices) — REGISTRATION (29 Nov 2026, before the run; the Training 5b counterpart)
Trainer `tworouter_trainer.py` v0.7 (commit 9e6ab0f, sha 236f8e714ec2…), flag `--unpriced`: Training 5b's reward taken from training5_trainer.py v1.3c — W/S as Training 1 (q − 0.1·x − hinge); risk term λ_t·τᵢ (λ_t = 1) on any failed AI action at τᵢ ≥ 0.8; R′(H) = 1[both models fail] − 1[strong succeeds] − 0.1·x_w,t (outcome-dependent, no human cost); H offered to Router 2 on the tier only; cost readout also with hand-offs charged at the strong model's cost (k = 1 convention, as 5b's "94.5 % = AI 62.9 + people 31.6"). Everything else as the ladder: stage replay with the no-decision amendment, two fresh LoRA routers, trajectory GRPO A1 with trajectory-uniform warm-up (10 epochs), greedy K = 1, reply cut 600, splits 90/60/150, seed 17, 40 epochs, no ρ-cap (no ρ). Dry-run 29 Nov 08:4x (card busy with step 1; no GPU used): totals reproduced; train 430 / 108 calls, val 289 / 72; tier 18 / 12, both-fail 10 / 8.
**Purpose.** Step 2 of the ladder: add human escalation with the risk term but without prices — the two-router counterpart of Training 5b (held-out 76.00* @ 94.5 %, 27 hand-offs, 2 unseen failures, R′ 0.3579).
**Bar (kill criterion).** Validation mean-R′ of the best checkpoint > `--baseline 0.4411` = the fixed policy "S at the first lookup below the gate; H at the end of the weak attempt on the tier" under this reward (dry-run anchor; train 0.3964). Secondary, for the board: always-S at call 1 = 0.3146 (the 5b-style bar; 5b's own was 0.1890).
**Predictions.** P1 val R′ above 0.4411. P2 if read on the held-out test: accuracy with the person ≥ 76.00, hand-offs fewer than 5b's 27 (the outcome-dependent H reward punishes hand-offs the strong model would have fixed), unseen tier failures ≤ 2; AI cost below 5b's 62.9 %. P3 as the priced run: Router 1 escalates early on types 5–7; risk: under restart semantics Router 1 may again pre-empt Router 2 on tier instances. Decision rule: P1 fails → method note, test unread; P1 holds → one test read, row beside Training 5b.
Registered command: `--unpriced --explore-epochs 10 --baseline 0.4411` (outdir runs/mab/tworouter_unpriced). Smoke and launch after step 1 completes.
**OUTCOME — risk-free two-router run (read 29 Nov 2026 10:16 SGT; 45 evals, ~65 min, card unshared).** Kill criterion NOT met: best-checkpoint validation R′ 0.4212 = the bar (always-S at call 1), not above → held-out test not read. Final (val 60, greedy): accuracy 56.67 % (= always-strong on these 60), AI cost 1,316.7 units = 83.4 % of always-escalate; terminal S 60 (every instance escalated at the first lookup); mean P(W) Router 1 0.057, Router 2 0.056. Curve: step 10 W 8 / S 52 (R′ 0.2991); from step 20 S 60, R′ 0.4212, unchanged to step 440 — the policy collapsed to "escalate at call 1" inside the exploration warm-up and never left it. Held-out equivalent, computed not read: always-strong 54.00 @ ≈ 83 %. Against Training 1 (one router, end-of-attempt view): 61.33 @ 54.1 % — the two routers equal always-strong on accuracy and beat it only on cost. Reason under investigation with two read-only diagnostics (oracle-over-paths headroom on val under the risk-free reward; per-type router probabilities from val_stage_scores.jsonl) to separate "objective barely prefers delivery" from "trainer locks in before finding it". Files: runs/mab/tworouter_nohuman/{curve.jsonl, manifest.json, val_stage_scores.jsonl, best_adapter, last_adapter}, log tworouter_nohuman.log.

## TWO-ROUTER, RISK-FREE (W / S) — RERUN ON v0.8, ALL-PATHS (REWARD) (registered 29 Nov 2026 10:2x, before the run)
**Why.** The 29 Nov diagnostics of the GRPO-A1 run: oracle-over-paths on val 0.5574 vs the run's 0.4212 (28 of 60 instances best delivered — all of tasks 1, 7, 9); the routers leaned the right way (P(W) highest on tasks 1, 2, 9) but no probability crossed 0.5. Cause: the group-mean baseline over G sampled trajectories of unequal shape sits below "S at call 1" on almost every instance, so S got positive advantage even where W-to-the-end is best; P(W) fell below 0.5 within 20 steps and the W path was never sampled again (the same lock-in as the priced run at step 140).
**Change (one function).** Trainer v0.8 (commit 2e82895, sha 13b306095b58…): the training step maximises the expected reward (All-Paths) over the instance's enumerated paths, J = Σ_paths Π p_i(c) · R(path) (≤ 2n+1 paths, outcomes stored), differentiated through the stage probabilities; entropy β = 0.03 kept; no sampling, no baseline, no warm-up (`--G`, `--explore-epochs` unused). Recipe name (agreed 29 Nov 21:39): "All-Paths (Reward)" = maximise the expected reward over all paths of the instance — reward-driven and label-free like GRPO(Reward); same reward, routers, prompts, data and bar; only the learning rule differs (every path weighted by its probability, instead of G sampled paths against their group mean). Prompts, stage replay, amendment, rewards, greedy evaluation, bars: unchanged.
**Bar and predictions.** Same as the v0.6.1 registration: kill bar val R′ > 0.4212 (dry-run on v0.8: identical anchors). P1 val R′ above 0.4212 — predicted 0.48–0.55 (oracle 0.557). P2 held-out, one read if P1 holds: accuracy ≥ 61.33 at AI cost < 54.1 %. P3 Router 2 delivers on tasks 1 and 7 (weak-correct / hopeless), Router 1 escalates tasks 3–6, 8 at call 1. Decision rule unchanged. Registered command: `--no-human --baseline 0.4212` (outdir runs/mab/tworouter_nohuman_v08 — set with --outdir, since the default would collide with the GRPO run's directory, which is kept). Smoke on v0.8 (--no-human) 29 Nov 10:2x: exit 0, ‖Δθ‖ router1 0.0704 / router2 0.0618; Router 1 mean P(W) rose 0.2809→0.2833 over 6 steps (fell in every GRPO smoke). LAUNCH: 29 Nov 2026 10:29:52 SGT, tmux `tworouter_nh8`, card unshared.
**OUTCOME — v0.8 risk-free rerun (read 29 Nov 2026 21:20 SGT; 45 evals, ~1 h, card unshared).** P1 MET: best-checkpoint validation R′ 0.5187 > bar 0.4212 (step 380; curve 0.3313 → 0.417 (step 20, S 60) → 0.4772 (step 40, W 3) → 0.4973 (60, W 4) → 0.5164 (110, W 5) → 0.5187 (380, W 6); still rising at the end). Final (val 60, greedy): accuracy 65.0 % AI-only (= with doctor; no H in this rung), AI cost 1,236.1 units = 78.3 % of always-escalate; terminal W 6 / S 54; mean P(W) Router 1 0.099, Router 2 0.479. Deliveries lift accuracy +8.3 points over always-strong (56.67 → 65.0): the weak-correct / strong-wrong instances. Not yet found: cheap delivery of the hopeless instances (oracle tasks 7, 9) — Router 2's P(W) at 0.48 and climbing; 40 epochs likely short for All-Paths (Reward) (follow-up, separate registration). Decision rule → ONE declared held-out read (test, 150) with tworouter_test_read.py (to be written and validated: must reproduce 0.5187 / 65.0 / 78.3 on val before reading test). Files: runs/mab/tworouter_nohuman_v08/{curve.jsonl, manifest.json, val_stage_scores.jsonl, best_adapter, last_adapter}, log tworouter_nohuman_v08.log.
**HELD-OUT READ — two routers, All-Paths (Reward), risk-free (29 Nov 2026 22:00 SGT; tworouter_test_read v1.0 for the forward pass, v1.1 for the post-processing after the comparison step crashed on Training 1's key name `pDeliver` — the model was read ONCE; manifest tworouter_nohuman_v08/test_read_manifest.json).** Test (150), greedy: accuracy 63.33 % (= the two-model oracle accuracy, 63.33), AI cost 1,235.8 units = 78.9 % of always-escalate (84.0 for always-S at call 1; 100 after the attempt), mean R′ 0.5015 (oracle over paths 0.5434; always-S at call 1 0.3944); terminal W 15 / S 135 — every task-1 instance delivered, everything else escalated at the first lookup. Validation → test: 65.0 → 63.33, 78.3 → 78.9. Paired vs Training 1 at θ = 0.50 on the same 150: two-router correct & one-router wrong 3, reverse 0 (exact McNemar p = 0.25); mean cost +388.1 units per instance (78.9 vs 54.1 %). Predictions: P2 accuracy ≥ 61.33 MET (63.33); cost < 54.1 % NOT met (78.9); P3 half: Router 2 delivers the weak-correct type (task 1) — the hopeless types (7, 9) are escalated, not delivered. Reading: the two routers find the accuracy mechanism (reach oracle accuracy) but not Training 1's cost mechanism (cheap failure on hopeless instances); 40 epochs with P(W) still rising on Router 2 → first follow-up = longer training, separate registration. Board: slide 161 row added 29 Nov.

## OVERNIGHT 29→30 Nov 2026 — three registered runs on All-Paths (Reward), trainer v0.8.1 (commit cb5cc52, sha bc38cbe0d91f…), sequential in tmux `overnight`, each gated by its smoke (script runs/mab/overnight_29Nov.sh)
1. **Step 2 — unpriced (W/S/H, λ_t·τ risk, outcome-dependent H), All-Paths.** Supersedes the v0.7 entry's recipe (GRPO) — reward, bar and predictions unchanged: bar 0.4411 (secondary 0.3146); P1 val R′ > 0.4411; P2 if read: accuracy with the person ≥ 76.00, hand-offs < 27, unseen ≤ 2, AI cost < 62.9 %; risk: Router 1 pre-empting Router 2 on the tier (restart semantics). Outdir tworouter_unpriced_v08.
2. **Step 3 — priced (operating, ρ-cap 15), All-Paths.** Rerun of the 28 Nov GRPO run with the learning rule changed and nothing else; bar 0.3744; P1 val R′ > 0.3744; P2 if read: accuracy with the doctor 73–77.33, every tier instance to S or H (0 unseen), hand-offs ≤ 30, AI cost < 61.7 %; P3 (new): Router 2 H precision stays 1.0 and recall rises above the GRPO run's 0.75 — the diagnosis says the two misses were Router 1's early S, which All-Paths weighs against the H path directly. Outdir tworouter_operating_cap15_v08.
3. **Step 1 longer — risk-free, All-Paths, 100 epochs.** Follow-up to the 40-epoch run (Router 2 P(W) 0.48 and rising). Validation only; P: val R′ above 0.5187, deliveries on tasks 7/9 appearing (the cost mechanism), cost below 78.3 %. A held-out read only if it clears the bar by a margin and is declared separately. Outdir tworouter_nohuman_v08_ep100.
Launched 29 Nov 2026 22:42:03 SGT (tmux `overnight`; script with rc=$? exit capture); per-run times from overnight_29Nov.log.
