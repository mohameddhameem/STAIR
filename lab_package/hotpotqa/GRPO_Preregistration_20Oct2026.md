# GRPO Pre-Registration — Stage-Level Routing
**Dated 20 October 2026 · amends the 13 October plan · drafted for Jonathan's review — not registered until he approves**

---

## 1. Objective and method
Train the two routers (Ret, QA1 — one LoRA adapter each, deployed anatomy identical to SFT) with GRPO: decisions are **sampled** from the router's current probabilities during training, the chosen path executes, and one end-of-episode reward per rollout scores the **delivered answer**. Group advantage = (R′ − group mean) / group std; one batched update covers both routers. No labels anywhere; gold answers appear only inside the reward. Gold passages never enter the training signal (diagnostics only). No QA2 adapter (see §7).

## 2. Data
Our frozen split of the 7,405-question HotpotQA file: **train 4,814 (65%) / validation 1,110 (15%) / test 1,481 (20%)**, seed 20260729 — the same files as every SFT result, so the GRPO-vs-SFT comparison is on identical data. The test split remains held out (read only at declared readouts).

## 3. Reward (unchanged from the certified SFT (label) + Reward recipe)
R′ = tokenF1(delivered, gold) − 0.10 · C_path / 929.
- λ = 0.10 (registered 11 Oct). C_SS = 929 = always-strong policy cost (814 + 115, no weak-first component).
- Path costs are the certified `PATH` dict (imported, never retyped): WW 80 · WS 195 · SW 894 · **SS 929 = C_SS itself** (the certified reward charges the double-escalation path at the always-strong price). The budget term max(0, C/C_SS − 1) (B replaced by C_SS as a definition, 21 Oct) is therefore **literally zero on every path** — "hinge silent at K=1" holds exactly.
- The risk term remains dormant. tokenF1 is computed by the certified `lenient_score.py` (imported, never reimplemented); multiple golds take the max.

## 4. Execution: replay of the certified execution record
Training and validation consume the **certified Config B execution record** (`runs/config_b` stores — minted by `run_labels_agenttts.py` on the SMU cluster with the Config B executors: Ret Qwen2.5-7B/72B · QA Llama-3.2-3B/3.1-70B): every task-model generation for all four paths, produced under greedy decoding. Strong outcomes are replayed, never called. Replay returns the record by construction; GRPO and every SFT result consume the **same record**, which is the comparability guarantee.

**Smoke-test record (20 Oct, with correction):** (a) **Determinism confirmed** — two independent live runs of the grid pipeline (`run_labels4.py`, Config A executors, 10 train instances) matched **60/60 byte-identical**: greedy generation is exactly repeatable within one software environment. (b) **Correction logged:** the first comparison that evening (certified-vs-live, 20/60) inadvertently compared the Config B record against a Config A live rerun — different executors — and is void as replay evidence; no drift claim is made. (c) **Pending, non-blocking:** a proper Config B live-equivalence check = a ~10-instance slice rerun of `run_labels_agenttts.py` on the cluster (its smoke machinery exists), compared against the record. Audit trail: `runs/smoke_grpo_replay`, `runs/smoke_grpo_replay2`.

## 5. Success bar and kill criterion
- **Primary verdict (unchanged metric):** validation composed **lenient-match accuracy at cost**, compared against the certified SFT benchmark **76.85 @ 70.8% of always-SS cost** (same split, same ruler, thresholds locked by the same rule).
- **Kill criterion (training health; currency = delivered-path val mean-R′, greedy decisions at both stages):** GRPO must beat the both-reward pair's **0.6892** (computed 21 Oct from the pair's stored val_scores, greedy at both stages, delivered-path R′ — feasibility report v1.1) within **3 epochs** or training stops and Plan C is considered.
- **Measured scale (feasibility v1.1, val):** always-SS policy 0.6569 → both-reward pair (greedy) 0.6892 → oracle (best path per question) 0.7790. Oracle context: at its best-R′ choices the oracle delivers 81.0% lenient accuracy at mean cost 240 — the measured headroom of routing on this dataset.
- *Recorded to prevent confusion:* the reward-training manifests' `best_val_meanR` values (e.g. 0.7301) are **stage-local expected R′ under assumption A2** — a different quantity, never compared against GRPO's number.

## 6. Feasibility evidence (analysis v1.1, 21 Oct — certified imports only; v1.0 superseded)
- **Scoring integrity:** every implementation imported from the certified modules — `LEN` (standard ruler), `tokenF1`/`PATH`/`C_SS` (reward trainer). The `em_standard` ordering check closed from 92.3% (v1.0's wrong ruler) to **100.0%**.
- **Zero all-tie questions on R′** — the cost term breaks every tie; 100% of questions can yield a non-zero group advantage.
- **Hopeless questions** (all four paths F1 = 0): 9.5% — and on **458/458** (train) and **122/122** (val) the cost term alone ranks WW best: the X→W rule emerges without labels.
- **Routing-gain pool:** a cheaper path matches SS's F1 on **93.2%** of questions; beats it on 9.1%.
- **Reward spread:** p50 = 0.042 (the pure-cost spread; 51.7% of questions have all four F1 tied), p90 = 0.458. Noted risk: half the dataset pushes "be cheap" — training curves will be watched for over-cheapening (entropy floor + drift guard, §9).
- Full report: `runs/config_b/grpo_feasibility/report_v11.json`.

## 7. Deviation log — QA2 revisit condition triggered
Registered 20 Oct (morning): "no QA2 adapter; revisit only if the grid ceiling exceeds 1 point." **Measured ceiling: 3.1–3.8 F1 points** (both retrieval contexts, train and val) — the condition has triggered and is logged here rather than suppressed.
**Resolution (proposed):** QA2 remains closed for the main run. Rationale: (a) the ceiling is an oracle with hindsight — a trained selector captures only a fraction; (b) post-escalation answer selection does not transfer to MedAgentBench's action tasks, which was the original ground for closing it; (c) scope stability of the main comparison. QA2 is **deferred to a post-main-run ablation** on the existing grid (no new compute).

## 8. Thresholds (after training; where θ is born)
STORE → SWEEP → LOCK on validation, no sampling from STORE onward.
- **Rule B (the selection rule, same as the SFT rule):** highest composed accuracy first; candidates within one standard error of the best count as tied; among ties, the cheapest θ wins. Lock before test.
- **Rule A ("cheapest θ clearing the always-strong bar") runs as a free sensitivity analysis** on the same sweep curve; its θ and test result are reported alongside. The rule is never re-picked after seeing test results.

## 9. Training configuration
- **Warm start (primary):** from the label-trained adapters; one additional **from-scratch run with guards** (entropy floor, LR 1e-5, drift check, checkpoint by objective) to test whether exploration alone can lift off — the 11 Oct from-scratch failures predate these guards.
- Decisions sampled during training (temperature/entropy floor in the recipe); inputs byte-identical to SFT (Ret: question + weak's retrieved passages, never the pool; QA1: question + selected passages + weak answer).
- **Plan C contingency (only if the kill criterion fires):** counterfactual end-outcome labels — one all-weak episode plus one stage-flipped episode per stage (S+1 live episodes per task) — minting SFT-style labels from end outcomes.

## 10. MedAgentBench transfer rules (registered now, executed later)
1. **Pinned environment window:** anchors, θ sweep, and held-out test run inside one recorded software environment (GPU driver, torch, transformers logged at phase start; no updates until the held-out test is scored). Justification: greedy generation is exactly repeatable within one environment (60/60, 20 Oct) but floating-point kernels are known to vary across driver/library versions; pinning removes that risk before it can contaminate anchor-vs-sweep comparisons.
2. **Determinism spot-check at phase start:** ~5 calibration tasks run twice; byte-identical outputs required before the ~1,500-episode budget is spent.
3. Sweep design as registered 20 Oct: anchors first (always-weak, always-strong, live, 150 calib tasks); sparse grid of 8 candidate θ values centered on HotpotQA's operating region; one live pass per candidate; Rule B with the ±1 SE tie definition (≈ ±4 pts at n = 150); one global θ (risk-aware extension: one θ per action-risk class, later).
4. Calibration/test split 150/150 (15/15 per category) per team standard; boundary frozen once testing starts; GRPO trains on calib (internal ~120/30 fold for early stopping permitted).
5. **Transfer baseline (decided 21 Oct):** the applicable HotpotQA reference for MedAgentBench is **GRPO both-routers** — held-out test 76.23 @ 80.5% (n=1,481), 78.10 @ 79.0% (n=105), 75.80 @ 84.3% (size-matched 500) — because the cheaper mixed pair (label-trained retrieval + GRPO answering, 75.62 @ 70.8%) requires label-trained adapters that cannot exist on MedAgentBench. Deck reporting follows this: the result table's GRPO column quotes both-routers; the mixed pair stays on the frontier and thresholds slides. Expectation to register: SS-level accuracy at a cost nearer the both-routers result than the mixed pair's.
6. **Risk-conditioned reward constants (PROPOSED 21 Oct — one function, two parameter sets selected by the instance's risk class; registered only when the MedAgentBench pre-registration fixes the constants).** Low/medium risk = the validated HotpotQA setting (λ = 0.10, risk term dormant). High risk (record-mutating actions) = optionally asymmetric Q (a failed high-risk action scores below 0), smaller λ, risk term −λt·Σ max(0, τ − cᵢ) **active with Goodhart guards** (per-class τ; router calibration measured before/after; rolled back if calibration degrades — cᵢ is the router's own confidence, a gameable signal unless guarded), and stricter per-class runtime θ. Must be fixed before training: (a) the risk taxonomy, decidable from the instance before execution (first cut: read-only queries = low/medium, mutating POSTs = high); (b) per-class constants with written rationale; (c) per-class reporting with the noise rule. **Sequencing:** the first campaign runs the validated recipe + per-class θ only; the high-risk column activates as a conditional second step if per-class thresholds prove insufficient.

## 11. Outcome log (appended as results arrive — the register above is not rewritten)
- **21 Oct, registered run (trainer v1.0):** KILL CRITERION FIRED. No eval beat 0.6892 in 3 epochs; best 0.6316 (step 200), final 0.6109 — below the warm start (0.6544) and below always-SS (0.6569). Failure mode: over-cheapening (ret P(W) 0.61 → 0.90; lenient 71.3% → 64.4%; cost 416 → 189), the risk §6 flagged. Artifacts: `runs/config_b/grpo_ret_qa/`.
- **Diagnosis:** the group advantage's /std normalization erases the reward's calibrated magnitudes — on the 52% of questions with all four F1 tied, a ~0.04 cost-only gap becomes a full-strength gradient on half the dataset, outvoting the (up to 0.45, equally normalized) quality signal. The certified expected-R′ trainers push proportionally to the raw gap, which is why the same reward improved what GRPO degraded.
- **AMENDMENT A1 (21 Oct, approved by Jonathan before any further run):** advantage = R′ − group mean, **no std normalization**; everything else unchanged (same reward, same data, same warm start, same kill bar 0.6892, same 3-epoch rule). One variable changed, for the diagnosed reason. Output: `runs/config_b/grpo_ret_qa_a1/`.
- **21 Oct, A1 run outcome:** the diagnosis held — no over-cheapening (ret P(W) stable ≈ 0.62, lenient up to 74.5% from the warm start's 71.3%), mean-R′ climbed 0.6544 → best checkpoint **0.6908** vs bar 0.6892: **parity within noise, not a beat** (best logged eval 0.6887 at step 600; the +0.002 on reload is adapter save/load precision in fp16). Peak near the epoch-0/1 boundary; mild overfit after (checkpoint-by-objective captured the peak). Note: the A1 lab copy's manifest strings initially carried v1.0 wording — patched on disk 21 Oct with a metadata_note; the run itself verifiably used the A1 advantage (code line `adv = [x - mu]`).
- **21 Oct, threshold sweep (validation, standard ruler, certified 21³ sweep logic verbatim — `grpo_pair_sweep.py`):** always-SS 76.76 @ 100%. GRPO both (the pre-registered pair): best 76.85 @ 82.6%, cheapest ≥ SS 76.76 @ 80.7% — **matches SS accuracy, pays ~12 cost points more than the certified benchmark** (label ret + reward QA, 76.85 @ 70.8%). Composition analysis (same four-pair protocol as the certified sweep): **label-trained retrieval + GRPO answering = 76.94 @ 71.7% best, 76.76 @ 69.9% cheapest ≥ SS** — the cheapest SS-matching point measured, within selection noise of the benchmark (claim: parity, not a record). The pattern *retrieval learns best from labels; answering learns best from the reward* now holds for both reward-based methods. Cost convention note: training currency prices the SS path at C_SS = 929 (reward trainers' PATH); evaluation accounting prices it weak-first at 1009 (the certified PRICE family) — the gate used the former consistently on both sides, the sweep the latter, as certified.
- **Verdict for transfer:** GRPO reaches parity with the certified recipe on HotpotQA and is adopted as the MedAgentBench recipe (where labels and the grid do not exist), with one flagged transfer risk: the upstream (retrieval-type) stage learned less well from end-rewards than the answering stage.
- **21 Oct, HELD-OUT TEST READ #2 DECLARED (before execution, decided by Jonathan):** apply the frozen 21 Oct validation thresholds to the test split, certified readout protocol (full n = 1,481 + the 105-row AgentTTS slice). Points, frozen in advance: GRPO both (A1) — parity 0.95/0.55/0.65, peak 0.95/0.65/1.00; label ret + GRPO QA — peak 0.80/0.55/1.00, parity 0.80/0.55/0.55. No tuning at readout; the store pass (`grpo_test_store.py`) emits probabilities only and never touches outcomes.
- **21 Oct, HELD-OUT TEST RESULTS (read as declared):** always-SS 76.77 @ 100% (n = 1,481) · 78.10 (n = 105). **GRPO both:** 76.23 @ 80.5% (parity) · 76.37 @ 82.6% (peak). **Label ret + GRPO QA:** 75.62 @ 70.8% (parity) · 75.83 @ 73.0% (peak) — versus the certified SFT (label) + Reward test point 75.96 @ 71.6%: a −0.34 accuracy / −0.8 cost difference, within noise at n = 1,481 → **parity on runtime**. Val→test drop ≈ 1.1 pt, same pattern as the certified pair (76.85 → 75.96). **AgentTTS slice (n = 105): every GRPO point scores 78.10 — equal to all our certified methods — at 65.6–81.0% of SS cost, vs AgentTTS (reproduced) 74.6 @ ~101%; the cheapest (65.6%) is the lowest cost at that accuracy measured on the slice.** FINAL VERDICT: GRPO ≈ SFT (label) + Reward on the held-out test; adopted for MedAgentBench with the upstream-stage flag.
- **21 Oct, same-instances comparison vs the published method:** their published (scaled, 41-call) method's stored fused answers (`cluster_72b/rep40.jsonl`, identified by reproducing the certified **74.60 exactly** on the 500 under the standard ruler; the paper's own printed figure is 0.74) score **65.71 on the same 105 instances** our routers are compared on. Like-for-like verdict: our routed 78.10 at 69–70% of SS cost vs their 65.71 at ≈101% — +12.4 points at ~2/3 the compute, identical questions, identical ruler (gap > 2 SE at n = 105). Terminology (21 Oct): the 65.71 is labeled **AgentTTS (reproduced)** — our verified reproduction of their published method; the paper itself publishes **0.74** (their Table 1) — the only figure printed in the paper; 74.6 is OUR certified reproduction (byte-faithful re-run, scored with the standard ruler), so "published" now refers only to the 0.74, and both 74.6 and 65.71 carry the "(reproduced)" label. METRIC: although the Table-1 column is headed "EM", the author (Faii) confirmed — 11 Aug 2026, reconfirmed to Jonathan 21 Oct 2026 — that their scoring is NOT exact match but a lenient contains-the-gold check, the rule our standard ruler implements (strict EM scores 0.0 on their outputs). So 0.74 and 74.6 are the SAME metric on two different runs: theirs, and our reproduction — the 0.6-pt difference is run-to-run sampling variance (gen temp 0.9 × 40 samples), not scoring. The earlier cross-set comparison (78.10 vs their reproduced 74.6-on-500) understated the difference: the 105 subset is harder for their pipeline (74.6 → 65.71) and easier for ours. Their fixed-path cells on the 105, for reference: WW 46.67 · WS 48.57 · SW 57.14 · SS 66.67 (note: WW/SW all-500 rescores differ from slide 11's recorded ladder — provenance of those two slide-11 cells to be checked).
- **21 Oct, size-matched check (row 3):** subset view of the same 21 Oct test read (seed-20261015 random 500 from the held-out test; no new thresholds, no new exposure). Label ret + GRPO QA parity: **75.20 @ 73.5%** vs 75.62 @ 70.8% full-test — within 0.42 pts, the certified agreement band (reference pair moved +0.04). The n = 105 headline is not a sample-size artifact.

---
*Prepared 20 Oct 2026 from: feasibility analysis (`grpo_feasibility_analysis.py` v1.0), smoke test (`smoke_test_replay.py` v1.0 + two live reruns), reward manifest (`reward_train_ret/manifest.json`), grid manifest (`full_run_p100/run_manifest.json`). Supersedes nothing until approved; on approval, deck slides 69/70/73 are amended to match.*

- **21 Oct 23:30, PRE-MEDAGENTBENCH OVERNIGHT RESULTS (three runs, launched 17:48, read from `grpo_overnight_launch.log`; all trainer v1.2, bar 0.6892; the quoted number is `final_fullval.val_meanR_delivered` — best checkpoint reloaded, greedy delivered R′ on full validation):**
  - **Second seed (23), G=8, warm start: 0.6928** (lenient 75.05, cost 48.2% of C_SS). Seed-17 ↔ seed-23 spread = 0.6908 ↔ 0.6928 ≈ **±0.002 — adopted as the run-to-run noise figure.** Both seeds clear the bar by less than that spread → the parity conclusion is seed-robust and remains "parity within noise," not a beat.
  - **From-scratch with guards, G=8, seed 17: 0.6795** (lenient 74.14) — **GAP FOUND.** Fresh adapters (param-count guard 4,358,144 confirmed at launch) climb 0.5317 → 0.6795: the GRPO mechanism lifts off without any warm start (the 11 Oct failures do not recur under the guards), but in the same 3-epoch budget it lands **0.010 below the bar**; the warm start is worth ~1 point. Epoch curve still rising at stop (0.6743 → 0.6763 → 0.6777). Directly relevant to MedAgentBench, where no labels exist and therefore no warm start: mitigations to evaluate = a longer schedule, and the free CPU threshold sweep of the from-scratch pair (its validation score stores are on disk) to test whether runtime operating points still reach SS parity.
  - **G = 4, warm start, seed 17: 0.6903** (lenient 74.86) — indistinguishable from G=8's 0.6908 (gap 0.0005 ≈ 1/4 of the seed noise). **MedAgentBench live-training budget halves: ≈3,600 → ≈1,800 pipeline executions.** G=4 adopted as the MedAgentBench default, G=8 the fallback.
  - Checklist state: experiments #1 (sparse sweep), #2 (seed) and #4 (G=4) PASSED; #3 (from-scratch) answered with a quantified gap and named mitigations. Slide "Pre-MedAgentBench Checks" updated 21 Oct.

- **21 Oct 23:44, overnight-pair threshold sweep (validation only, certified sweep logic verbatim — `grpo_overnight_pair_sweep.py`; reference row reproduced the registered pair's 76.85 @ 82.6% / 76.76 @ 80.7% exactly before the new rows were read):**
  - **From-scratch — runtime gap CONFIRMED:** its only accuracy-parity point is the degenerate all-strong policy (t = 1.00/·/·, 108.6% = the weak-first SS price); no genuine routing point matches SS while saving cost. Together with the 0.010 objective gap: the warm start matters at runtime, and the longer schedule is the primary MedAgentBench mitigation.
  - **Seed-23 and G=4 — both lock SS parity at 70.1%** (t = 0.90/0.55/0.65 and 0.85/0.55/0.65), vs the registered run's 80.7%: the answering thresholds are identical across all three warm-started runs (0.55/0.65), the retrieval threshold varies 0.85–0.95. Reading: GRPO's cheapest SS-parity cost ranges 70.1–80.7% across seeds/G — runtime parity is robust, the registered seed drew the high-cost end. **Discipline note:** the registered run remains the quoted result; selecting the cheaper seed after reading validation would be post-hoc seed selection, and no new held-out read is declared on these pairs.

- **21 Oct 23:58, REWARD-FUNCTION DECISIONS for MedAgentBench (decided by Jonathan):**
  1. **B replaced by C_SS in the registered function** — the budget is now *defined* as the always-strong cost, not a side condition set equal to it: R = Q − λ·(C/C_SS) − max(0, C/C_SS − 1) − λt·Σ max(0, τ − cᵢ). All HotpotQA results are unchanged (the hinge was provably 0 under B = C_SS); MedAgentBench inherits the rule with its own measured C_SS, so no new budget constant needs justification.
  2. **Risk activation is decided per DATASET, before training**, from the Q1/Q2/Q3 rubric's τ spread (τ = (15 − ΣQ)/12, floor 0.10, cap 0.95, scored pre-execution): spread collapsed to the floor → term declared dormant (HotpotQA); spread wide → per-class machinery declared active (MedAgentBench). One registered function everywhere; the HotpotQA certifications are certifications of the same function with the term provably ≈ 0.
  3. **Campaign 1 design — one training run, two declared readout configurations:** training uses the validated recipe (risk term out of the gradient — two recorded reasons: (a) cᵢ is the router's own confidence, gameable if rewarded; (b) under the A1 mean-baseline advantage a question-constant penalty cancels out of the advantage, and the surviving per-rollout variation rewards conformity with the current policy, suppressing exploration on exactly the high-risk instances). The risk factor acts at the readout layer: **without** = uniform θ (risk-blind reference, the HotpotQA protocol) vs **with** = per-risk-class θ (stricter confidence bar before the cheap path on high-risk instances). Declared per-class reporting: weak-routing rate and failure rate on high-risk instances, and the cost premium of the risk factor. Both configurations read from the same run, so any difference is attributable to the risk term alone.
  4. **Gradient-level risk term = conditional campaign 2**, only if per-class θ fails the high-risk class's accuracy bar, with the §10.6 Goodhart guards plus a design answer to the advantage-cancellation problem.

- **24 Oct, TRAINER v1.3 (declared code change, same pattern as v1.2's --seed):** `--epochs` flag added, default 3 unchanged — every previous command reproduces identically. Edits (4 lines): new `ap.add_argument("--epochs", ...)`, loop reads `a.epochs`, manifest records `a.epochs`, version string bumped. Backup kept (`grpo_trainer_v12_backup.py`); `py_compile` clean. Applied and verified by Jonathan 23 Oct ~23:39.

- **24 Oct, DECLARED EXPERIMENT FAMILY — the fresh-adapter ladder (decided by Jonathan 23–24 Oct):**
  **Naming.** Two GRPO variants now exist and are named descriptively: **"GRPO(Reward) — fresh adapter"** (no labels anywhere: adapter initialized new, trained by reward only) and **"GRPO(Reward) — continued from SFT (label)"** (the previously quoted 76.23 @ 80.5%, whose starting point was the label-trained adapter). The label-free claim is carried ONLY by the fresh variant; the continued run cannot support it.
  **Run F6 — fresh adapter, extended schedule (headline for the label-free claim).** Identical to the 21 Oct from-scratch run — same trainer path, seed 17, G=8, same rows file and bar — with ONE declared change: `--epochs 6` (motivated by the still-rising epoch curve 0.6743 → 0.6763 → 0.6777 and the sweep's no-parity finding). Command (validated): `/mnt/hdd/jonathan/slr-env/bin/python3 grpo_trainer.py --baseline 0.6892 --from-scratch --epochs 6 --outdir /mnt/hdd/jonathan/runs/config_b/grpo_ret_qa_a1_fromscratch_ep6`. **Success criterion, declared before launch:** a validation operating point at always-strong accuracy below always-strong cost (certified sweep). Reached → promoted, one declared held-out read; missed → registered result is the best validation frontier, reported without further tuning. No mid-run peeking.
  **Run F6g — fresh adapter + guidance ("GRPO + 3 insights", decided by Jonathan 24 Oct).** The three insights: (1) begin with the weak model; (2) escalate to strong only when weak confidence is low; (3) when even the strong model is unlikely to succeed, prefer weak (save cost). Where each enters the system: (1)–(2) are already the architecture (weak-first scaffold; the cost term makes selective escalation reward-optimal); (3) is an emergent property of the A1 mean-baseline advantage (on both-fail instances the quality edge vanishes and the cost term pushes toward weak). **Implementation registered at Level A — prompt-level guidance only:** the three insights stated in the router prompt (the one text that is ours); reward, trainer, data and schedule identical to F6. The run stays label-free; the claim carries the qualifier "prompt-guided." Exact guidance wording to be validated by Jonathan line-by-line before launch (draft on record 24 Oct). **Level B (reward-shaping terms) is reserve only,** triggered if Level A improves on F6 but misses the success criterion; its terms and weights would be declared in advance with a Goodhart analysis (cᵢ gameability, advantage cancellation) attached. **Implementation prerequisite (to verify before F6g is prepared):** whether the router prompt text lives in the rows file (`ret_labels.jsonl` — then F6g needs a regenerated rows file, new sha recorded) or is assembled by the trainer (then a prompt-template argument); either way the guidance text is registered verbatim first.
  **Comparison protocol (validation only; held-out test only for a promoted run):** columns = continued (3 ep) · fresh (3 ep, exists) · fresh (6 ep, F6) · fresh + guidance (F6g) — plus continued (6 ep) ONLY IF the registered continued run's `curve.jsonl` shows it still rising at stop (decision rule declared; if flat, its 3-epoch result stands as converged). Read-outs per column: (a) objective trajectory; (b) certified 21³ sweep — best point and cheapest ≥ SS point; (c) policy comparison via mean routing probabilities (`mean_ret_pW`) — same policy by different paths (warm start = acceleration) vs different policies (initialization shapes what is learned).
  **Emergence diagnostic (declared):** on existing run logs, test whether insight 3 is in fact emergent — does routing-to-weak probability rise over training on instances where both paths fail? Evidence for "the three routing principles emerge from reward alone," reported beside F6g whatever it shows.
  **Standing design rule (for MedAgentBench campaign 1):** guidance enters through ARCHITECTURE and PROMPT, never through the reward — consistent with the §11 (21 Oct) gradient-exclusion reasons and with the SFT lesson that the wins came from structure (split Ret/QA routers, input view), not from objective shaping. The one hand-coded rule, the τ ≥ 0.8 hard gate, remains an inference-time safety constraint, not a training signal.

- **24 Oct, INSIGHT-3 EMERGENCE DIAGNOSTIC EXECUTED (declared same day; read-only, validation split, certified grid + final per-instance routing probabilities; script `insight3_emergence_check.py`, run by Jonathan):** classes from the grid — weak-sufficient 580 / strong-necessary 305 / hopeless (all four paths fail) 205 / mixed 20. Mean retrieval P(weak) orders weak-sufficient > hopeless > strong-necessary in ALL FOUR runs (registered 0.77/0.55/0.41 · seed-23 0.74/0.50/0.37 · G=4 0.72/0.51/0.38 · fresh-3ep 0.67/0.54/0.43). VERDICT: insight 3 ("keep weak when even strong fails") is EMERGENT — hopeless instances carry +0.13–0.14 more weak-probability than strong-necessary ones without any rule encoding it — but PARTIAL: hopeless (≈0.52) does not reach weak-sufficient levels (≈0.75), i.e., the router only half-identifies hopelessness from its input view. Implications recorded: (a) the F6g prompt-guidance experiment now has a measured baseline to sharpen, not a hypothesis; (b) the fresh adapter shows the same policy structure with a compressed spread (0.23 vs ~0.36 sufficient-vs-necessary) — independent support for the schedule-not-capability reading that F6 tests. Limitation: cross-sectional (final policy), since per-checkpoint probabilities are not stored.

- **25 Oct, RUN F6 OUTCOME (fresh adapter, 6 epochs — read as declared, no further tuning):** final objective **0.6830** vs bar 0.6892 (3-epoch fresh: 0.6795; warm runs: 0.6908–0.6928). Doubling the schedule closed ~⅓ of the gap, then PLATEAUED (epoch-5 evals 0.680–0.681). **Success criterion NOT met:** the certified sweep (reference row reproduced exactly: 76.85 @ 82.6% / 76.76 @ 80.7%) finds NO operating point at always-strong accuracy below always-strong cost — only the degenerate all-strong policy (76.76 @ 108.6%). Registered result for the label-free recipe on HotpotQA: **greedy 75.68 @ 60.8% of C_SS** (−1.1 accuracy at −39% cost vs always-strong), with threshold routing unable to reach parity. **Mechanism finding:** fresh converged to a DIFFERENT policy than warm, not a worse copy — strong-leaning (mean ret P(weak) 0.460 vs warm ~0.62), higher raw accuracy (75.68 vs ≤75.05), higher cost; and its confidence signals discriminate too weakly for thresholds to exploit (consistent with the 24 Oct emergence diagnostic's compressed spread). Initialization shapes WHICH policy GRPO finds, not just convergence speed. **Consequences:** (a) schedule alone is ruled out as the fresh-gap mitigation; (b) F6g (fresh + the three insights in the router prompt) is now the primary remaining lever on HotpotQA; (c) MedAgentBench expectations calibrated: fresh GRPO there gets graded Q + the feasibility gate + (pending F6g) prompt guidance from the start; the comparison goal remains cost savings at the accuracy the environment supports, judged against our own anchors.

- **25 Oct ~09:12, RUN F6g LAUNCHED (fresh adapter + GRPO(Reward) + the three routing principles in the router prompt):** trainer v1.4 (declared change, v1.3 pattern: `--prompts {standard,guided}` flag, default standard — every previous command byte-identical; stock drift check unchanged and still unconditional; guided path adds its own self-check subprocess and activates the guidance in memory only — the stock `router_prompts.py` FILE is untouched). New module `router_prompts_guided.py` (self-check: guided template == stock template + " " + GUIDANCE, byte-exact). **Registered guidance text (approved and applied by Jonathan, verbatim):** "Routing principles: (1) Begin with the weak model first. (2) Escalate to the strong model only when the weak output is unlikely to be correct. (3) If even the strong model would be unlikely to answer correctly, keep the weak choice - escalation that cannot fix the answer only adds cost." Context recorded: the STOCK system prompt already states principles 1–2 in its own wording ("runs the weak model first and escalates only when needed… cheapest option that still lets the pipeline answer correctly"), so the appended block restates 1–2 and adds 3; the full block is the single delta vs F6 (same seed 17, same 6 epochs, same data, same reward). Jonathan's framing: the three insights are the ROUTER TRAINING PRINCIPLE — all three stated first; additions, if any, come as new declared versions of the block. **Aborted first variant (for the record):** a sentence-3-only version ran for ~2 minutes before being killed and replaced; its starting eval was itself informative — the one sentence moved the UNTRAINED router's behavior from F6's start (0.5317, P(weak) 0.598, cost 267) to 0.5139, P(weak) 0.829, cost 95.6 — direct evidence that the prompt steers this router strongly before any training. No training signal from the aborted run was used anywhere. **Success criterion: same as F6** (a validation operating point at always-strong accuracy below always-strong cost, certified sweep; promotion → one declared held-out read). Output: `runs/config_b/grpo_ret_qa_a1_fresh_ep6_guided/`.

- **25 Oct, RUN F6g OUTCOME + FRONTIER READOUT (read as declared; reference row reproduced 76.85 @ 82.6% / 76.76 @ 80.7% before new rows):** F6g final objective **0.6843** vs F6's 0.6830 (+0.0013, within the ±0.002 seed-noise figure). The sweep finds F6g's cheapest ≥ SS point at **76.76 @ 99.1%** — the declared promotion criterion is met AT THE MARGIN (99.1% < 100%), where F6 has no such point at all. **DECISION (Jonathan): held-out read HELD — recorded, not promoted** (savings ≈ 0 is immaterial; future criteria will carry a materiality margin, declared here for the record). **Frontier comparison (cost caps 50–100%):** F6 beats F6g at every cap 70–90% (76.22 @ 68.7 · 76.40 @ 76.0 · 76.58 @ 85.6 vs 75.77 · 75.95 · 76.31) — the three-principles guidance did NOT improve the label-free router; it flattened the mid-frontier and bought only the marginal parity point. **Best label-free result on HotpotQA = F6 (reward alone): swept 76.22 @ 68.7%, greedy 75.68 @ 60.8% (validation).** **Mechanism (the week's sharpest finding):** every fresh-adapter frontier point pins the ANSWERING thresholds at 1.00 — the sweep discards answering confidence entirely and routes on retrieval confidence alone; the label warm start is what renders answering confidence usable (its thresholds 0.55–0.65). Combined with the parity gap (99.1% label-free vs 80.7% label-initialized): labels buy DISCRIMINATION, not accuracy — localized to the answering stage. **Class means (emergence recheck):** guidance raised P(weak) most on weak-sufficient instances (+0.08) and left the hopeless-vs-necessary gap unchanged (0.09) — the explicitly added principle 3 moved least; it was already emergent. **Consequences:** (a) guidance via prompt is ruled out as the fresh-gap closer, alongside schedule — the remaining lever is the graded training signal (MedAgentBench graded-Q design); (b) the no-principles stripped-prompt variant is recorded as a declared ablation candidate (never run; the stock prompt states principles 1–2); (c) F6 is the label-free recipe of record for MedAgentBench.

- **25 Oct 13:26, RUN LAUNCHED — fresh adapter + OBJECTIVE-ONLY prompt (decided by Jonathan; completes the prompt-content ladder):** trainer v1.5 (v1.4 + `objective` choice on `--prompts`, defaults untouched; same insertion pattern, py_compile clean). New module `router_prompts_objective.py` (self-check asserts the format fields AND that no procedural wording survives: no "weak model first", no "escalat-", no cheap/expensive descriptors). **Registered system prompt (approved verbatim):** "You route a question-answering pipeline. Each stage runs either {weak_name} or {strong_name}. Your objective: the pipeline should answer correctly while spending as little compute as possible - correctness first, cost second. Based on the information shown below, choose one option." Design: the prompt states ONLY the reward's active terms in words — "answer correctly" = Q(tokenF1), "as little compute as possible" = −λ·C/C_SS, "correctness first, cost second" = the 10:1 weighting (λ=0.10); the hinge (provably 0 on HotpotQA) and the risk term (dormant) are rightly absent; stage instructions untouched (they define the options — the task, not advice). Validated against the registered reward function by Jonathan 13:25 (no change to the function). **Prompt-content ladder this completes:** objective only → stock (objective + principle 1, per Jonathan's 13:09 relabeling: the stock prompt states principle 1, NOT principle 2 — principle 2's content is the confidence decision rule, which the stock prompt never states; slide labels to be corrected accordingly) → all three principles. Same seed 17, same 6 epochs, one variable vs the stock run. Output: `runs/config_b/grpo_ret_qa_a1_fresh_ep6_objective/`. **Declared prediction: objective-only ≈ stock within seed noise (±0.002)** — the cascade framing is decoration; structure and reward carry everything. Secondary readout: the step-0 eval completes the prompt-steering triptych at initialization (stock 0.5317/pW 0.598 · all-three 0.5178/pW 0.833 · objective-only = ?).

## §12 — Two-insights run registered and launched (25 Oct 2026, 22:36)
- Recipe: fresh adapter GRPO(Reward), prompt = "two insights stated in the router prompt" (Option 2).
- Prompt (registered, byte-exact in router_prompts_twoinsights.py; self-check requires both principle sentences + objective phrase, bans all principle-3 wording): "You route a question-answering pipeline. Each stage runs either {weak_name} or {strong_name}. Your objective: the pipeline should answer correctly while spending as little compute as possible - correctness first, cost second. Routing principles: (1) Begin with the weak model first. (2) Escalate to the strong model only when the weak output is unlikely to be correct. Based on the information shown below, choose one option."
- Trainer: v1.6 (v1.5 + twoinsights choice; default standard unchanged; cloned activation block, diff validated by Jonathan line-by-line). Launch identical to the objective run except --prompts and paths: --baseline 0.6892 --from-scratch --epochs 6, seed 17, G=8, lr 1e-5, lambda 0.10, beta 0.03. PID 614235, outdir runs/config_b/grpo_ret_qa_a1_fresh_ep6_twoinsights.
- Startup verified: drift check OK; twoinsights ACTIVE banner shows full registered template; trainable-param guard matches (4,358,144).
- DECLARED PREDICTION (before result): objective ≈ the champion (reward-function prompt, 0.6862) within ±0.002 — i.e., stating principles 1–2 on top of the stated goal changes nothing. If it beats the champion, minimal stated guidance helps and slide 97's conditional column-swap triggers.
- §11 prediction OUTCOME (logged): the objective-run prediction ("≈ stock within ±0.002") MISSED — actual 0.6862 vs F6 0.6830 (+0.0032), and better on the swept frontier at every cap ≤80%. Champion status assigned to the reward-function prompt (25 Oct sweep).
- Oracle (Config B, validation n=1,110, slide-16 convention, computed 25 Oct): 81.53 @ 22.7% of SS cost.

## §13 — Two-insights run OUTCOME (26 Oct 2026, 08:16)
- Final: objective 0.6829 · greedy 73.78 @ 47.3% (439.2 units) · P(weak) 0.609. Init eval: 0.5234 / 54.86 / 23.2% / pW 0.639.
- DECLARED PREDICTION MISSED (second miss, informative direction): predicted ≈ champion (0.6862) within ±0.002; actual −0.0033 BELOW. Adding principles 1–2 to the objective prompt subtracted ≈ what the objective wording had gained over the SFT router prompt.
- Sweep (21³, validation n=1,110): frontier ≤50/60/70/80/90% = 73.87 / 74.59 / 75.50 / 76.13 / 76.31 — below the champion at EVERY cap. Cheapest ≥SS only at 108.4% (above budget) → no operating point.
- Slide-97 conditional RESOLVED: two insights (0.6829) does not beat three insights (0.6843) → no column swap.
- LADDER COMPLETE (4 prompts, one variable per rung): reward-function-only 0.6862 > three insights 0.6843 ≈ SFT router prompt 0.6830 ≈ two insights 0.6829. Conclusion: stating principles never helps the fresh-adapter router; the reward's goal in words is the champion prompt. Champion confirmed by elimination.
- NOTE (new observation): first interior answering threshold in any fresh run — θ(QA|strong) 0.60–0.65 at the two-insights run's best points, touching 76.85 (> SS) but only at >100% cost. Hint of answering discrimination, not operationally usable; flagged for MedAgentBench design.

## §14 — Ladder interpretation adopted (26 Oct 2026, Jonathan's formulation)
- The router decides better because it KNOWS ITS OBJECTIVE, not because it is given our insights. The reward exists in the training code but reaches the router only as a slow statistical signal; stating it in the prompt gives the goal in language from the first decision (and at inference, the prompt is the only place that knowledge can live). The insights are conclusions the reward teaches on its own; stating them is redundant and measurably slightly harmful.
- Supporting evidence — initialization evals (before any training step): goal stated 0.5383 (best) > SFT router prompt 0.5317 > two insights 0.5234 > three insights 0.5178 (worst); final ranking mirrors the starting one.
- Adopted as the MedAgentBench router-prompt design rule: state the task and the reward's goal in words; state no routing principles.
- Remaining link (optional): the bare-prompt ablation (no goal, no principles) would directly demonstrate the goal statement's value; declared, unscheduled.

## 28 Oct — HELD-OUT TEST READ #3: THE LABEL-FREE CHAMPION (corrected read; complete)
- DECLARED: score the champion (fresh adapter, reward router prompt, grpo_ret_qa_a1_fresh_ep6_objective, BEST adapters — v1.5 reload-best verified in code) on the test split; ONE readout at two points fixed in advance: greedy 0.50/0.50/0.50 and the <=70%-cap point frozen from the validation sweep 28 Oct, t = 0.80/0.05/0.05 (val 76.31 @ 69.4% evaluation accounting; greedy val 74.68 @ 52.3% evaluation / 49.2% trainer currency — the certified two-currency note applies). NOTE: the champion's frozen answering thresholds (0.05/0.05) route TOWARD weak answering — opposite to F6/F6g's pinned-at-1.00 pattern; the reward-function prompt changed which signal the sweep exploits.
- DEFECT FOUND AND CORRECTED (process record): the first store pass (12:18) inherited the STANDARD system prompt (grpo_test_store.py imports router_prompts; the objective variant requires router_prompts_objective.activate(), as trainer v1.5 calls it) — violating the store's declared inputs-byte-identical contract. Signature: mean retrieval pW 0.589 (trainer/val) vs 0.383 (bad store); outcomes seen in the defective readout (76.16 @ 76.4 / 76.70 @ 99.2) are QUARANTINED (test_scores/quarantine_prompt_mismatch_28oct/) and not reportable. Corrective action: activate() added (trainer parity, ACTIVE banner reproduced) + an ACCEPTANCE GATE: the store must reproduce the trainer's own val scores before touching test. Gate v1 (mean<0.005, max<0.02) failed marginally; a 100-row diagnostic showed bias +0.0005, mean|d| 0.0045, max 0.028, ZERO decision flips at 0.50 and 0.80 — unbiased fp16 reload noise. Gate revised (declared before rerun): decision-flips = 0 at both frozen thresholds (binding) + mean|d| < 0.01, max|d| < 0.05. Gate PASSED (0 flips); nothing tuned on test at any point.
- RESULT (read as declared, n=1,481 / n=105 slice): greedy 74.21 @ 54.2% | 77.14 @ 49.4%. Cap point 75.89 @ 69.7% | 78.10 @ 64.4%. References: always-SS 76.77 @ 100% | 78.10. PREDICTIONS HELD (greedy predicted 73.4-74.0 @ ~52%; cap 75.0-75.5 @ ~69-71%; both within ~0.4 pt). Val->test: accuracy -0.47/-0.42 (gentler than the certified 1.1-pt pattern), COST STABLE (52.3->54.2, 69.4->69.7) — the corrected pipeline reproduces the certified pairs' stability signature.
- SLICE NOTE: the cap point's 78.10 @ 64.4% is ceiling accuracy at the LOWEST cost yet measured on the n=105 slice (previous cheapest 65.6%, label-initialized).
- RELABEL CONFIRMED the same day: grpo_ret_qa_a1 (21 Oct, 76.23 @ 80.5%) manifest carries a warm_start object (trainer v1.1) -> it is SFT(Label) + GRPO(Reward) under the 24-Oct naming rule; slides 101/105/106/108 to be prefixed accordingly (92 already correct; slide 108's 84.1% is the router-cost-INCLUSIVE accounting of the same 80.5% point, not a discrepancy).
- Bootstrap (declared duels, to run): B=1,000, seed 20261015, per point vs always-SS on accuracy and on cost.
- 28 Oct, BOOTSTRAP (B=1,000, seed 20261015, declared duels): greedy cheaper than SS 1000/1000; cap point cheaper than SS 1000/1000; greedy acc >= SS 0/1000; cap acc >= SS 10/1000. VERDICT: cost savings certain at both points; the accuracy deficits (-2.56 greedy, -0.88 cap) are statistically real. READ #3 CLOSED.
- **9 Nov 2026 11:15 — dev[0:500] CONTROL UNDER THE CONFIG-B POOL (cluster job 355776 `rep40_0_500_cb`, completed 8 Nov 08:30, 2 h 40; `rep40_dev0_500_configb/rep40.jsonl`, 500 rows idx 0–499; scored with the standard ruler `lenient_match_agenttts.LEN` against `tts_test.json` `answers`):** **78.80**. The questions-vs-pool question is settled: same 500 questions as the 21 Oct 74.6, pool changed from their pipeline's (first 30 + golds, shuffled) to the lab Config-B store (first 110 + golds, no shuffle; `rep40_store_from_config_b.py`) → **+4.2 points**; same Config-B pool, question slice dev[0:500] → dev[500:1000] (5 Nov 76.8) → −2.0. Pool construction is the larger effect. CONSEQUENCES: (i) the HotpotQA board references (76.8 on the held-out 1,481; 76.8 on dev[500:1000]) were already measured under the Config-B pool and remain like-for-like with every router row; (ii) 74.6 is "AgentTTS (reproduced), their pool" and is never placed beside a Config-B router number; 78.8 / 76.8 / 76.8 are "AgentTTS (reproduced), Config-B pool"; (iii) the 21 Oct like-for-like claim on the 105 (78.10 routed vs 65.71 AgentTTS, cluster pool) is WITHDRAWN as a comparison until restated with AgentTTS's Config-B-pool answers on the same 105 (replay from `rep40_dev0_500_configb/rep40.jsonl` — no new run needed; to be done and logged before the claim is used again).
- **9 Nov 2026 12:35 — THE 105-INSTANCE COMPARISON RESTATED UNDER THE CONFIG-B POOL (cluster, CPU replay, standard ruler):** the 105 = dev[0:500] ∩ the held-out 1,481 (`slr-test.txt`), recomputed by `_id`: **105** (matches). AgentTTS (reproduced, Config-B pool; `rep40_dev0_500_configb/rep40.jsonl`) on these 105: **72.38**. Our routed router on the same 105 (21 Oct, Config-B store): 78.10 at 69–70 % of always-strong cost. RESTATED GAP: **+5.7 points** (was +12.4 against the their-pool 65.71), AgentTTS at ≈ 101 % of always-strong cost. SIGNIFICANCE: unpaired SE ≈ √(0.781·0.219/105 + 0.724·0.276/105) ≈ 5.9 points → the gap is about 1 SE, NOT significant at n = 105; the defensible claim is "comparable accuracy (+5.7, within noise) at about two-thirds of the compute", not "+12.4". The their-pool file (`cluster_72b/rep40.jsonl`) was not found by the glob on the cluster; the 65.71 re-check is pending its location and does not affect the restatement. A paired test (McNemar on the 105) is the next step if the claim is to be sharpened.
- **11 Nov 2026 — SIZE-MATCHED SUBSET VIEW FOR THE FRESH CHAMPION (declared; no new exposure).** `grpo_fresh_random500_view.py`: reads the stored 21 Oct test probabilities of the GRPO(Reward) label-free champion and reports the two frozen points (greedy; cap ≤ 70 %) on the registered seed-20261015 random 500, exactly as the 21 Oct size-matched check did for the mixed pair. Purpose: fill the empty GRPO cells of the HotpotQA results table (deck slide 128, row 2). Expectation: within ~0.5 pt of the full-test 75.89 @ 69.7 % / 74.21 @ 54.2 %.
- **11 Nov 2026 14:52 — SIZE-MATCHED VIEW READ (lab, `grpo_fresh_random500_view.py` sha bddbcb08…; idx file = registered draw, MATCH).** Full 1,481 reproduced exactly (75.89 @ 69.7 %; greedy 74.21 @ 54.2 %; SS 76.77). **Random 500 (seed 20261015): SS 76.20; GRPO(Reward) label-free cap point 75.60 @ 72.5 %; greedy 73.80 @ 56.6 %** — within 0.3–0.4 pt of the full-test values. Deck slide 128 row 2 filled with the cap point (the table's convention).
- **11 Nov 2026 15:35 — F6g (THREE-INSIGHTS ROUTER) HELD-OUT READ: DECLARED (reverses the 25 Oct "held"; Jonathan, 15:25: "let's run experiments for empty cells").** Purpose: complete the HotpotQA ladder table (deck slide 128, insights column, rows 2–3) with test numbers instead of validation ones; the 25 Oct finding (guidance did not improve the label-free router) is not in question. Three scripts, DRAFT for Jonathan's line-by-line read: (1) `grpo_guided_sweep_freeze.py` (sha e8748afd…) = the certified `grpo_pair_sweep.py` with PAIRS → F6g's val scores + the ≤70 %-cap point (best val accuracy at cost ≤ 70 %, ties cheapest) FROZEN to `grpo_ret_qa_a1_fresh_ep6_guided/FROZEN_cap70.json` before any test read; consistency: must reproduce 25 Oct's 75.77 @ 67.6 % and 76.76 @ 99.1 %. (2) `grpo_guided_test_store.py` (sha 2fd00ef6…) = the reviewed 28 Oct fresh store with `router_prompts_guided.activate()` in place of the objective prompt, F6g's best adapters, gate against F6g's own `ret_val_scores.jsonl` (0 flips at 0.50/0.80, mean|d| < 0.01, max|d| < 0.05), outputs `test_scores/{ret,qa}_grpo_fresh_guided.jsonl`, one-run guard. (3) `grpo_guided_test_readout.py` (sha c2e7355a…) = `grpo_fresh_random500_view.py` reading the guided stores at two points fixed before the read — greedy and the frozen cap point — on the full 1,481 and the registered random 500, with the paired difference vs always-SS (SE); writes `readout_guided.json`, refuses a second read. Expectation (validation → test, from the champion's own −0.4 pt drift): cap point ≈ 75.3–75.8 at ≈ 68 %; greedy ≈ 74.8–75.2 at ≈ 57 %; below the reward-only champion at every point. Also queued today: Config A GRPO (Reward) fresh run (separate entry), 2Wiki SFT (label) + Reward.
- **11 Nov 2026 15:30 — F6g HELD-OUT READ (ONE DECLARED READ; complete).** Sweep/freeze reproduced 25 Oct exactly (cap ≤ 70 % 75.77 @ 67.6 %, cheapest ≥ SS 76.76 @ 99.1 %); frozen point **t = 0.65/0.05/0.05** (`FROZEN_cap70.json`, written before the store). Store gate: 25 rows, mean|d| 0.0064, max|d| 0.0232, 0 flips → passed. Readout (`readout_guided.json`): **full 1,481 — cap point 75.15 @ 68.3 % (vs SS 76.77: −1.62, SE 0.41); greedy 74.48 @ 61.7 % (−2.30, SE 0.47). Random 500 (seed 20261015; idx file MATCH) — cap point 74.60 @ 71.3 % (vs SS 76.20: −1.60, SE 0.69); greedy 74.20 @ 65.0 % (−2.00, SE 0.74).** Against the reward-only champion on the same 1,481 (75.89 @ 69.7 % cap; 74.21 @ 54.2 % greedy): the three-insights router is 0.74 pt lower at the same cost at the cap point and costs 7.5 pts more of budget at greedy for +0.27 — the 25 Oct validation ordering holds on test. Within the stated expectation (cap 75.3–75.8 predicted; 75.15 observed, slightly below). Deck slide 128: insights column now test numbers (rows 2–3), asterisk removed; validation figures retained in the footnote.
- **13 Nov 2026 14:55 — NOTE INHERITED FROM 2WIKI: GRPO v1.5 TRAINERS WROTE VAL DUMPS IN TRAIN MODE (LoRA dropout 0.05 active).** Found 12 Nov on 2Wiki (`grpo_trainer_v15_2w.py` / `_warm.py`, same `evaluate()` lineage as the HotpotQA trainer): `evaluate()` left the models in train mode, so `*_val_scores.jsonl` used for the Rule B sweep/lock are stochastic (2Wiki warm-SFT: mean|d| 0.012–0.014 vs an eval-mode re-dump, 12 flips of 400 at the lock thresholds; the fresh pair's best adapter 0.012 / 12 flips). The HotpotQA champion lock inherits this: its thresholds were swept on a train-mode dump. **No HotpotQA number changes** — every test read's store gate was computed in eval mode and passed (0 flips, mean|d| ≤ 0.002), and the locked thresholds were applied as locked. Consequence: the lock could be marginally suboptimal, never invalid. Both 2Wiki trainers are patched (`ret_model.eval(); qa_model.eval()` before the dump); the HotpotQA trainer is NOT patched retroactively (its runs are complete). Optional, not scheduled: eval-mode re-dump of the champion val scores + re-sweep as a sensitivity check (needs a HotpotQA copy of `twowiki_grpo_val_redump.py`); if the re-swept lock differs, report both, keep the registered one.

---

## 17 Dec 2026 — REGISTRATION (before launch): HotpotQA GRPO (Reward) retrained with cost by PRICE — one preliminary run

Decision (Jonathan, 17 Dec 13:25): "we don't need to run all seeds because we are doing premilinary until I get confirmation from
Professor Pan. But, we should run all below. 1. MedAgentBench 2. HotpotQA"; 13:28: "We should put HotpotQA into the lab waiting list".
Provisional until Prof. Pan confirms price per token as the cost measure.

- Routing level: stage-level (retrieval, answering; weak first; at most two executions per stage).
- Scoring in training: token F1 − max(0, route cost / always-strong cost − 1) − 0.10 × route cost / always-strong cost, cost by price.
- Scoring reported: validation only (1,110 questions): lenient accuracy and mean route cost. No held-out read in this run.

Files: trainer `trainers/grpo_trainer_v18_price.py` (sha d048e94661d8) = v1.7 (sha 0f45a36a740a) + four options `--price-ret-weak`,
`--price-ret-strong`, `--price-qa-weak`, `--price-qa-strong` (all four or none; none = v1.7; `--baseline` refused with price because
the 0.6892 bar is a reward with cost by model size). Queue script `grpo_price_queue_17Dec.sh` (sha 51b4f53f2b9a): waits for tmux
session `price` (MedAgentBench) to end and for 16 GB free GPU memory, smoke, checks the printed route costs, then the run.

Configuration (the only difference from the compared run — fresh adapter, 6 epochs, reward router prompt, seed 17, G 8, λ 0.10,
cost by model size — is the price): `--from-scratch --epochs 6 --prompts objective --lam 0.10 --G 8 --seed 17`, prices Fireworks'
size-based serverless rates: retrieval Qwen2.5-7B 0.20 / Qwen2.5-72B 0.90, answering Llama-3.2-3B 0.10 / Llama-3.1-70B 0.90 USD per
million tokens. Token counts per call are the stored fixed ones (77 / 814 retrieval, 3 / 115 answering, model-size units); each is
multiplied by (price / parameters) relative to the strong retrieval model: × 2.2857, × 1, × 2.6667, × 1.0286.

Route cost, % of always strong (computed 17 Dec from the stored constants): weak→weak 8.61 by size → 19.74 by price;
weak→strong answer 20.99 → 32.42; strong retrieval→weak answer 96.23 → 107.05; strong→strong 100.

Not confirmed by Jonathan at registration (asked 13:28, no explicit answer): (1) fixed stored token counts rather than measured
ones; (2) this configuration as the one to repeat; (3) seed 17; (4) validation only. Code not yet validated line by line by him.

Predictions: Q1 the smoke prints route costs 19.74 / 32.42 / 107.05 / 100 (the script stops otherwise). Q2 mean route cost by
price on validation is at most 100 % of always strong. Q3 the share of questions with retrieval escalated is lower than in the
compared run (escalated retrieval now costs more than always strong). Q4 lenient accuracy on validation is within 2 points of the
compared run's.

**17 Dec 2026 13:39–13:40 — CHECK (lab, no GPU), clean.** Trainer sha d048e94661d8 as registered; compiles; helper directory
`/mnt/hdd/jonathan/slr/stage-level-routing/lab_package` with all six helper modules; stored stage costs 77 / 814 / 3 / 115 / 3 / 115
as registered; MedAgentBench price runs still running (this run will wait); GPU 33.3 GB used / 12.1 GB free. Not launched.

**17 Dec 2026 13:40:54 — QUEUED (lab, tmux `hotpotprice`, lock /tmp/jonathan_hotpotprice_17Dec.lock, log
/mnt/hdd/jonathan/runs/config_b/hotpotprice_17Dec_run.log).** Launched by Jonathan; waiting for tmux session `price` (MedAgentBench
price runs) to end. The launch is recorded as his go and as confirmation of the four configuration points (fixed stored token
counts with Fireworks prices; fresh adapter, 6 epochs, reward router prompt, G 8, λ 0.10; seed 17; validation only, no bar).
He did not state that he had read the trainer changes and the queue script line by line.

**18 Dec 2026 10:15 — HOTPOTQA PRICE RUN OUTCOME (read from the log pasted by Jonathan; preliminary, one seed, validation only).**
17 Dec 17:05 MedAgentBench runs ended; 17:07 smoke OK with route costs 19.74 / 32.42 / 107.05 / 100; training 17:07–20:41, exit 0.
Validation (1,110): reward 0.6799, lenient accuracy 76.13 %, mean route cost 638.3 = 68.5 % of always strong by price, mean
probability of weak retrieval 0.4314. Compared run (cost by size in training), greedy on validation: 74.68 @ 49.2 % by size.
Q1 HIT. Q2 HIT (68.5 % ≤ 100 %). Q3 and Q4 not yet read: the retrieval-escalation share needs the per-question choices, and the
compared run's cost by price has not been computed. The mean probability of weak retrieval (0.43, against about 0.6 in earlier
runs) points to MORE escalated retrieval, i.e. against Q3.

**18 Dec 2026 10:50 — REGISTRATION (before the run): validation readout, read-only.** `grpo_price_val_readout_18Dec.py` reads the
saved validation scores and manifests of two finished trainings (fresh adapter, 6 epochs, reward router prompt, seed 17): the one
trained with the cost by FLOP (`grpo_ret_qa_a1_fresh_ep6_objective`) and the one trained with the cost by price
(`grpo_ret_qa_fresh_ep6_objective_price_s17`), and prints route shares and the mean route cost by FLOP and by price, without the
router's own cost, at the 0.5 threshold. No model, no GPU, no held-out data. Check inside: rebuilt mean cost = manifest.
Predictions: V1 FLOP-trained run: 74.68 % at about 49.2 % by FLOP (as recorded 28 Oct). V2 its cost by price is between 60 and
75 %. V3 price-trained run: 76.13 % at 68.5 % by price; its retrieval-escalation share is HIGHER than the FLOP-trained run's
(the mean probability of weak retrieval was 0.43), i.e. prediction Q3 of 17 Dec is expected to miss.

**18 Dec 2026 10:51 — VALIDATION READOUT v1.0 STOPPED BY ITS OWN CHECK; v1.1 registered.** First run (sha a5921f786961): for the
FLOP-trained run the rebuilt mean cost was 458.18 against the manifest's 457.5 (0.68 units = 0.07 % of always strong); nothing
printed for either run. Reading: about one validation question has a different retrieval choice in the saved scores than in the
trainer's final evaluation (one question = 0.73 units), consistent with the issue found 12 Nov (trainer v1.5 wrote the saved
scores with dropout active). v1.1 (sha 1961d91fc278): the check allows 1.0 unit and prints the difference; nothing else changed.

**18 Dec 2026 10:52 — VALIDATION READOUT v1.1: first run read, second stopped by the check; v1.2 registered (sha 0b169d764309).**
FLOP-trained run (difference +0.68 units): 74.68 %, routes weak retrieval → strong answer 64.1 %, strong retrieval → strong answer
35.9 %, no weak answers; cost without router 49.3 % by FLOP / 56.7 % by price. V1 HIT, V2 MISSED (56.7, below the predicted 60–75).
Price-trained run: rebuilt 636.58 against manifest 638.3 (−1.72 units = −0.18 %), above the 1.0 allowed. Claude's statement that
this run would show zero difference was WRONG. Cause, read in the code: evaluate() ends with ret_model.train(); qa_model.train(),
and the scores are saved after the final evaluate() call, so every trainer version (v1.5 to v1.8) saves them with dropout active.
v1.2: the check allows 3.0 units (0.32 % of always strong) and prints the difference; costs from this readout are good to about
0.3 points. To fix properly (not done): a trainer version that saves the scores in evaluation mode, or a re-scoring of the
validation questions with the saved adapters.

**18 Dec 2026 10:53 — VALIDATION READOUT v1.2 OUTCOME (sha 0b169d764309; read-only; 1,110 validation questions, seed 17, 0.5
threshold, cost WITHOUT router, % of always strong; good to about 0.3 points).**
- Trained with the cost by FLOP: 74.68 % | weak retrieval → strong answer 64.1 %, strong → strong 35.9 %, no weak answers |
  49.3 by FLOP / 56.7 by price (difference to manifest +0.68 units).
- Trained with the cost by price: 76.13 % | weak retrieval → strong answer 46.9 %, strong → strong 53.1 %, no weak answers |
  62.9 by FLOP / 68.3 by price (difference to manifest −1.72 units; manifest 68.5).
V1 HIT. V2 MISSED (56.7). V3 HIT: retrieval escalated 53.1 % against 35.9 %, so Q3 of 17 Dec MISSED. Reading: neither router uses
the weak answer, so the choice is between weak retrieval → strong answer and strong → strong; the saving from staying with weak
retrieval is 79.0 points of always strong by FLOP and 67.6 by price, so with the cost by price escalating retrieval is penalised
less and the router escalates more. The two runs are two operating points (more accuracy at more cost), not a better and a worse
router; neither dominates on either cost measure. In the format of 18 Dec: 74.68 / 76.13 @ 49.3 / 68.3 (validation, without
router, one seed). Not yet available: router cost; held-out test for the price-trained run.

**18 Dec 2026 10:58 — REGISTRATION (before the run): router cost on HotpotQA, read-only.** Jonathan, 10:54: "We should have
consistent cost. let's include router cost into HotpotQA now". `grpo_router_cost_18Dec.py` (sha 9cac8bad9562): counts the tokens
of the two router calls of every validation question (retrieval; answering on the retrieval choice taken) with the router's
tokenizer, prompts built by trainer v1.8's build_rows and router_prompts.assemble with the reward router prompt; routes from the
saved scores (0.5 threshold). No model, no GPU, no held-out data. Router cost in the units of the stored stage costs:
1.5 × tokens / 192 by FLOP (the stored costs are parameters × tokens / 192 − 2; checked: 72 × 2,176 / 192 − 2 = 814,
7 × 2,176 / 192 − 2 = 77, 70 × 320 / 192 − 2 = 115, 3 × 320 / 192 − 2 = 3; the router is counted without the "− 2"), and
× 5.3333 by price (0.10 / 1.5 against 0.90 / 72).
KNOWN LIMIT, stated before the run: the stage costs use AgentTTS's fixed token counts per call (about 2,176 retrieval, 320
answering) while the router's tokens are measured, so if the router's prompts are long its share will look large; the retrieval
prompt itself was measured at 11,520 tokens earlier (against 2,048 stated by AgentTTS). The token basis is still not decided.
Prediction: W1 the router reads between 1,000 and 4,000 tokens per question in total, adding 1 to 3.5 points by FLOP and 4.5 to
18 points by price.

**18 Dec 2026 10:57 — ROUTER COST ON HOTPOTQA, OUTCOME (sha 9cac8bad9562; read-only; 1,110 validation questions, seed 17).**
Mean tokens per router call: retrieval 363, answering after weak retrieval 376, after strong retrieval 397; longest call 3,103.
- Trained with the cost by FLOP: 74.68 % | router 745 tokens per question | FLOP 49.3 → 49.9 with router (+0.6) | price 56.7 →
  60.0 with router (+3.3).
- Trained with the cost by price: 76.13 % | router 752 tokens per question | FLOP 62.9 → 63.5 (+0.6) | price 68.3 → 71.6 (+3.4).
W1 MISSED: the router reads fewer tokens than predicted (about 750, not 1,000–4,000), so it adds less (0.6 by FLOP, 3.3–3.4 by
price). In the format of 18 Dec: 74.68 / 76.13 @ 49.9 / 71.6 (validation, with router, one seed). Limit unchanged: stage costs
on AgentTTS's fixed token counts, router tokens measured.

**18 Dec 2026 12:10 — CORRECTION: the HotpotQA costs reported today are in the TRAINING currency, not the evaluation accounting.**
Found while reading `grpo_test_readout.py` / `grpo_fresh_random500_view.py` to prepare the held-out reads. The trainer charges the
route "strong retrieval → strong answer" as always strong alone (929 units); the evaluation accounting used for every held-out
figure counts everything that ran under weak-first (route costs 80 / 195 / 894 / 1,009, so that route is 108.6 % of always strong).
Today's validation readouts (`grpo_price_val_readout_18Dec.py`, `grpo_router_cost_18Dec.py`) used the training currency:
49.3 / 62.9 by FLOP and 56.7 / 68.3 by price without router, 49.9 and 71.6 in the summary cell. These are NOT comparable with the
held-out figures (e.g. 74.21 @ 54.2 %) and understate the cost under the governing method (weak model first at every stage).
Derived from the measured route shares (not yet re-measured): FLOP-trained 52.4 → 53.0 with router by FLOP, 63.8 → 67.1 by price;
price-trained 67.5 → 68.1 by FLOP, 78.8 → 82.2 by price; summary cell 74.68 / 76.13 @ 53.0 / 82.2 in place of @ 49.9 / 71.6.
The price training itself (17 Dec) used the training currency, as every earlier HotpotQA training did.
Decisions (Jonathan, 12:08 "I agree"): step 1, read-only price and router cost on the held-out test for the recipes trained with
the FLOP cost; held-out test read of the price-trained GRPO (Reward) router; the 0.5 threshold for every row; the two
label-recipe price trainings decided after these numbers.

**18 Dec 2026 12:15 — REGISTRATION (before the run): training recipes on the held-out test, read-only (step 1).**
`recipes_heldout_cost_18Dec.py` (sha ecb66f353de5). Stored held-out scores (lab listing 12:09): ret/qa_label = SFT (label);
ret/qa_reward = SFT (label) + Reward; ret/qa_grpo_a1 = SFT(Label) + GRPO(Reward); ret/qa_grpo_fresh_objective = GRPO (Reward).
One fixed rule for every recipe: 0.5 threshold at both stages (Jonathan, 12:08). Output: accuracy @ FLOP cost / price, both with
router, % of always strong, evaluation accounting (everything that ran is counted). No model, no GPU.
HELD-OUT EXPOSURE, stated: for the first three recipes the 0.5 threshold is a new operating point on the held-out test (their
registered reads used thresholds chosen on validation). It is a fixed rule set before the run, not chosen from test results;
the registered figures (76.70 @ 89.9, 75.96 @ 71.6, 76.23 @ 80.5, 75.89 @ 69.7) remain the registered reads.
Checks inside: always strong 76.77; GRPO (Reward) at 0.5 = 74.21 @ 54.2; SFT(Label) + GRPO(Reward) at 0.95 / 0.55 / 0.65 = 76.23 @ 80.5.
Predictions: T1 GRPO (Reward), FLOP-trained: 74.21 @ about 54.8 with router by FLOP and 68 to 70 by price. T2 at 0.5 the three
label-started recipes cost less and score lower than at their registered thresholds. T3 the router adds 0.5 to 0.7 points by
FLOP and 3 to 4 by price for every recipe.

**18 Dec 2026 12:11 — TRAINING RECIPES ON THE HELD-OUT TEST, OUTCOME (sha ecb66f353de5; read-only; run by Jonathan, which
he was told is his acceptance of the 0.5 threshold as a new operating point for the first three recipes).** Checks reproduced:
always strong 76.77; GRPO (Reward) at 0.5 = 74.21 @ 54.2; SFT(Label) + GRPO(Reward) at 0.95 / 0.55 / 0.65 = 76.23 @ 80.5.
Router tokens per call: SFT router prompt 388 / 401 / 409; reward router prompt 379 / 392 / 400 (retrieval / answering after
weak / after strong retrieval). Held-out test (1,481), 0.5 threshold, accuracy @ FLOP cost / price, both with router:
- SFT (label): 69.89 @ 48.2 / 62.1 (without router 47.5 / 58.6) | routes WW 45.7, WS 13.2, SW 31.3, SS 9.9 %.
- SFT (label) + Reward: 74.34 @ 50.6 / 64.6 (49.9 / 61.1) | WW 22.3, WS 39.7, SW 13.1, SS 24.9.
- SFT(Label) + GRPO(Reward): 74.27 @ 50.7 / 64.8 (50.1 / 61.3) | WW 21.8, WS 40.2, SW 11.7, SS 26.2.
- GRPO (Reward), trained with the FLOP cost: 74.21 @ 54.8 / 68.9 (54.2 / 65.5) | WW 0, WS 62.1, SW 0, SS 37.9.
T1 HIT, T2 HIT, T3 HIT (router 0.6–0.7 by FLOP, 3.4–3.5 by price; 771–784 tokens per question).

**18 Dec 2026 12:20 — REGISTRATION (before the run): held-out test read of the GRPO (Reward) router trained with the price.**
Store `grpo_price_test_store.py` (sha a28d4c8df27b) = `grpo_fresh_test_store.py` (reviewed 28 Oct) with three changes: adapter
folder, output names, refuse-if-exists guard. GPU, about 5 minutes; writes probabilities only. Its gate (reproduce 25 of the
run's own saved validation scores: 0 decision flips at 0.50 / 0.80, mean difference < 0.01, max < 0.05) is unchanged; the saved
scores carry dropout noise (found today), so the gate may stop the run — then nothing is scored. Readout: the registered
`recipes_heldout_cost_18Dec.py`, 0.5 threshold, one read. Routing level: stage-level. Scoring in training: token F1 minus cost
by price (training currency). Scoring reported: lenient match, held-out test (1,481), evaluation accounting.
Predictions: U1 accuracy 75.0 to 75.8 (validation 76.13, usual drop 0.4 to 1.1). U2 FLOP cost with router 67 to 70, price with
router 81 to 84. U3 retrieval escalated on 51 to 56 % of the questions.

**18 Dec 2026 12:12 — HELD-OUT STORE STOPPED BY ITS GATE; nothing scored, held-out test untouched.** GATE over 25 validation rows:
mean|d| 0.00846, max|d| 0.02734 (both inside the limits), decision flips 1 (limit 0) → refused. As cautioned at registration:
the reference (the trainer's saved validation scores) was written with dropout active.
**GATE v2, declared before the rerun (store sha a629596a2d03):** the store repeats the trainer's final evaluation on all 1,110
validation questions in evaluation mode and must reproduce the manifest: mean probability of weak retrieval 0.4314 within 0.002,
mean route cost 638.3 (training currency, by price) within 1.5 units. The comparison with the saved scores is printed for
information only. Reason: the manifest values were computed in evaluation mode and are the noise-free reference; the 28 Oct gate
measured the store against a noisy copy. Precedent: the 28 Oct gate was itself revised and declared before its rerun. Other
changes: both routers loaded before the gate (the second load removed). No outcome is read by the store. Predictions U1–U3 unchanged.

**18 Dec 2026 12:18 — HELD-OUT STORE FOR THE PRICE-TRAINED ROUTER: DONE (sha a629596a2d03; run by Jonathan on his go).**
GATE v2 passed exactly: 1,110 validation questions, mean probability of weak retrieval 0.4314 (manifest 0.4314), mean route cost
638.3 (manifest 638.3). Against the saved scores, for information: mean|d| 0.00535, max|d| 0.06445, 9 decisions of 1,110 differ at
0.50 — the size of the dropout noise in the saved validation scores (0.8 %). Wrote test_scores/ret_ and
qa_grpo_fresh_objective_price_s17.jsonl (probabilities only; no outcome read). Readout pending.

**18 Dec 2026 12:19 — HELD-OUT TEST READ OF THE GRPO (Reward) ROUTER TRAINED WITH THE PRICE (one read; readout sha ecb66f353de5).**
Held-out test (1,481), 0.5 threshold: **75.89 @ 68.0 / 82.1** (accuracy @ FLOP cost / price, both with router; without router
67.4 / 78.6; router 0.6 / 3.4, 771 tokens) | routes: weak retrieval → strong answer 47.1 %, strong → strong 52.9 %, no weak answers.
Same table: trained with the FLOP cost 74.21 @ 54.8 / 68.9; always strong 76.77.
U1 MISSED by 0.09 (75.89 against 75.0–75.8; validation 76.13, drop 0.24). U2 HIT (68.0; 82.1). U3 HIT (52.9 %).
In the summary format: HotpotQA, RightRoute (GRPO (Reward)): 74.21 / 75.89 @ 54.8 / 82.1; always strong 76.77 / 76.77 @ 100 / 100.
Reading: trained with the price the router is 0.88 below always strong at 82.1 % of its price (68.0 % by FLOP); trained with the
FLOP cost it is 2.56 below at 68.9 % by price (54.8 % by FLOP). 75.89 is also the accuracy of the FLOP-trained router at its
validation-chosen threshold (75.89 @ 69.7 by FLOP without router): on HotpotQA training with the price acts like moving the
threshold toward more retrieval escalation. One seed. The derived validation correction of 12:10 (53.1 / 82.1) is consistent.

**18 Dec 2026 12:35 — REGISTRATION (before launch): price training for the two recipes that start from labels.**
Jonathan, 12:24: "Let's run experiments with price". Three trainings, one after the other, seed 17, queue script
`recipes_price_queue_18Dec.sh` (sha 08ab7cfe0715), tmux, validation only:
1. SFT (label) + Reward, retrieval router: `trainers/configb_reward_train_ret_price.py` (sha 2e85b7662f2f) = the trainer of
   15 Oct + price block, four required --price-* options, default output folder, refuse-if-finished guard, manifest fields.
2. SFT (label) + Reward, answering router: `trainers/configb_reward_train_qa_price.py` (sha e9c2bab71c2e), same changes.
3. SFT(Label) + GRPO(Reward): `trainers/grpo_trainer_v18_price.py` (sha d048e94661d8, unchanged), started from the SFT (label)
   routers: --epochs 3 --prompts standard --lam 0.10 --G 8 --seed 17. NOT confirmed against the 21 Oct run's manifest at
   registration: the check prints that manifest so the settings can be compared before launch.
Routing level: stage-level. Scoring in training: token F1 − 0.10 × route cost / always-strong cost, cost by price, training
currency (run 3 also has the over-budget term; runs 1 and 2 have none, as on 15 Oct, although escalated retrieval → weak answer
costs 107 % by price). Scoring reported: validation only; held-out reads follow, once per router, by registered scripts,
0.5 threshold. Prices: Fireworks rates, 0.20 / 0.90 retrieval, 0.10 / 0.90 answering. The check refuses if the lab copies of the
15 Oct trainers differ from the repository copies the price trainers were made from.
Predictions: P1 all three print route costs 19.74 / 32.42 / 107.05 / 100. P2 on the held-out test at 0.5, each price-trained
pair scores higher than its FLOP-trained pair (74.34, 74.27) and costs more by FLOP, as GRPO (Reward) did. P3 the three
price-trained reward recipes land within 1 point of each other in accuracy (GRPO (Reward): 75.89).

**18 Dec 2026 12:26 — CHECK (lab, no GPU), clean.** Three trainers as registered (2e85b7662f2f, e9c2bab71c2e, d048e94661d8). Lab
copies of the 15 Oct reward trainers = repository copies (ret d4c6251d339b, qa bea7cf3271e2). Both price trainers print route
costs 19.74 / 32.42 / 107.05 / 100 and factors 2.2857 / 1 / 2.6667 / 1.0286. Compared runs' manifests: reward_train_ret and
reward_train_qa — warm start from the SFT (label) routers, lr 1e-5, 3 epochs, seed 17, λ 0.10 (β 0.03), c_ss 929;
grpo_ret_qa_a1 — trainer v1.1, warm start from both SFT (label) routers, lr 1e-5, 3 epochs, seed 17, λ 0.10, β 0.03, G 8,
kill baseline 0.6892; no prompt field (v1.1 predates the prompt option: the SFT router prompt). The registered settings of run 3
match. Stated differences of run 3 from the 21 Oct run besides the price: trainer v1.8 in place of v1.1 (options added since, defaults
unchanged), and no kill baseline (0.6892 is a FLOP-cost reward). GPU 19.5 GB used / 26.0 GB free. Not launched.

**18 Dec 2026 12:29:13 — THE THREE PRICE TRAININGS LAUNCHED (lab, tmux `recipesprice`, lock /tmp/jonathan_recipesprice_18Dec.lock,
log /mnt/hdd/jonathan/runs/config_b/recipesprice_18Dec_run.log).** Launched by Jonathan (his go); hashes as registered; 12:29
SFT (label) + Reward, retrieval router: training start. He did not state a line-by-line read of the two trainer diffs and the
queue script.

**18 Dec 2026 12:40 — REGISTRATION (before the runs): held-out reads of the two label-started recipes trained with the price.**
Store `recipes_price_test_store.py` (sha e56975b28d6c), one call per recipe (reward | grpo_warm), probabilities only, refuses a second
run; SFT router prompt. Gates before any held-out question: grpo_warm = gate v2 (manifest: mean probability of weak retrieval
within 0.002, mean route cost within 1.5 units); reward = each router reproduces its own val_scores.jsonl (saved in evaluation
mode): mean|d| < 0.01, max|d| < 0.05, at most 2 decisions differing at 0.50. Readout `recipes_heldout_cost_18Dec.py` v1.1
(sha eb20b7c6b42a) = v1.0 + two rows; 0.5 threshold; one read per router. Predictions: P2 and P3 of the 12:35 registration.

**18 Dec 2026 13:45 — REGISTRATION (before launch): queue after the price trainings.** Jonathan, 13:40: "I need to go out for a
couple of hours. Can we put other experiments into the waiting list in the lab?" `after_recipes_queue_18Dec.sh` (sha 448da933d69c)
orders registered scripts only, after tmux `recipesprice` ends: PART 1 HotpotQA — held-out stores "reward" and "grpo_warm"
(gates as registered 12:40) and the readout v1.1, only if the trainings finished; PART 2 MedAgentBench — the twelve ablation
runs registered 17 Dec (one router GRPO (Reward); two routers All-Paths (Reward); option A; cost by model size), preceded by
that script's own check. DEVIATION, stated: the ablation check is judged by the queue (finished, and no refusal, skip, traceback
or assertion in its output), not read by Claude and Jonathan before the launch; its full output is kept in
/mnt/hdd/jonathan/runs/mab/ablations_17Dec_check.log and is read afterwards. Held-out reads in PART 1 and the ablation runs'
held-out reads happen unattended; launching the queue is Jonathan's go for them.

**18 Dec 2026 13:42:16 — QUEUE AFTER THE PRICE TRAININGS LAUNCHED (lab, tmux `afterprice`, lock /tmp/jonathan_afterprice_18Dec.lock,
log /mnt/hdd/jonathan/runs/config_b/afterprice_18Dec_run.log).** Launched by Jonathan (his go, including the unattended held-out
reads and the ablation check judged by the queue); hashes accepted; 13:42 waiting for `recipesprice`. Status of the trainings at
13:40: SFT (label) + Reward retrieval router finished 13:12 (43 min; validation expected reward 0.7216, AUC against labels 0.867);
answering router running since 13:12.

**18 Dec 2026 18:03 — OUTCOMES (log pasted by Jonathan): the three price trainings and their held-out reads.**
Trainings (tmux `recipesprice`, 12:29–16:28, all exit 0, route costs as registered): SFT (label) + Reward retrieval router
12:29–13:12 (validation expected reward 0.7216, AUC 0.867); answering router 13:12–14:39 (0.6268, AUC 0.7862);
SFT(Label) + GRPO(Reward) smoke 14:39–14:41, training 14:41–16:28 (validation: reward 0.6805, lenient 74.59 %, mean route cost
509.0, mean probability of weak retrieval 0.6329).
Held-out stores (queue `afterprice`, 16:30–16:40): reward — both gates exact (1,110 and 2,220 saved rows, mean|d| 0.00000,
0 decisions differing); grpo_warm — gate v2 passed (0.6329 = manifest; 509.1 against 509.0). Probabilities only.
Readout v1.1 (16:40; checks reproduced: 76.77; 74.21 @ 54.2; 76.23 @ 80.5). Held-out test (1,481), 0.5 threshold,
accuracy @ FLOP cost / price, both with router, one read per new router:
- SFT (label) + Reward, trained with the price: 74.54 @ 52.2 / 66.3 (without router 51.5 / 62.8) | WW 17.6, WS 43.6, SW 10.3, SS 28.5 %.
- SFT(Label) + GRPO(Reward), trained with the price: 74.88 @ 53.4 / 67.5 (52.7 / 64.0) | WW 6.3, WS 56.4, SW 1.1, SS 36.2 %.
- (unchanged) FLOP-trained: 74.34 @ 50.6 / 64.6; 74.27 @ 50.7 / 64.8; GRPO (Reward) 74.21 @ 54.8 / 68.9; price-trained 75.89 @ 68.0 / 82.1.
Summary cells: SFT (label) + Reward 74.34 / 74.54 @ 50.6 / 66.3; SFT(Label) + GRPO(Reward) 74.27 / 74.88 @ 50.7 / 67.5;
GRPO (Reward) 74.21 / 75.89 @ 54.8 / 82.1; always strong 76.77.
P1 HIT. P2 HIT (both price-trained pairs score higher and cost more by FLOP than their FLOP-trained pairs: +0.20 at +1.6;
+0.61 at +2.7). P3 MISSED: the three price-trained reward recipes span 1.35 points (74.54, 74.88, 75.89), not within 1.
Reading: the price moves the label-started recipes little and the fresh-adapter GRPO (Reward) a lot (+1.68 at +13.2 by FLOP).

**18 Dec 2026 18:15 — REGISTRATION (before launch): HotpotQA GRPO (Reward), seeds 18 and 19, both trainings.**
Jonathan, 18:12: "Are there other experiments that we can put into the waiting list in the lab while I am away?"
`grpo_seeds_queue_18Dec.sh` (sha abecf5b3684a): four trainings one after the other, after tmux `afterprice` (the MedAgentBench
ablation runs) ends: price seed 18, FLOP seed 18, price seed 19, FLOP seed 19. Trainer v1.8 (sha d048e94661d8, unchanged);
settings of the seed-17 runs: --from-scratch --epochs 6 --prompts objective --lam 0.10 --G 8; price runs add the four Fireworks
prices. Each run: smoke, then a check of the printed cost (price: route costs 19.74 / 32.42 / 107.05 / 100; FLOP: cost by
model size with always strong = 929), then training. Validation only; held-out reads later, once per router, by registered scripts.
Routing level: stage-level. Scoring in training: token F1 − over-budget term − 0.10 × route cost / always-strong cost, training
currency. Purpose: a mean of three seeds for the HotpotQA main row. Stated difference from seed 17, FLOP: that run was trained
with trainer v1.5; these use v1.8 without price options (options added since, defaults unchanged).
Predictions: S1 validation lenient accuracy within 1.5 points of seed 17 for each training (FLOP 74.68; price 76.13). S2 in both
seeds the price-trained router has a lower mean probability of weak retrieval than the FLOP-trained one (seed 17: 0.43 against
about 0.6). S3 in both seeds the price-trained router scores higher on validation than the FLOP-trained one.

**18 Dec 2026 18:14:13 — HOTPOTQA SEEDS 18 AND 19 QUEUED (lab, tmux `hotpotseeds`, lock /tmp/jonathan_hotpotseeds_18Dec.lock, log
/mnt/hdd/jonathan/runs/config_b/hotpotseeds_18Dec_run.log).** Launched by Jonathan (his go); trainer sha as registered; four run
folders planned (price s18, flop s18, price s19, flop s19); waiting for tmux `afterprice` (the ablation runs). He did not state a
line-by-line read of the queue script.

**23 Dec 2026 21:06 — REGISTRATION (before launch, NOT yet run): HotpotQA GRPO (Reward) retrained with the Together AI prices, seeds 17, 18, 19.**
Why: Jonathan, 23 Dec 16:01, after his meeting with Prof. Pan: "We agreed that we use the Together AI price for all 5 models… Now, let's
retrain the router with Together AI prices." 16:05: routers trained by FLOP and by price are both kept. 21:05: "I will be away tomorrow. Is it a
good idea to add HotpotQA experiments into the waiting list in the lab?"
`grpo_together_queue_23Dec.sh` (sha e8139d81bc2d) = `grpo_seeds_queue_18Dec.sh` (abecf5b3684a) with five changes only: the four prices
(retrieval 0.30 / 1.20, answering 0.06 / 0.88; 18 Dec 0.20 / 0.90 / 0.10 / 0.90); the route costs the smoke must print; the runs (price,
seeds 17, 18, 19); the run names (`grpo_ret_qa_fresh_ep6_objective_together_s<seed>`); the session waited for (`together`, the MedAgentBench
runs) and the status words, with the two waits lengthened from 24 and 12 hours to 48. Trainer v1.8 (d048e94661d8) unchanged.
Settings as on 17 and 18 Dec: --from-scratch --epochs 6 --prompts objective --lam 0.10 --G 8. Validation only; held-out reads later, once per router.
Routing level: stage-level. Scoring in training: token F1 − over-budget term − 0.10 × route cost / always-strong cost, cost by price.
Route cost, % of always strong, computed 23 Dec from the six stored stage costs (77, 814, 3, 115, 3, 115) with the trainer's formula (the same
computation reproduces 19.74 / 32.42 / 107.05 for the 17 Dec prices): weak→weak 22.38; weak retrieval→strong answer 32.01; strong
retrieval→weak answer 112.75; strong→strong 100. Factors on the stored costs: retrieval weak 2.5714, retrieval strong 1, answering weak 1.2,
answering strong 0.7543. Strong ÷ weak price: retrieval 4.0 (17 Dec 4.5), answering 14.7 (17 Dec 9.0).
Compared with: the runs trained with the 17 Dec prices (seed 17: validation 76.13 % at 68.5 % by price, mean probability of weak retrieval
0.43) and the runs trained with the cost by model size.
Not confirmed by Jonathan at registration: that the two other recipes (SFT (label) + Reward; SFT(Label) + GRPO(Reward)) are retrained too;
they are not in this queue.
Predictions: U1 every smoke prints route costs 22.38 / 32.01 / 112.75 / 100 (the script stops otherwise). U2 validation lenient accuracy of
each seed is within 1.5 points of the 17 Dec-price run of the same seed. U3 the mean probability of weak retrieval is 0.43 or higher in at
least 2 of the 3 seeds (retrieval escalation is relatively dearer: 112.75 against 107.05).

**23 Dec 2026 21:08 — CHECK AND DRY RUN (lab, run by Jonathan): clean.** Queue sha e8139d81bc2d and trainer sha d048e94661d8 as registered; three
run folders planned, none existing; no REFUSING line; the queue sees tmux `together` ("these runs would wait"). GPU 37,240 MiB used (another
user's two jobs), 8,207 free. Dry run of trainer v1.8 with the four prices and the GPU hidden (CUDA_VISIBLE_DEVICES empty, 120 s limit, output
in /tmp, removed): it printed factors 2.5714 / 1.0 / 1.2 / 0.7543 and route costs by price WW 22.38, WS 32.01, SW 112.75, SS 100.0 (by model
size 8.61 / 20.99 / 96.23 / 100), the registered figures. A smoke with the GPU was not possible (16,000 MiB not free); the queue runs it before
each training. Not launched: waits for Jonathan's go.

**23 Dec 2026 21:10:48 — HOTPOTQA TOGETHER AI PRICE RUNS QUEUED (lab, tmux `hotpottogether`, log /mnt/hdd/jonathan/runs/config_b/hotpottogether_23Dec_run.log).**
Launched by Jonathan (his go, after the clean check and dry run). State at 21:11: waiting for tmux `together` (the nine MedAgentBench runs, launched
16:35, themselves waiting for 9,000 MiB of GPU memory); GPU 37,240 MiB used by another user's two jobs, 8,207 free; no training started. Sessions:
together, hotpottogether, task1 (diagnostic test, waiting for 44,000 MiB). He did not state a line-by-line read of the queue script.

**23 Dec 2026 21:25 — REGISTRATION (before launch, NOT yet run): HotpotQA, the two label-started recipes retrained with the Together AI prices, seed 17.**
Why: Jonathan, 21:20: "we should do all threes in terms of ablation study with different training recipes — 1. SFT (label) + Reward 2. SFT(Label) +
GRPO(Reward) 3. GRPO (Reward), the recipe used for the main results". Recipe 3 is the queue registered at 21:06. Scope decided at 21:19: complete
HotpotQA and MedAgentBench first; 2Wiki and GPAgentBench afterwards (the 2Wiki queue prepared tonight is not launched).
`recipes_together_queue_23Dec.sh` (sha 16f6a3eb48ea) = `recipes_price_queue_18Dec.sh` (08ab7cfe0715) with five changes only: the four prices
(0.30 / 1.20 / 0.06 / 0.88); the route costs each training must print (22.38 / 32.01 / 112.75 / 100); the run names (`reward_train_ret_together_s17`,
`reward_train_qa_together_s17`, `grpo_ret_qa_a1_together_s17`); a wait for tmux `hotpottogether` (up to 72 hours) and the GPU wait lengthened to 48
hours; the status words and its own session name (`recipestogether`). The three trainers unchanged: configb_reward_train_ret_price.py 2e85b7662f2f,
configb_reward_train_qa_price.py e9c2bab71c2e, grpo_trainer_v18_price.py d048e94661d8.
Settings as on 18 Dec: SFT (label) + Reward, retrieval router then answering router, each from the SFT (label) router; SFT(Label) + GRPO(Reward) from the
SFT (label) routers, --epochs 3 --prompts standard --lam 0.10 --G 8 --seed 17. Validation only; held-out reads later, once per router.
Routing level: stage-level. Scoring in training: token F1 − 0.10 × route cost / always-strong cost, cost by price (GRPO: also the over-budget term).
Compared with: the same recipes trained with the 17 Dec prices (held-out: 74.54 and 74.88) and with the cost by model size (74.34 and 74.27).
Predictions: X1 all three print route costs 22.38 / 32.01 / 112.75 / 100. X2 on the held-out test (read later), each of the two recipes is within 1
point of its run trained with the 17 Dec prices. X3 as on 18 Dec, the price moves these label-started recipes less than it moves the fresh-adapter
GRPO (Reward): the largest accuracy change among the two is smaller than the change of GRPO (Reward), seed 17.

**23 Dec 2026 21:21 — CHECK of the two label-started recipes with the Together AI prices (lab, run by Jonathan): clean.** Queue sha 16f6a3eb48ea; trainers
2e85b7662f2f / e9c2bab71c2e / d048e94661d8 as registered; lab and repository copies of the base trainers identical (ret d4c6251d339b, qa bea7cf3271e2); the
two SFT (label) + Reward trainers, loaded without GPU, print factors 2.5714 / 1.0 / 1.2 / 0.7543 and route costs 22.38 / 32.01 / 112.75 / 100.0; compared
runs' settings as on 18 Dec (3 epochs, seed 17, lambda 0.1, c_ss 929); no REFUSING line; the queue sees tmux `hotpottogether`. The pasted output ends in the
GPU line; the "check done" line was not in the paste. Not launched: waits for Jonathan's go.

**23 Dec 2026 21:22:15 — THE TWO LABEL-STARTED RECIPES WITH TOGETHER AI PRICES QUEUED (lab, tmux `recipestogether`, log
/mnt/hdd/jonathan/runs/config_b/recipestogether_23Dec_run.log).** Launched by Jonathan (his go, after the clean check). First log lines: the four prices, the
three trainer hashes as registered, lab and repository copies of the base trainers identical. Waiting for tmux `hotpottogether`. Waiting list at 21:24:
`together` (MedAgentBench, nine runs, since 16:35) → `hotpottogether` (GRPO (Reward), seeds 17 to 19, since 21:10) → `recipestogether`; `task1` (diagnostic
test) waits for 44,000 MiB. No training started: the GPU is held by another user's two jobs (37,240 MiB used, 8,207 free at 21:21). He did not state a
line-by-line read of the queue script.

## OUTCOME 25 Dec 2026 — GRPO (Reward) retrained with Together AI prices, seeds 17 / 18 / 19 (queue `grpo_together_queue_23Dec.sh`; lab log read by Jonathan 12:58 and 14:20)
- Timing: the queue started 25 Dec 02:00, when the MedAgentBench session had ended; seed 17 trained 02:03 to 05:55, seed 18 05:58 to 09:51, seed 19 09:54 to 13:47; every smoke OK and every training exit=0.
- VALIDATION (not held-out), lenient accuracy | mean cost | mean probability of weak retrieval | reward: seed 17 75.68 % | 597.3 | 0.4523 | 0.6792; seed 18 75.68 % | 608.3 | 0.4348 | 0.6776; seed 19 76.22 % | 644.7 | 0.3908 | 0.6787.
- PREDICTIONS of 23 Dec (21:06): U1 route costs HIT (at the check). U2 (validation within 1.5 points of the 17 Dec-price run of the same seed): seed 17 HIT (75.68 against 76.13); seeds 18 and 19 not judged here (their 17 Dec figures are not in this log entry). U3 (mean probability of weak retrieval at least 0.43 in at least 2 of 3 seeds) HIT: 0.4523 and 0.4348; seed 19 0.3908.
- Held-out test not read yet. The queue of the two label-started recipes took over at 13:47 ("SFT (label) + Reward, ret router: training start").

## 25 Dec 2026, 20:56 (lab) — the two label-started recipes with Together AI prices (queue `recipes_together_queue_23Dec.sh`), state read by Jonathan
- SFT (label) + Reward, retrieval router: 13:47 to 14:38, exit=0; VALIDATION (not held-out): expected reward 0.7202, agreement with labels (AUC) 0.8683.
- SFT (label) + Reward, answering router: 18:28 to 19:58, exit=0 (it waited for GPU memory while the MedAgentBench stability runs trained); VALIDATION: expected reward 0.6269, AUC 0.7835.
- SFT(Label) + GRPO(Reward): smoke OK at 20:00, training since then.
- Held-out test not read for any router trained with Together AI prices.
- 25 Dec 2026, 22:31 (lab; read by Jonathan 23:38): SFT(Label) + GRPO(Reward) with Together AI prices, seed 17: training 20:00 to 22:31, exit=0; VALIDATION (not held-out): lenient 74.95 %, mean cost 500.1, mean probability of weak retrieval 0.632, reward 0.6836. Queue line "recipes with Together AI prices finished". X2 for this recipe HIT (within 1 point of either 18 Dec figure, 74.54 and 74.88). All HotpotQA routers with Together AI prices are now trained: GRPO (Reward) seeds 17 / 18 / 19, SFT (label) + Reward (both routers), SFT(Label) + GRPO(Reward). Held-out test not read.

## 26 Dec 2026 08:27 — REGISTRATION (before the run, NOT yet run): held-out test read of the HotpotQA routers trained with the Together AI prices, and of the two unread GRPO (Reward) seeds trained with the FLOP cost
Why: all HotpotQA routers with Together AI prices are trained (25 Dec) and none is read on the held-out test. Jonathan, 26 Dec 08:22: "yes, please" to "Shall I prepare the HotpotQA held-out read for your check?". Nothing here trains.
Files (for Jonathan's line-by-line validation; not confirmed read at registration):
- `heldout_store_26Dec.py` (sha fda0cfcb9d4a) = `recipes_price_test_store.py` (e56975b28d6c, run 18 Dec) with five changes: the table of routers; the reward router prompt switched on for the GRPO (Reward) routers (as `grpo_price_test_store.py`); gate v2 with every factor 1 for a FLOP-trained router (its manifest has no price factors); the folder names of the SFT (label) + Reward gate taken from the table; a "dry" word (stops before the model is loaded; no GPU, nothing written). Gates unchanged (declared 18 Dec): GRPO routers reproduce the manifest's final evaluation on the 1,110 validation questions (mean probability of weak retrieval within 0.002, mean route cost within 1.5 units); SFT (label) + Reward reproduces its saved validation scores (mean|d| < 0.01, max|d| < 0.05, at most 2 decisions differing). Probabilities only; no outcome read; refuses a second run per router.
- `heldout_readout_26Dec.py` (sha c121a22e12ea) = `recipes_heldout_cost_18Dec.py` v1.1 (eb20b7c6b42a) with five changes: Together AI prices (0.30 / 1.20 / 0.06 / 0.88, router 0.10) with a check that they give the trainings' route costs 22.38 / 32.01 / 112.75 / 100; the rows; the order "token price / FLOP"; the four fixed routes (cost = the two models only, no router); a MEAN line per group of three seeds. Read-only, no GPU. Checks kept: always strong 76.77; 74.21 @ 54.2; 76.23 @ 80.5.
- `heldout_together_26Dec.sh` (sha 90f0eba9cba3): `check` (hashes, a dry run of every store, list of stored scores) and `run` (the stores one after the other, each after 10,000 MiB of GPU memory is free, then the readout). A router with no finished training folder is skipped and named.
Routers, in order: GRPO (Reward) Together AI prices seeds 17, 18, 19 (`grpo_ret_qa_fresh_ep6_objective_together_s<seed>`); SFT (label) + Reward Together (`reward_train_ret_together_s17`, `reward_train_qa_together_s17`); SFT(Label) + GRPO(Reward) Together (`grpo_ret_qa_a1_together_s17`); GRPO (Reward) FLOP cost seeds 18, 19 (`grpo_ret_qa_fresh_ep6_objective_flop_s<seed>`, queue of 18 Dec; whether they finished is NOT known at registration — the outcome of that queue was never logged; the check will show it).
Routing level: stage-level. Rule: 0.5 threshold at both stages (decided 18 Dec). Scoring reported: lenient match, held-out test (1,481), evaluation accounting (everything that ran is counted, weak first), accuracy @ token price cost / FLOP cost, both with router, % of always strong. Under this accounting the route strong retrieval → strong answer costs 122.4 % by token price and 108.6 % by FLOP.
To confirm with Jonathan before the run: (1) these seven routers; (2) the FLOP-trained seeds 18 and 19 are read too, so that both HotpotQA rows are means of three seeds; (3) the rows trained with the 17 Dec prices are left out of the table.
Predictions: V1 every gate passes. V2 GRPO (Reward) with Together AI prices: each seed's held-out accuracy is within 1.0 point of its validation accuracy (75.68, 75.68, 76.22). V3 mean of the three seeds: accuracy 75.0 to 76.3; token price cost 78 to 88 %; FLOP cost 62 to 74 %. V4 that mean is at most 1.5 points below always strong (76.77). V5 GRPO (Reward) trained with the FLOP cost, seeds 18 and 19 (if trained): accuracy within 1.5 points of seed 17 (74.21), FLOP cost 50 to 60 %. V6 seed 17 trained with the FLOP cost, re-costed: 74.21 @ 68 to 70 / 54.8. X2 and X3 (registered 23 Dec) are read here: each label-started recipe within 1 point of its 17 Dec-price run (74.54; 74.88), and moved less by the prices than GRPO (Reward).
Tested 26 Dec in Claude's workspace on made-up data with stand-in helper modules (no real data, no model): readout end to end, the dry runs, the refusal when an output file exists, the skip of an untrained router, and the queue's check and run flow.

**26 Dec 2026 08:38–08:39 — CHECK of the held-out read (lab, run by Jonathan): clean.** Store sha fda0cfcb9d4a and readout sha c121a22e12ea as registered. A dry run for all seven routers, no REFUSING, no error, none skipped: every training folder exists, no output file exists. Manifests' final evaluations (validation): GRPO (Reward) Together AI prices seed 17 75.68 % | 597.3 | 0.4523; seed 18 75.68 % | 608.3 | 0.4348; seed 19 76.22 % | 644.7 | 0.3908 (as logged 25 Dec), price factors 2.5714 / 1.0 / 1.2 / 0.7543; SFT (label) + Reward: 1,110 and 2,220 saved validation rows; SFT(Label) + GRPO(Reward) 74.95 % | 500.1 | 0.632, prompts standard, 3 epochs; GRPO (Reward) FLOP cost seed 18 75.14 % | 528.3 | 0.4839 and seed 19 74.59 % | 468.8 | 0.5677 (both finished; first record of the 18 Dec queue's outcome for them; no price factors, as expected). Stored held-out scores present: label, reward, grpo_a1, grpo_fresh_objective, the three 17 Dec-price routers, guided, lam0. GPU 27,328 MiB used, 18,119 free. Not launched: waits for Jonathan's go and his answer on the three points.

**26 Dec 2026 09:01:17 — HELD-OUT READ LAUNCHED (lab, tmux `hotpotread`, log /mnt/hdd/jonathan/runs/config_b/hotpotread_26Dec_run.log).** Launched by Jonathan (his go, after the clean check; he was told the launch confirms the three points: the seven routers, the two FLOP-trained seeds included, the 17 Dec-price rows left out). First log lines: both hashes as registered; "09:01 grpo_together_s17: store start". He did not state a line-by-line read of the three files. The 2Wiki sessions `twowikitogether` and `twowikirecipes` are running alongside.

## OUTCOME 26 Dec 2026 09:01–09:46 — HELD-OUT TEST READ of the HotpotQA routers trained with the Together AI prices and of GRPO (Reward) FLOP-cost seeds 18 and 19 (one read per router; log pasted by Jonathan 09:37 and 09:54)
Stores (probabilities only, every exit 0), gates: GRPO (Reward) Together s17 0.4523 / 597.3, s18 0.4348 / 608.3, s19 0.3908 / 644.7, all equal to the manifest; SFT (label) + Reward Together: 1,110 and 2,220 saved rows, mean|d| 0.00000, 0 decisions differing; SFT(Label) + GRPO(Reward) Together 0.6320 / 500.1 equal; GRPO (Reward) FLOP s18 0.4839 / 528.3 equal, s19 0.5676 / 468.8 (manifest 0.5677 / 468.8).
Readout (sha c121a22e12ea): price factors 2.5714 / 1.0 / 1.2 / 0.7543, router 4.0; training-accounting route costs 22.38 / 32.01 / 112.75 / 100 reproduced; checks reproduced (76.77; 74.21 @ 54.2; 76.23 @ 80.5). Router tokens per call: SFT router prompt 388 / 401 / 409, reward router prompt 379 / 392 / 400.
Held-out test (1,481), lenient match, 0.5 threshold at both stages, accuracy @ token price cost / FLOP cost, both with router, % of always strong (without router; routes % WW / WS / SW / SS):
- Fixed routes (two models only, no router): always weak 50.30 @ 22.4 / 8.6; weak retrieval, strong answer 64.01 @ 31.6 / 20.7; strong retrieval, weak answer 61.78 @ 90.8 / 87.9; always strong 76.77 @ 100 / 100.
- GRPO (Reward), Together AI prices: s17 75.76 @ 80.0 / 65.6 (77.3 / 64.9; 0.1 / 49.8 / 0.0 / 50.2); s18 75.49 @ 81.7 / 67.2 (79.0 / 66.5; 0.1 / 47.9 / 0.0 / 52.0); s19 75.89 @ 87.2 / 72.5 (84.5 / 71.9; 0.0 / 41.9 / 0.0 / 58.1). MEAN 75.71 @ 82.9 / 68.4.
- GRPO (Reward), FLOP cost: s17 74.21 @ 68.9 / 54.8 (66.2 / 54.2; 0 / 62.1 / 0 / 37.9); s18 75.42 @ 78.8 / 64.4 (76.1 / 63.8; 0 / 51.2 / 0 / 48.8); s19 74.14 @ 69.3 / 55.2 (66.7 / 54.6; 0 / 61.6 / 0 / 38.4). MEAN 74.59 @ 72.3 / 58.2.
- SFT (label): 69.89 @ 64.5 / 48.2 (61.8 / 47.5; 45.7 / 13.2 / 31.3 / 9.9).
- SFT (label) + Reward: FLOP cost 74.34 @ 65.7 / 50.6 (22.3 / 39.7 / 13.1 / 24.9); Together AI prices 75.49 @ 72.4 / 57.5 (69.6 / 56.8; 12.0 / 44.2 / 8.5 / 35.3).
- SFT(Label) + GRPO(Reward): FLOP cost 74.27 @ 65.8 / 50.7 (21.8 / 40.2 / 11.7 / 26.2); Together AI prices 75.08 @ 68.7 / 54.5 (66.0 / 53.9; 1.5 / 60.8 / 0.2 / 37.5).
Predictions: V1 HIT. V2 HIT (differences from validation 0.08, 0.19, 0.33). V3 HIT (75.71; 82.9; 68.4). V4 HIT (1.06 below always strong). V5 PARTLY MISSED: accuracy within 1.5 of seed 17 for both (75.42, 74.14), FLOP cost of seed 18 64.4 % is outside 50 to 60 (seed 19 55.2 inside). V6 HIT (74.21 @ 68.9 / 54.8). X2 HIT (75.49 against 74.54, 0.95; 75.08 against 74.88, 0.20). X3 HIT measured against the FLOP-trained run of each recipe: +1.15 and +0.81 against +1.55 for GRPO (Reward) seed 17.
Reading (Claude; not yet discussed with Jonathan): (a) no router reaches always strong; the main-results recipe is 1.06 points below it at 82.9 % of its token price. (b) Training with the prices raises accuracy and cost for every recipe (GRPO (Reward) +1.12 points at +10.6 points of token price, three-seed means). (c) On this one seed the two label-started recipes trained with the prices cost less than GRPO (Reward) at close accuracy: SFT (label) + Reward 75.49 @ 72.4 / 57.5 and SFT(Label) + GRPO(Reward) 75.08 @ 68.7 / 54.5, against the three-seed mean 75.71 @ 82.9 / 68.4; 0.22 points is about three questions of 1,481. (d) The fresh-adapter GRPO (Reward) routers never keep a weak answer (weak answer routes 0.0 to 0.1 %); they decide only whether to escalate retrieval. (e) Seed-to-seed spread of the FLOP-trained GRPO (Reward) is large in cost (54.8, 64.4, 55.2).

**26 Dec 2026 10:08 — DIRECTION (Jonathan), after the held-out read:** "I think we can use the best result. there is no reason why we have to use GRPO(reward) if there are labels. But, I agree with you in case there is no label. We have to use GRPO". Not yet settled (raised by Claude in reply): which label-started recipe, chosen by which rule (validation, not the held-out test); seeds 18 and 19 for the label-started recipes (one seed read so far); the wording of "labels available" per dataset; the effect on the paper's label-free claim.

## 26 Dec 2026 10:11 — REGISTRATION (before launch, NOT yet run): HotpotQA SFT(Label) + GRPO(Reward) with the Together AI prices, seeds 18 and 19
Why: on seed 17 this recipe has the highest validation reward of the price-trained recipes (0.6836 against 0.6776 to 0.6792 for GRPO (Reward)) and reads 75.08 @ 68.7 / 54.5 on the held-out test; Jonathan, 10:08, wants the best recipe used where labels exist, and 10:09: "anything we can run while I am away". One seed is not a main row. The rule for choosing the recipe (validation, not the held-out test) is proposed by Claude and NOT yet confirmed by Jonathan; these two trainings are needed under any rule.
`grpo_warm_seeds_queue_26Dec.sh` (sha 4698846d1268) = the third training of `recipes_together_queue_23Dec.sh` (16f6a3eb48ea) with three changes: seeds 18 and 19 and their run names (`grpo_ret_qa_a1_together_s<seed>`); the session waited for (`twowikirecipes`); the status words. Trainer v1.8 (d048e94661d8) unchanged. Settings as seed 17: from the SFT (label) routers, --epochs 3 --prompts standard --lam 0.10 --G 8, the four Together AI prices. Stated limit: both seeds start from the same SFT (label) routers as seed 17; the seed varies the GRPO (Reward) stage only. Validation only; held-out reads later by registered scripts.
NOT included: SFT (label) + Reward seeds 18 and 19 — its two trainers have the seed fixed at 17 in the code; a seed option is a Python change that needs Jonathan's line-by-line validation first.
Predictions: R1 both smokes print route costs 22.38 / 32.01 / 112.75 / 100 and start from the SFT (label) routers. R2 validation lenient accuracy of each seed within 1.5 points of seed 17 (74.95). R3 mean probability of weak retrieval at least 0.55 in both (seed 17: 0.632). R4 validation reward within 0.01 of seed 17 (0.6836).

**26 Dec 2026 10:10 — DECISION (Jonathan): "I think we agree that we use three seeds for key experiments."** Applied: the row of the main results on each dataset is a mean of three seeds (17, 18, 19). State on HotpotQA with Together AI prices: GRPO (Reward) three seeds, read; SFT(Label) + GRPO(Reward) seed 17 read, seeds 18 and 19 registered at 10:11 (not launched); SFT (label) + Reward seed 17 only (seed fixed in its trainers).

**26 Dec 2026 10:10 — CHECK of `grpo_warm_seeds_queue_26Dec.sh` (lab, run by Jonathan): clean.** Trainer sha d048e94661d8 as registered; two planned folders, none existing; seed 17 manifest: v1.8, from sft_router5_ret / sft_router5_qa best adapters, 3 epochs, prompts standard, seed 17, lambda 0.1, G 8, factors 2.5714 / 1.0 / 1.2 / 0.7543; no REFUSING; 2Wiki recipes still running. GPU 27,634 MiB used, 17,813 free.
**26 Dec 2026 10:11:13 — QUEUED (lab, tmux `hotpotwarmseeds`, log /mnt/hdd/jonathan/runs/config_b/hotpotwarmseeds_26Dec_run.log).** Launched by Jonathan (his go, after the clean check). First lines: trainer hash as registered, two planned folders. Waiting for tmux `twowikirecipes`. Waiting list: `twowikitogether` (2Wiki GRPO (Reward) seed 19) → `twowikirecipes` → `hotpotwarmseeds`; `task1` waits for the whole GPU. He did not state a line-by-line read of the queue script. Jonathan, 10:11: the open points (recipe of the main row and its selection rule, labels on MedAgentBench, the paper's claim) are to be discussed when he is back, without hurry.

## OUTCOME 26 Dec 2026 14:16–18:00 — HotpotQA SFT(Label) + GRPO(Reward) with the Together AI prices, seeds 18 and 19, VALIDATION (lab log read by Jonathan 23:12)
Started 14:16, two minutes after the 2Wiki recipes ended. Seed 18: smoke OK 14:18, training to 16:09, exit=0; lenient 74.86 %, mean cost 502.3, mean probability of weak retrieval 0.6255, reward 0.6834. Seed 19: smoke OK 16:11, training to 18:00, exit=0; 74.68 %, 496.3, 0.649, 0.6822. With seed 17 (74.95 %, 500.1, 0.632, 0.6836): mean reward 0.6831, against 0.6785 for GRPO (Reward) with a fresh adapter (0.6792, 0.6776, 0.6787). R1 HIT, R2 HIT (0.09 and 0.27 below seed 17), R3 HIT, R4 HIT (0.0002 and 0.0014 below). Held-out test not read for seeds 18 and 19.
State of the lab at 23:12: sessions seeds, sweep, task1 only; GPU 19,347 MiB used, 26,100 free; the task 1 test still waits (needs 44,000).

**26 Dec 2026 23:25 — DECISION (Jonathan), points 1 and 2: the recipe of the main results on HotpotQA and on 2Wiki is selected among four recipes.** Jonathan, 23:23: "we can use the best result one- either GRPO or SFT or SFT + Reward because there is no real constraint to decide which recipe we need to select"; 23:25, in answer to Claude's three-part rule: "yes, I am OK to select the best result recipe out of four recipes- SFT, SFT + Reward, SFT + GRPO and GRPO(reward)". The rule he said yes to: (1) candidates on each dataset: SFT (label), SFT (label) + Reward, SFT(Label) + GRPO(Reward), GRPO (Reward); (2) criterion: the highest reward on the VALIDATION questions, not the held-out test; (3) the chosen recipe is the row of the main results as a mean of three seeds; the other three stay in the ablation over training recipes. State: HotpotQA 0.6831 (SFT(Label) + GRPO(Reward), three seeds) against 0.6785 (GRPO (Reward)); 2Wiki 0.5580 (GRPO (Reward)) against 0.5393 (SFT(Label) + GRPO(Reward), one seed); SFT (label) and SFT (label) + Reward have no validation reward measured the same way yet (read-only computation to prepare for his check).
**26 Dec 2026 23:26 — CONFIRMED (Jonathan), point 2, verbatim: "I am OK to chose based on validation."** The recipe of the main results is chosen on the validation questions, not on the held-out test.

**26 Dec 2026 23:37 — KEY CLAIMS OF THE PAPER (Jonathan, verbatim), in answer to point 4:** "the key claims should be 1) RightRoute is better than other papers' performance- AgentTTS, MedAgentBench, GPAgentBench and RouteLLM. We have better than AgentTTS in terms of cost and MedAgentBench in terms of both accuracy cost. We need to compare with RouteLLM and GPAgentBench. My method is working for both SFT and GRPO. 2) We include risk factors 3) AI & Human collaboration. Others are not really critical but it is worth summarizing in case we need later." Consequence: the label wording (Claude's proposal of 23:3x: reward-trained, labels an option selected on validation, none on MedAgentBench) is a secondary point to keep in a summary, not a key claim. Gaps named by Claude in reply (not yet discussed): the AgentTTS comparison on the 105-question slice was read on 21 Oct with earlier routers and thresholds, not with the routers trained with the Together AI prices at the 0.5 threshold; RouteLLM (follow-up 5) and GPAgentBench not yet run; risk and human collaboration are shown on MedAgentBench only, with a simulated doctor (follow-up 2 open).
**26 Dec 2026 23:39 — Jonathan on the gaps above: "you can record gaps. We can revisit these gaps later."** Recorded as open, to revisit: (G1) AgentTTS comparison repeated with the current routers (Together AI prices, 0.5 threshold, token price and FLOP), HotpotQA 105-question slice and 2Wiki; (G2) MedAgentBench comparison stated against the strong model we ran, not the paper's printed figures; (G3) RouteLLM trained on our data (follow-up 5); (G4) GPAgentBench; (G5) label-started recipes on 2Wiki have one seed; (G6) risk shown on MedAgentBench only, high-risk task types 5 and 9 are our designation; (G7) the doctor is simulated and assumed correct (follow-up 2, and the "all humans" row).
**26 Dec 2026 23:39 — CORRECTION (Jonathan, verbatim): "I introduced risk for high risk instances, not all".** Claim 2 (risk factors) is therefore: the risk factor applies to HIGH-RISK instances only (MedAgentBench task types 5 and 9): the failure penalty on a wrong AI decision there (expected-failure reward, limit 15 in the gradient) and the option to escalate that decision to a doctor. Instances that are not high-risk carry no risk factor. Claude's summary of 23:37 wrongly listed the penalty of 2 points for a wrong low-risk answer as part of the risk claim: that penalty is a training setting adopted on 25 Dec to keep training stable, used in training only, and is not a risk factor. Gap G6 reworded: the risk factor is shown on MedAgentBench only; which task types are high-risk is our designation.
**26 Dec 2026 23:40 — DECISION (Jonathan), point 5, verbatim: "I agree that we measure with validation first".** For SFT (label) + Reward (and SFT (label)): the validation reward is measured first, the same way as for the two GRPO recipes, on HotpotQA and 2Wiki; the seed option and seeds 18 and 19 are prepared only if SFT (label) + Reward is the recipe with the highest validation reward. To prepare: a read-only script for his check.

**27 Dec 2026 — CORRECTION by Claude to the entry of 26 Dec 23:37 (evidence for claim 1 against AgentTTS).** Claude quoted the comparison on the 105 shared questions (78.10 % at 65.6 to 81.0 % against AgentTTS (reproduced) 74.6 % at about 101 %). That comparison was WITHDRAWN by Jonathan on 4 Nov 2026 (AgentTTS never released its 500 test questions; 2Wiki log, 4 Nov 13:30). The valid HotpotQA references are those on the deck: AgentTTS (published) 74.0 on its own 500 unreleased questions, and AgentTTS (reproduced) 76.84 (±1.1) at about 101 % of always strong by FLOP on our held-out test (1,481), token price not computed. Against that reproduction RightRoute is lower in accuracy (75.71) and lower in cost (82.9 % by token price; 68.4 % by FLOP). Gap G1 reworded: compute the token price of AgentTTS (reproduced) on HotpotQA and 2Wiki, so that the comparison is accuracy @ token price / FLOP on both sides.

## 27 Dec 2026 10:43 — REGISTRATION (before the runs, NOT yet run), prepared while Jonathan is away; both for his check this evening
**(a) Held-out read of SFT(Label) + GRPO(Reward) with the Together AI prices, seeds 18 and 19 (trained 26 Dec).** Why: this recipe has the highest validation reward so far on HotpotQA and needs three seeds read to be a row of the main results (decisions of 26 Dec). Files: `heldout_store_27Dec.py` (sha bc8ead44bf74) = `heldout_store_26Dec.py` (fda0cfcb9d4a) with one change, two routers added to its table; `heldout_readout_27Dec.py` (sha 441618e1cfff) = `heldout_readout_26Dec.py` (c121a22e12ea) with one change, this recipe as three seed rows with a MEAN line; `heldout_together_27Dec.sh` (sha f9f637235512) = `heldout_together_26Dec.sh` (90f0eba9cba3) with the two scripts, the two routers and the session name `hotpotread2`. Gates, rule (0.5 threshold), accounting and prices unchanged. One held-out read per router.
Predictions: H1 both gates pass. H2 each seed's held-out accuracy is within 1.0 point of its validation accuracy (74.86, 74.68). H3 mean of the three seeds: 74.5 to 75.6 @ 65 to 72 % token price / 51 to 58 % FLOP (seed 17: 75.08 @ 68.7 / 54.5).
**(b) Validation reward of every recipe, measured the same way.** Why: decisions of 26 Dec (recipe chosen on validation among four; SFT (label) + Reward measured on validation first). File: `validation_reward_27Dec.py` (sha 56bcce99cf8b), one argument `hotpotqa` or `twowiki`. Read-only, no model, no GPU, nothing written, held-out test not touched. It loads the dataset's GRPO trainer from the helper folder (hash checked: d048e94661d8 / e6828ac8b139), sets the route costs by Together AI token price with the trainer's own lines, uses the trainer's build_rows() for the reward of the four routes of every validation question, and routes each question from the validation scores each trainer saved, by the trainer's rule (probability above 0.5). Check built in: every GRPO run must reproduce its manifest (reward within 0.0006, accuracy, mean cost), or the script stops.
Recipes compared: SFT (label); SFT (label) + Reward (Together, seed 17); SFT(Label) + GRPO(Reward) (Together; three seeds on HotpotQA, one on 2Wiki); GRPO (Reward) (Together, three seeds). Stated limit: SFT (label) is trained without a cost, and is scored here with the token-price reward like the others.
Predictions: P1 every GRPO manifest is reproduced on both datasets. P2 SFT (label) has the lowest validation reward of the four on both datasets. P3 on HotpotQA, SFT (label) + Reward is within 0.01 of SFT(Label) + GRPO(Reward) (0.6831). P4 on 2Wiki, GRPO (Reward) (0.5552 to 0.5630) stays the highest.

## 1 Jan 2027 08:1x — AMENDMENT before any run: `validation_reward_27Dec.py` v1.1 (sha 7101d0fc9bd7), replacing v1.0 (56bcce99cf8b, never run)
Why: the 2Wiki held-out read (27 Dec, logged 1 Jan) shows that the recipe with the highest training reward on 2Wiki, GRPO (Reward), costs more than always strong as reported (114.5 % by token price), and Jonathan, 1 Jan 08:09: "GRPO alone is not a good recipe for 2 wiki. So, we need to recommend SFT + reward or SFT + GRPO". The training reward charges the route strong retrieval → strong answer as always strong (100 %); the reported results charge its two weak attempts too (122.38 % by token price). A choice of recipe "on the validation reward" therefore depends on which cost is used.
Change (one addition): after the table with the training cost (with the check that every GRPO manifest is reproduced), the script prints a second table with the cost as reported: the same reward formula of the trainer, with that one route cost changed. Still read-only, no GPU, nothing written, held-out test not touched. The FIXED lines are named by route.
Not decided by Jonathan: which of the two tables decides the recipe. Claude's proposal: the reported cost, because it is the cost the paper states.
Predictions (in addition to P1 to P4 of 27 Dec, which concern the training-cost table): Q1 on 2Wiki with the reported cost, GRPO (Reward) is no longer the highest; a label-started recipe is. Q2 on HotpotQA with the reported cost, SFT(Label) + GRPO(Reward) stays above GRPO (Reward), by a larger margin than with the training cost (0.6831 against 0.6785).
