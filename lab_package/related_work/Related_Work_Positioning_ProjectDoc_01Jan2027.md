# Related Work & Positioning — Stage-Level LLM Routing (v1.1, 24 Jul 2026)

Full prose version: `Related_Work_and_Positioning_v1.docx` (delivered to user; conformal-routing update pending regeneration). This is the reference skeleton.

**The map:** two lineages converge — LLM-systems (routing/cascades/compound/TTS: which model runs which computation at what cost) × work-design (function allocation/human-AI complementarity/task economics: which agent performs which task with what oversight). Thesis = first lineage's problem solved with second lineage's logic; hence R doubles as governance.

## Tier 1 — direct parents
- **RouteLLM (ICLR 2025)** — learned query-level routers on preference data; defines PGR/APGR/CPT; best MF on MT-Bench CPT(50%)=13.4% calls, APGR 0.80, savings ≤3.66×; near-random OOD without augmentation. TAKE: mechanism + metric suite. LACK: whole-query granularity (APGR ≤ 1 structurally), no stages, no risk.
- **AgentTTS (2025)** — compute-optimal TTS for multi-stage small-model tasks; search agent ~50 trials → per-DATASET config; supplies our datasets + official EM. TAKE: arena, stage framing, data. LACK: per-dataset not per-instance (= our best-fixed ceiling, beaten +13/+7); no learning, no risk. Honest limit: their multi-sample lever richer than our binary S/W.

## Tier 2 — adjacent routing/compound
- **TRIM (2025/26)** — step-level routing in math; escalate critical steps only; ΔIBC ≤5.0 (POMDP), CPT(95%) 17–38% vs 70–95% query-level; query-level routers generalize poorly (BERT ΔIBC 0.44→−0.04 cross-bench); AutoMix weak on hard multi-step. TAKE: granularity evidence + ΔIBC + query-level-overfits finding. LACK: cost-only, math domain, no semantic stage interface (no C3 analog).
- **LLMSelector (2025)** — per-MODULE model assignment for compound systems via LLM diagnoser + monotonicity; 5–70% gains; "no LLM universally best." TAKE: module-choice-matters at frontier scale. LACK: static one-shot allocation (AgentTTS-analog ceiling), cost secondary, no risk.
- **AutoMix/cascades** — escalate-on-self-verification; weak on hard multi-step; decides DURING execution (we decide before). Own negative result: sample-agreement anti-correlates with correctness in small pools.
- **AgentProcessBench** — step-level process-quality diagnosis in tool agents; supports measurable per-stage signals; diagnostic, not allocative.

## Tier 2.5 — RISK-ADJACENT ROUTING (prior-art watch — C1 claim sharpened 24 Jul)
- **Conformal LLM Routing with Distribution-Free Safety Guarantees (ACL 2026 SRW)** — VERIFIED (fetched): learned logistic gate on embeddings + Clopper-Pearson conformal calibration → guarantees violation rate ≤ α with confidence 1−δ. Query-level, GSM8K/MMLU, Mixtral vs GPT-4. **⚠ This is risk-in-routing → the blanket claim "no prior router has risk-awareness" is TOO STRONG. SHARPENED C1 CLAIM: prior risk-aware routing = single GLOBAL tolerance α, post-hoc calibration, whole-query. None makes instance-specific, attribute-derived τ part of the LEARNED objective in MULTI-STAGE pipelines.** Complementary, not competing: conformal calibration could WRAP our router (future-work line + citation).
- **To triage in Undermind (SMU account):** PHI-GUARD compliance-aware LLM routing (TechRxiv, Feb 2026 — paywalled from sandbox); Confidence-Aware Routing (arXiv 2510.01237); Multi-Criteria Decision Framework for Enterprise LLM Routing (Information, 2026, doi 10.3390/info17060539). Triage rule per hit: (1) granularity? (2) learned? (3) risk in objective, per-instance vs global? Risk+routing hits → deep read.
- **Also verify via search: C5's negative claim** ("no prior routing on τ²-bench / MedAgentBench").

## Tier 3 — work-design lineage (EngD frame)
- **Parasuraman et al. 2000** — types (acquisition/analysis/decision/action) & levels of automation; weigh failure consequences. Router = this template made learnable; τ operationalizes failure-consequence.
- **Vaccaro et al., Nat Hum Behav 2024** — meta-analysis 106 exps: human-AI combos WORSE than best alone on average (g=−0.23; better than human alone +0.64); gains where human>AI and in creation tasks. Lesson: combination without deliberate allocation destroys value — same phenomenon as our +8-over-mixing result in model-model teams.
- **Fügener et al., Mgmt Sci 2026** — automation vs augmentation allocation; between/within-task complementarity; certainty-driven delegation validated. = management-science mirror of confidence-based routing.
- **Demirer et al., NBER 2026** — chaining theory: AI chains overturn step-level comparative advantage; adjacency raises automation odds; discontinuous reorganization. = economic backing for C3 (inter-stage effects change allocation).
- **Criteria-based HAI mode selection (HFEM 2025)** — task-attribute rubric → interaction mode; kin of Atomic Task framework; no learning/optimization.
- **MIT NANDA 2025** — enterprise GenAI pilots mostly fail on integration/workflow design, not capability. Motivation only.

## Positioning table (granularity × mechanism × objective × ceiling × governance)
RouteLLM: query · learned · quality-cost · APGR≤1 · —
AgentTTS: stage/per-dataset · search · quality-budget · best-fixed · —
TRIM/LLMSelector: step/module, static · PRM-POMDP/diagnoser · quality-cost · static ceiling · —
Conformal routing: query · learned gate + calibration · quality-cost + GLOBAL α guarantee · APGR≤1 · post-hoc wrapper
**THIS WORK: stage/per-INSTANCE · learned (SFT→GRPO, enumerated oracle labels) · quality−cost−RISK (per-instance attribute-derived τ IN the objective) · oracle APGR 2.16 measured · R as risk-adjusted metric + policy-as-code**

**Gap sentence (v1.1, conformal-aware):** no prior system makes a LEARNED, PER-INSTANCE decision at STAGE granularity with INSTANCE-SPECIFIC, ATTRIBUTE-DERIVED risk thresholds inside the optimized objective — neighbors have at most a global post-hoc risk tolerance, and the work-design literature supplies the reason instance-level risk matters.

---

## ADDED 1 Jan 2027 — Tier 2.6: risk, escalation and cost-weight prior art (read at Jonathan's request)

Status of the reading: the four risk / escalation papers were read through a web reader that returns a summary of the full text, NOT verbatim. Every detail must be checked against the PDF before it is cited in the paper. The cost-weight papers were read as search excerpts and abstracts only (TRIM from the Project file). Full notes: repository `lab_package/related_work/Risk_Routing_PriorArt_Notes_DRAFT_01Jan2027.md`.

### Four risk / escalation papers
| Paper | What it is | Trained? | Model routing / cost | Meaning of "risk" | Human |
|---|---|---|---|---|---|
| Auditing Escalation Reliability in Healthcare LLM Agents (arXiv 2610.21270) | 400 synthetic episodes; actions ANSWER / ASK_CLARIFICATION / ABSTAIN / ESCALATE; rule controller with a risk score and two thresholds | No: weights and thresholds grid-searched on an 80-episode development split, maximising a 5:1 utility (a missed escalation costs 5 × an unnecessary one; 10:1 robustness; sweep 1:1 to 20:1) | None; each model alone; no compute cost | Per-episode score, global weights; unequal cost of a missed escalation | Escalation is a label; no simulated clinician |
| Accept, Repair, or Restart (RADA; arXiv 2612.07094; co-author Pan Zhou, SMU) | Small model first; step-level and response-level risk heads; dynamic threshold gate; accept / local revision / full regeneration | Supervised (BCE, focal BCE); no RL; no cost in any loss; trade-off by a target large-model invocation rate | Gemma 4B/12B, Qwen2.5 1.5B/7B; cost in FLOPs; baselines SpecReason, STEER, COREA | Probability that a step or the answer is wrong; not severity | None |
| RACER (arXiv 2603.06616) | Post-hoc conformal wrapper around any router; outputs a set of models with P(no correct model in the set) ≤ α; null model = abstain when no model is correct | No | Whole query; seven 7–8B models; cost proxy = set size; α global | Probability of a routing error; not severity | None (abstain only) |
| RADE (arXiv 2611.11659) | Conceptual framework, no experiments: risk-adjusted cost c_i + q_r c_r + q_h c_h + Σ p_k L_k; RADE = U − λ C_RA | Nothing trained | Routing conceptual; says routing should account for severity | Priced loss per failure class and deployment profile | Review probability and cost; human accuracy not a parameter |

### Cost-weight ablations are standard practice (so a weight ablation is NOT a unique contribution)
Router-R1 (NeurIPS 2025; RL-trained LLM router, cost coefficient α ablated across datasets, evaluates on HotpotQA), RouterBench (willingness-to-pay λ), TRIM (λ in the RL objective), RouteLLM (cost threshold calibrated to the query mix), LLMRank (λ settings), "One Head, Many Models" (λ sensitivity of two reward forms), xRouter (cost-aware RL reward).

### Consequences for the claims (decided with Jonathan, 1 Jan 2027)
- "Risk-aware routing" as a phrase is taken: RADA and RACER mean the probability of an error; RADE states severity-based routing as an idea without experiments; the healthcare paper applies unequal error costs with rules. None trains a router with cost and risk inside the reward, and none routes per stage between a weak and a strong model with a risk term.
- Sharper wording for the risk claim: severity of an error by task type, inside the TRAINING REWARD of a LEARNED STAGE-LEVEL router, with escalation to a human. RADE can be cited as conceptual motivation.
- RADA (as summarised) cannot tell that the large model is also likely to fail on a given query: its gate uses only small-model-side risk. RightRoute's routing concept (confirmed by Jonathan 1 Jan 2027): weak model first; escalate only if the weak result is expected to fail AND the strong model is expected to succeed; otherwise keep the weak result, so the strong model is not executed.
- Evidence for that concept on validation (1 Jan 2027, stored results): every route fails on 18.5 % of HotpotQA and 22.2 % of 2Wiki questions; a perfect router reaches 80.99 % @ 39.9 % of always-strong cost (HotpotQA; always strong 76.76 %) and 77.75 % @ 54.2 % (2Wiki; always strong 65.75 %).
- Adopted (1 Jan 09:28): (1) the cost-weight ablation is reported as an accuracy–cost frontier per dataset, one operating point selected on validation; (2) the risk penalty is stated as a declared ratio with a sensitivity sweep, MedAgentBench only, three ratios at most; (3) "every route fails" as a trigger for escalation to a human: analysis only for this paper.
- Selection rule fixed 1 Jan 09:39: lowest validation cost among the settings whose validation accuracy is within 1 point of always strong; cost weights 0.10, 0.30, 0.50.

**Gap sentence (v1.2, PROPOSED 1 Jan 2027, not yet agreed):** no prior system trains a per-instance, stage-level router whose reward prices both the cost of each route and the severity of an error by task type, and which escalates to a stronger model or to a human only when that is expected to succeed. Neighbours treat risk as the probability of an error (RADA, RACER, conformal routing), apply unequal error costs with untrained rules (healthcare escalation audit), or state severity-based routing without experiments (RADE).
