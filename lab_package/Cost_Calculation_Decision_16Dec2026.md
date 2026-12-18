# Cost calculation — decision record (16 Dec 2026)

Status: decided by Jonathan on 16 Dec 2026 (16:01–22:19 SGT), as follow-up 3 of the supervisor meeting of 16 Dec ("token cost vs flop"). Supervisors' confirmation is requested by email (drafted 22:07; not yet confirmed). Slides: `RightRoute_Cost_Calculation_16Dec2026_11.pptx` (four slides: proposed model, prices, what routing papers use, cost per dataset).

## Decisions (Jonathan's words where quoted)
1. **Cost model** (16:12, "Below looks good"): cost of one instance = sum over all model calls of (input tokens × input price + output tokens × output price). A model call is one run of a model: a weak attempt, an escalated execution or a router decision. Symbols: Σ_k [ p_in(m_k) × n_k^in + p_out(m_k) × n_k^out ]; for our five models p_in = p_out = p(m), so the cost is Σ_k p(m_k) × n_k. p(m) is the "alpha" of the meeting.
2. **Two scenarios** (16:12): price per token of each model (primary, "used first") and model size in parameters (normalized FLOPs, the AgentTTS measure; "if needed, we can add secondary").
3. **Router cost** (21:13): "I agree that we need to add the router cost per instance and compare with always strong cost. Can we have two costs- without router and with router separately?" → report both.
4. **Reporting** (21:43): "% of always strong" is how results are shown after the experiment; it is not part of the cost model.
5. **Retrain** (22:02): "I think we should retrain and compare real price with normalized FLOP." Routers are to be retrained with the price per token in the reward and compared with the current routers (trained with normalized FLOPs). Not to be put to the supervisors as a question.
6. **Why price although the models run on lab and school GPUs** (22:18): "I am using lab and school GPU. so, I am not paying. But, I agree that we need to use cost because my research is applied AI." Paper wording proposed: all models were run on local GPUs; cost is computed from measured tokens priced at public per-token rates; normalized FLOPs are also reported for deployments on owned hardware.
7. **Sources** (21:48–22:12): cite the real sources of each price; Together AI's own site is not cited as a source because its pricing page no longer shows these models. In the email the sentence naming Together AI was removed at Jonathan's request; the slides keep the provider's name in the subtitle and footer of the price slide.

## Prices (USD per million tokens; input = output)
| Model | Role | Source 1: AgentTTS, Appendix A.3, Table 10 | Source 2: price listing |
|---|---|---|---|
| Qwen2.5-1.5B | Router (HotpotQA, 2Wiki, MedAgentBench, GPAgentBench) | not in the paper | 0.10 (pricepertoken.com, Together AI row, updated 15 Dec 2026) |
| Qwen2.5-7B | Weak: retrieval (HotpotQA, 2Wiki); all stages (MedAgentBench, GPAgentBench) | 0.30 | 0.30 (cloudprice.net, Together AI row, data of 15 Dec 2026) |
| Qwen2.5-72B | Strong: same stages | 1.20 | 1.20 (cloudprice.net) |
| Llama-3.2-3B | Weak: answering (HotpotQA, 2Wiki) | 0.06 | 0.06 (cloudprice.net) |
| Llama-3.1-70B | Strong: answering (HotpotQA, 2Wiki) | 0.88 | 0.88 (cloudprice.net) |

Ratios: Qwen 72B / 7B = 4.0 by price (10.3 by model size); Llama 70B / 3B = 14.7 (23.3); router / Qwen 7B = 0.33 (0.21). The four larger models are marked deprecated on cloudprice.net. AgentTTS Sec. 4.1: consumers care about price per million tokens, researchers about FLOPs; "we adopt inference FLOPs as the primary cost metric"; Table 10 is its price alternative. 2Wiki roles are assumed equal to HotpotQA (not confirmed); GPAgentBench roles from the design note of 25 Nov.

## What routing papers use (checked 16 Dec against the paper text)
FrugalGPT: API price, input and output priced separately, plus fixed fee. RouterBench: dollar cost per token. R2-Reasoner: API cost in US cents, local models free. AutoMix: units from the price ratio (1 vs 60/100/200), verification charged, router "negligible". RouteLLM (ICLR 2025): share of calls to the strong model; router overhead reported separately (at most 0.4 % of GPT-4 cost). Hybrid LLM (ICLR 2024): share of queries to the small model; router latency separate. TRIM: strong-model generated tokens. AgentTTS: normalized FLOPs. No paper puts the router's cost in its headline figure. Venues confirmed only for RouteLLM and Hybrid LLM.

## Figures so far — estimates, not results
- HotpotQA worked example, one average question (retrieval 11,520 input measured + 128 output; answering 850 / 330 input + 64 output), price per token, % of always strong: always weak 24.8; weak retrieval + strong answering 30.0; strong retrieval + weak answering 97.7; weak first, escalate answering only 30.4; escalate retrieval only 122.1; escalate both 124.6. Weak first saves cost only while retrieval is escalated on fewer than about 77 % of questions.
- MedAgentBench: always weak 18.7 % → 48.1 % of always strong (exact conversion, factor 2.57); RightRoute about 37 % → about 65 % (estimate; needs the weak/strong token split per run).
- Router cost, estimated from the router prompts and stored counts, not measured: HotpotQA about 1.4 % of always strong (about 2,000 tokens per question); MedAgentBench about 1 to 2 % (upper bound about 6 %).

## Corrections recorded
- HotpotQA cost in existing results uses AgentTTS's fixed cost per call (Table 5; 2,048 retrieval tokens stated, 11,520 measured), not measured tokens.
- The HotpotQA router charge of 3.5–3.6 points on earlier slides (70.8 % → 74.3 %) was an assumed, deliberately high figure (33 units), not a measurement.
- MedAgentBench AI cost today excludes the router's calls (verified in code).

## Open
- Supervisors' confirmation that price per token is the primary measure, with normalized FLOPs as the comparison.
- Retraining: per-instance cost tables under price from stored tokens (read-only script); one trainer change (cost term reads the new table) for Jonathan's line-by-line validation; registration with predictions; three checks; MedAgentBench first (GRPO, two routers, seeds 17, 18, 19). HotpotQA needs measured tokens for both scenarios.
- Measure router tokens on the lab (read-only) to replace the estimates.
- Deck slide 1 still says "To decide: report with the new cost and state this, or retrain" — to change to the retraining plan.
- Archived copy of Together AI's 2025 pricing page; venues of the arXiv-cited papers; 2Wiki model roles.
- Meetings proposed in the email (not confirmed): Prof. Pan, 12 noon, Wed 23 Dec; both supervisors on Wed 6 Jan in place of 30 Dec.

## Addendum 16 Dec 2026, 23:15 SGT — price source: several providers in place of the single Together AI table
Decided by Jonathan (23:05–23:15): "this looks good. I agree" (range across providers and break-even ratio); "we can't get price from Together AI. So, it shouldn't be the primary table"; "we have to use both price and FLOP for HotpotQA"; "yes, please" (register the multi-provider rule). The single Together AI table is no longer the primary price table. NOT yet told to the supervisors, who received the Together AI table by email at about 22:43.

### Why
- Measured on MedAgentBench (re-costing run, 23:00): by price at Together AI's ratio of 4.0 the option A runs cost 64.9 to 74.4 % of always strong alone without the router (68.1 to 79.6 % with the router at every stage), against 40.2 to 46.0 % by model size.
- Together AI's prices are the last prices of retired models; its ratio for the Qwen pair (4.0) is the smallest among providers listing both models, because its 7B price (0.30) is high for the model's size (0.043 per billion parameters against 0.020 for Llama-3.2-3B at the same provider; Llama-3.1-8B is 0.18 in AgentTTS Table 10; other providers list the 7B at 0.04 to 0.20).
- Both datasets depend on the Qwen pair where the cost is (all of MedAgentBench; retrieval, about 97 % of the cost, on HotpotQA).

### Rule (proposed by Claude 23:15; details to be confirmed by Jonathan before any cost is computed with it)
1. Providers: every provider that lists both models of a pair on the listing sites as of 16 Dec 2026; resellers that only pass on other providers' prices (OpenRouter) are left out.
2. The cost of each policy is computed at each provider's own input and output prices, so every figure uses a ratio that a provider really charges. No median of prices per model (it mixes providers: with the prices found it gives a Qwen ratio of about 2.8, or 4.7 without OpenRouter).
3. Reported: the median over providers as the central figure, always with the lowest and highest; the cost by FLOPs (model size x measured tokens) beside it; the break-even price ratio. Without and with the router.
4. Router (Qwen2.5-1.5B): 0.10 per million tokens at every provider (the one consistent figure found; Fireworks lists 0.20), stated as an assumption.
5. HotpotQA and 2Wiki need all four models at one provider; MedAgentBench and GPAgentBench need the Qwen pair only.

### Prices found on 16 Dec 2026 (USD per million tokens, input / output; third-party listing sites; to be verified on two sites before use)
| Provider | Qwen2.5-7B | Qwen2.5-72B | Ratio | Llama-3.2-3B | Llama-3.1-70B | Ratio (input) |
|---|---|---|---|---|---|---|
| Together AI | 0.30 / 0.30 | 1.20 / 1.20 | 4.0 | 0.06 / 0.06 | 0.88 / 0.88 | 14.7 |
| Fireworks | 0.20 / 0.20 | 0.90 / 0.90 | 4.5 | 0.10 / 0.10 | 0.90 / 0.90 | 9 |
| Novita | 0.07 / 0.07 | 0.38 / 0.40 | about 5.4 | 0.03 / 0.05 | not found | — |
| DeepInfra | 0.04 / 0.10 | 0.288 / 0.32 | 7.2 input, 3.2 output | 0.02 / 0.02 | 0.40 / 0.40 | 20 |
Others for the Llama pair only: Amazon Bedrock 0.15 / 0.72 (4.8); Hyperbolic 0.12 in, 0.30 out for both models (1.0). By model size: Qwen 10.3, Llama 23.3.
Conflicts between sites, unresolved: Together AI Qwen2.5-7B 0.30 (cloudprice.net, pricepertoken.com) against 0.15 (llmreference.com, refreshed 7 Oct 2026); DeepInfra Qwen2.5-72B 0.288 / 0.32 against 0.36 / 0.40; DeepInfra Qwen2.5-7B shown as active on one site and retired November 2025 on another. Most of these models are marked deprecated.

### Other points recorded
- AgentTTS is arXiv 2508.00890 (August 2025 by its number, not verified on the paper); its Table 10 prices equal the Together AI listings of 15–16 Dec 2026.
- HotpotQA under price (estimate, not measured): about 90 % of always strong for SFT (label) + Reward and about 100 % for GRPO (Reward) at a ratio of 4.0, from an inferred retrieval-escalation share of 65 to 75 %. A read-only re-costing script for HotpotQA is the next step; open choice for its FLOP column: measured tokens (recommended) or AgentTTS's fixed cost per call.
- Interpolated, not measured: option A, AI -> Human -> AI, seed 17 at about 68 % (ratio 4.5), 62 % (5.4), 53 % (7.2) of always strong alone.

## Addendum 17 Dec 2026, 10:17 SGT — recent prices are primary; AgentTTS Table 10 is a reference only
Decided by Jonathan (10:16–10:17): "If we want to use price, let's use recent prices"; "AgentTTS price should be just reference. Let's use recent prices as primary".
- Primary source: prices on the price listing sites, as of a stated date (first pass: 15–17 Dec 2026). AgentTTS Appendix A.3, Table 10 is kept as a cross-check in a footnote, not as the basis.
- No price was read on Together AI's own site (it no longer lists these models); "Together AI" in earlier notes names the provider whose price a listing reports.
- Not accepted on the evidence so far: 0.15 for Together AI's Qwen2.5-7B (one site, no model identifier, against 0.30 on two sites and in AgentTTS Table 10); recorded as an unresolved conflict.
- Proposed scenarios (Claude, 16 Dec 23:25; not yet confirmed): reference price and lowest listed price per model, the median over providers, FLOPs beside them, and the break-even ratio.
- Next step: a verification pass, delivered as an Excel file for Jonathan's checking: one row per model and provider with input and output price, two sites and their dates, whether they agree, and whether the model is still offered. No cost is computed from these prices before he has chosen the providers.
- Correction of fact recorded: AgentTTS is arXiv 2508.00890 (August 2025 by its number), about 16 months old, not more than two years.

## Addendum 17 Dec 2026, 10:35 SGT — price table: Fireworks' size-based serverless rates; Together AI not used
Decided by Jonathan (10:20–10:35): "I think we should select either Fireworks or Together AI. if both are reliable, I lean toward to cheaper option"; "If Together AI doesn't provide five models, it shouldn't be our choice." Recorded as: the cost by price uses Fireworks' published serverless rates by model size. This supersedes the multi-provider median rule proposed on 16 Dec (23:15), which was never confirmed.

### Prices in use (USD per million tokens, input = output)
| Model | Size class | Price |
|---|---|---|
| Qwen2.5-1.5B (router) | less than 4B | 0.10 |
| Qwen2.5-7B (weak) | 4B to 16B | 0.20 |
| Qwen2.5-72B (strong) | more than 16B | 0.90 |
| Llama-3.2-3B (weak) | less than 4B | 0.10 |
| Llama-3.1-70B (strong) | more than 16B | 0.90 |
Ratios: Qwen 72B / 7B = 4.5 (model size 10.3); Llama 70B / 3B = 9 (23.3); router / Qwen 7B = 0.5 (0.21).

### Evidence (checked 17 Dec 2026, through stored copies of the pages, the latest dated 16 Dec 2026)
- Fireworks, docs.fireworks.ai/serverless/pricing: "For any text or vision model not listed individually, pricing is set by parameter count and architecture"; less than 4B 0.10, 4B to 16B 0.20, more than 16B 0.90; "These size-based prices apply uniformly to input and output". The listing sites show the same figures for these models (one site shows 0.20 for the router, which the size rule contradicts).
- Fireworks' model pages for Qwen2.5-1.5B, -7B, -72B and Llama-3.2-3B: state "Ready", "Serverless: Not Supported" (dedicated GPUs only); the Llama-3.1-70B page says "Not Supported" and, in its FAQ, "Serverless is available at $0.90 per million tokens". So Fireworks does not sell these five models per token today; the rates are those for models of the same size.
- Together AI: none of the five models is in its serverless model list; its pricing documentation lists none of them and has no size rule. Its last prices (0.30, 1.20, 0.06, 0.88; router 0.10 on one site) exist only on third-party sites and in AgentTTS Table 10.
- Verification workbook: RightRoute_Price_Verification_17Dec2026.xlsx (45 model-and-provider rows, four listing sites).
- Wording proposed for the paper: "Each model is priced at the provider's published serverless rate for its size class (Fireworks, December 2026): USD 0.10 per million tokens under 4B parameters, 0.20 from 4B to 16B, and 0.90 above 16B. These models are no longer offered per token by the provider; the rates are those that apply to models of the same size."
- Withdrawn: the DeepInfra ratio of 7.2 given on 16 Dec (its prices conflict; the ratio could be 2.4 to 9); Claude's statement of 17 Dec 10:26 that Fireworks' pricing page "settles the reliability question".

### Open
- The measured MedAgentBench costs of 16 Dec use the earlier prices (ratio 4.0); the re-costing script needs the new price table (a small change, for validation) and a rerun.
- The supervisors received the Together AI prices on 16 Dec; they have not been told of the change, nor of the two corrections (48.1 % -> 59.2 %; router about 1 to 5 %).
- Jonathan to open the Fireworks pricing page and one model page himself before the wording goes into the paper.

## Addendum 17 Dec 2026, 10:39 SGT — AgentTTS prices are not shown or used
Jonathan (10:37–10:39): "We can refer to AgentTTS paper, but we shouldn't use price from AgentTTS paper"; "please don't include price in the AgentTTS paper". The deck (RightRoute_Cost_Calculation_V6.pptx) shows no price from AgentTTS Table 10 and no Together AI row; the paper is cited only for the cost measure it uses (normalized FLOPs) and for its remark that consumers care about the price per token. Summary agreed: of the providers checked, only Fireworks has a published per-token rate covering all five models (by size class); Together AI's own site has no price for any of them.

## Addendum 17 Dec 2026, 13:19 SGT — reporting rule: both cost measures in every comparison
Decided by Jonathan (13:18–13:19): "we can use both price and cost in the comparison table because price will vary but FLOP will remain"; "We can use 'Accuracy @ FLOP cost and Price'". Every result is written as accuracy @ cost by model size (FLOPs) and cost by price, for example "74.67 @ 45.3 % | 64.9 %". Proposed details, to confirm: both costs as % of always strong alone on the same instances; the order (FLOPs first, price second) stated once in the table header; the price column dated (Fireworks rates, Dec 2026); router cost shown as a separate with-router figure.
Also recorded 17 Dec 13:16: Jonathan's concern that on HotpotQA the method may cost more than always strong by price at similar accuracy. Break-even for the retrieval stage: escalation share below 1 - (weak price / strong price) = 78 % at 0.20 / 0.90 (90 % by model size); the current routers are inferred to escalate retrieval on 65 to 75 % of questions (not measured). Plan: read-only re-costing of the stored HotpotQA runs first, then decide the retraining. Claude's statement of 16 Dec that 2Wiki has no runs is to be checked (the repo has a 2Wiki folder with training and read-out scripts).

## Waiting list (17 Dec 2026, 13:21 SGT) — HotpotQA with the cost by price
Jonathan: "can we put HotpotQA experiment with price into the waiting list?" Added. Not started; no code yet. Order:
1. Read-only re-costing of the stored HotpotQA runs (cost by FLOPs and by price, with measured tokens; router cost; share of questions where retrieval is escalated). No GPU.
2. HotpotQA retraining with the cost by price in the reward (Fireworks rates: Qwen 7B 0.20 and 72B 0.90 for retrieval; Llama 3B 0.10 and 70B 0.90 for answering). Needs a trainer change for validation, a registration with predictions and the three checks; to start after the nine MedAgentBench price runs launched at 13:13 (the launch script waits for free GPU memory).
Open before step 2, to be confirmed by Jonathan one by one: cost basis (measured tokens or AgentTTS's fixed cost per call); recipe (GRPO (Reward) assumed); seeds (17, 18, 19 assumed); which runs may read the held-out test.

## Addendum 18 Dec 2026 10:22 — reporting format (Jonathan)

"I think we should have below items for the cost: FLOP With router / Price With Router. Basically Accuracy @ FLOP cost(with
router) / Price (with router)." With three seeds: one such line per seed.
Both costs include the router's own calls and are stated as % of always strong alone. This replaces the 17 Dec format in the
results tables (which showed the cost without the router, the router separately). The cost without the router stays in the data
files for checking.

## Addendum 18 Dec 2026 10:23 — summary and supporting tables (Jonathan: "I agree on the mean.")

Summary table: mean over the three seeds of accuracy @ FLOP cost / price (both with router), with the range in brackets; caption
states "three seeds". Supporting table: one line per seed in the same format. No best-seed figure in the summary (his 10:22
proposal to show the best result was replaced by the mean after discussion).

## Addendum 18 Dec 2026 10:41 — ablation: cost measure used in training (Jonathan)

"We have ablation experiment with two different training recipes. We should record this and add into ablation study."
Ablation recorded: the same method (GRPO (Reward), two routers, option A) trained with the cost by FLOP in the reward against
trained with the cost by price in the reward; MedAgentBench, held-out test (150), three seeds, measured 18 Dec (re-costing v2,
output cost_tables_price_v2_18Dec). Mean of three seeds, accuracy @ FLOP cost / price, both with router, % of always strong:
- all AI: trained on FLOP 60.67 @ 46.2 / 60.1; trained on price 60.67 @ 45.5 / 57.1.
- AI → Human → AI: trained on FLOP 70.00 @ 44.9 / 69.6; trained on price 63.56 @ 40.5 / 69.0.
- AI → Human → Human: trained on FLOP 74.45 @ 43.7 / 66.0; trained on price 74.22 @ 43.7 / 59.2.
Open (his proposal, 10:41, not decided): in the main table, take the FLOP figure from the router trained on FLOP and the price
figure from the router trained on price.

## Addendum 18 Dec 2026 10:46 — summary table format (Jonathan, decided)

"Let's follow my alternative because we can show all information in one table. with three seeds, we can have supporting table.
RightRoute, all AI 60.67 / 60.67 @ 46.2 / 57.1"
Summary cell: accuracy trained on FLOP / accuracy trained on price @ FLOP cost / price, mean of three seeds. The first accuracy
and the FLOP cost are from the router trained with the cost by FLOP; the second accuracy and the price are from the router trained
with the cost by price; both costs with router, % of always strong. Supporting table: the same cell per seed. This replaces the
10:29 single-accuracy cell and settles the 10:41 proposal. Consequence: every result reported in this format needs both trainings.
Claude's recommendation (one router per row, the other training in the ablation) was not taken.
MedAgentBench, held-out test (150): always strong 54.00 / 54.00 @ 100 / 100; all AI 60.67 / 60.67 @ 46.2 / 57.1;
AI → Human → AI 70.00 / 63.56 @ 44.9 / 69.0; AI → Human → Human 74.45 / 74.22 @ 43.7 / 59.2.

## Addendum 18 Dec 2026 10:55 — Prof. Pan's reply to the 16 Dec email (pasted by Jonathan)

"The formulation of input tokens × input price + output tokens × output price is correct. But from your provided price, it seems
that there is only one price, such as Qwen2.5-7B 0.30, Qwen2.5-72B 1.20, Llama-3.2-3B 0.06, Llama-3.1-70B 0.88. So 0.3 in
Qwen2.5-7B denotes both input price and output price? Please clarify. I suggest reporting the cost with router, since your router
is already very big. The reason why previous methods ignore router may be their router is small. So please consider this factor.
From your slides, it is not so clear for me: which one is your method?"
Meetings: 12 noon Wednesday 23 December, at his office; he is available Wednesday 6 January.
Status after this reply: cost formulation confirmed; cost with router requested (already the reporting rule since 18 Dec 10:22).
To answer: (1) one price = input and output price; (2) which rows in the slides are our method. Not addressed in his reply:
whether normalized FLOPs stay as the comparison measure. The price-trained runs were treated as provisional until this reply.

## Addendum 18 Dec 2026 18:06–18:08 — routing method and training recipes (Jonathan)

"I think all training recipes should follow the routing method, but training recipes such as SFT, GRPO, etc can be different."
"I think all are following routing method. What is RightRoute recipe?"
Rule for slides and paper: RightRoute is the routing method (weak model first at every stage; a router keeps the result or
escalates the stage; at most two executions per stage). Every training recipe follows it; recipes differ only in how the routers
are trained. No recipe is called "the RightRoute recipe"; GRPO (Reward) is described as the recipe used for the main results.
Known gap, stated to Jonathan: the HotpotQA trainers charge the route with both stages escalated as always strong alone in the
reward (100 %), while the method and the reported cost count the weak executions too (108.6 % by FLOP, 119.7 % by price).

## Addendum, 18 Dec 23:25 – 19 Dec 00:18 — price source: Fireworks withdrawn, Featherless results (findings, no decision yet)

**Why.** Prof. Pan's second email (18 Dec): the Fireworks rates are size-class list rates, but all five models show "Serverless: Not Supported" on Fireworks (dedicated GPU only), so they cannot be bought per token there. He found Featherless, asked for (1) a recalculation of the existing results with Featherless prices including the router, no retraining; (2) accuracy and cost of always strong, always weak and other baselines in the same table; (3) FLOP- and Fireworks-based results kept as supplementary.

**Rule stated by Jonathan (19 Dec 00:07–00:16).** A provider qualifies when its OWN website says the model is sold per token, with a price; country limits are to be reported; one provider (two at most) must cover all five models.

**Provider search (four passes + deep search; report `Per token providers for five models`, 19 Dec).** Only Featherless publishes a per-token price for all five. The 1.5B model decides it: no other provider publishes a price for it (packet.ai Token Factory lists it live, without a price, and none of the other four). DeepInfra: four at most (72B 0.36/0.40, Llama-3B 0.012/0.024, Llama-70B 0.23/0.40 on its pages; Qwen2.5-7B 0.04/0.10 on its model page but absent from its pricing page — unresolved). SiliconFlow: Qwen 7B 0.05/0.05 and 72B 0.59/0.59 only. Novita, Together, Nebius, Alibaba, Groq, Cerebras, SambaNova have retired one or more of the models. No Singapore restriction found for the passing providers (terms of service only; no purchase tested). Our own router (1.5B + adapter) could be served per token only by Featherless, as merged public weights.

**Featherless prices (USD per million tokens, input / output; model pages read 18 Dec).** Qwen2.5-1.5B 0.04 / 0.08; Qwen2.5-7B 0.17 / 0.20; Qwen2.5-72B 0.37 / 0.40; Llama-3.2-3B 0.0509 / 0.335; Llama-3.1-70B **0.72 / 0.72 on a page copy of 3 Dec, 2.88 / 2.88 on a copy of 13 Nov — UNRESOLVED, to be read on the live page.**

**MedAgentBench, held-out test (150), exact match, mean of three seeds — MEASURED on the lab 18 Dec 23:55** (`medagentbench/reprice_featherless_18Dec.py`, sha 21ba80cf4ac9, read-only on `cost_tables_price_v2_18Dec/cost_tables.json`). AI cost with router, % of always strong; Featherless as a range (all weak/strong tokens at the input price to all at the output price, because the cost table stores one token total per model):

| Setting | Router trained on | Accuracy | FLOP | Fireworks | Featherless |
|---|---|---|---|---|---|
| Always strong | – | 54.00 | 100 | 100 | 100 |
| Always weak | – | 12.00 | 23.0 | 52.6 | 108.8 to 118.4 |
| All AI | FLOP | 60.67 | 46.2 | 60.1 | 84.7 to 88.8 |
| All AI | price | 60.67 | 45.5 | 57.1 | 77.2 to 80.6 |
| AI → Human → AI | FLOP | 70.00 | 44.9 | 69.6 | 113.5 to 120.9 |
| AI → Human → AI | price | 63.56 | 40.5 | 69.0 | 120.0 to 128.6 |
| AI → Human → Human | FLOP | 74.45 | 43.7 | 66.0 | 105.4 to 112.0 |
| AI → Human → Human | price | 74.22 | 43.7 | 59.2 | 86.2 to 90.7 |

Cause: always weak uses 3,619,662 weak tokens against 1,528,002 strong tokens for always strong (2.37 times), and a weak token at Featherless costs 46 to 50 % of a strong one. "Price" in the second column = trained with the Fireworks ratio, not with Featherless prices.

**HotpotQA, held-out test (1,481), lenient, seed 17, 0.5 threshold** — arithmetic on the measured route shares with the AgentTTS token counts per call (retrieval 2,048 + 128, answering 256 + 64) (`hotpotqa/reprice_featherless_hotpotqa_18Dec.py`); reads about 1 point above the stored-cost method. Cost with router, % of always strong:

| Recipe | Trained on | Accuracy | FLOP | Fireworks | Featherless, Llama-70B at 2.88 | at 0.72 |
|---|---|---|---|---|---|---|
| SFT (label) | – | 69.89 | 48.2 | 62.1 | 57.0 | 79.5 |
| SFT (label) + Reward | FLOP | 74.34 | 50.6 | 64.6 | 77.6 | 86.2 |
| SFT (label) + Reward | price | 74.54 | 52.2 | 66.3 | 81.9 | 88.5 |
| SFT(Label) + GRPO(Reward) | FLOP | 74.27 | 50.7 | 64.8 | 78.5 | 86.5 |
| SFT(Label) + GRPO(Reward) | price | 74.88 | 53.4 | 67.5 | 92.1 | 91.8 |
| GRPO (Reward) | FLOP | 74.21 | 54.8 | 68.9 | 96.3 | 93.9 |
| GRPO (Reward) | price | 75.89 | 68.0 | 82.1 | 103.4 | 105.6 |
| Always strong | – | 76.77 | 100 | 100 | 100 | 100 |

**HotpotQA fixed routes — MEASURED on the lab 19 Dec 00:13** (`hotpotqa/fixed_routes_heldout_18Dec.py`, sha 6f9ec88df9d3; a fixed route is charged its two models only, no router). Accuracy @ FLOP / Fireworks / Featherless at 2.88 (script output) / at 0.72 (same arithmetic, not from the script): always weak 50.30 @ 8.6 / 19.7 / 23.6 / 39.3; weak retrieval + strong answer 64.01 @ 20.7 / 31.6 / 74.9 / 58.1; strong retrieval + weak answer 61.78 @ 87.9 / 88.2 / 48.7 / 81.1; always strong 76.77 @ 100. At least one route correct: 81.50 %.

**Corrections recorded.** (a) Fireworks was presented by Claude as "the provider that lists all five"; the models are not sold serverless there. (b) DeepInfra and Novita were listed from trackers as covering four models; the trackers are stale. (c) The Featherless Llama-3.1-70B price of 2.88 came from an older page copy.

**Open, for discussion with Prof. Pan (no decision taken):** which Llama-3.1-70B price is live; retraining the routers with Featherless prices; reporting total cost including failure and doctor cost for the human-escalation settings; a sensitivity table (SiliconFlow, DeepInfra) and the break-even price ratio; the "weak not first" variant.

**Decision (Jonathan, 19 Dec 00:22):** where two readings of a provider price exist, take the most recent one, provided the provider's website says the model is sold. Featherless Llama-3.1-70B = 0.72 / 0.72 (page copy of 3 Dec 2026); the 2.88 column is dropped. Scripts updated: `hotpotqa/reprice_featherless_hotpotqa_18Dec.py`, `hotpotqa/fixed_routes_heldout_18Dec.py` (v1.1). Also (00:19): no retraining now; the decision on next steps is Jonathan's with Prof. Pan's advice.

**Decision (Jonathan, 19 Dec 00:23), replacing the 00:22 entry on the Llama price:** use the Featherless price table that Prof. Pan sent (18 Dec): Qwen2.5-1.5B 0.04 / 0.08; Qwen2.5-7B 0.17 / 0.20; Qwen2.5-72B 0.37 / 0.40; Llama-3.2-3B 0.0509 / 0.335; Llama-3.1-70B 2.88 / 2.88. The two HotpotQA scripts are restored to 2.88 (fixed_routes sha 6f9ec88df9d3, the version run on the lab). Explanation of the two readings: Prof. Pan's link is the listing `meta-llama/Llama-3.1-70B-Instruct` (2.88); the 0.72 reading came from a different listing, `meta-llama/Meta-Llama-3.1-70B-Instruct` (page copy of 3 Dec). Featherless appears to carry both. Our code names `meta-llama/Llama-3.1-70B-Instruct` (one mention in the repo; the model actually loaded on the lab is not re-checked here).
