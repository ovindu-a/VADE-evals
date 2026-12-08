# Paper claims audit — 24 October 2026

**Recommendation:** build the mechanism paper around **causal separation of entity transport, question selection, and attribute-selective answer computation**, with cross-modal activation transfer as a central experiment. Keep the benchmark paper centered on **measuring selective control without confusing it with entity substitution or representation damage**. The evidence supports these bounded accounts much better than a universal, question-independent, ten-head factual-recall circuit.

This review inspected both repositories, the VADE manuscript, scoring and intervention code, major experiment reports, cross-model pipeline summaries, and selected raw results. It is not a claim that every file or every run was individually validated. VADE-evals/results contains 707 JSON and 284 JSONL files; VADE/results contains 183 JSON and 176 JSONL files. Many are repeated configurations, smoke tests, partial runs or derived summaries rather than independent experiments.

**Verification levels used below:** “recomputed” means aggregated from local row outputs during this review; “saved summary” means inspected machine-readable results or their accompanying run report; “report only” means the raw run is absent locally; “manuscript only” means the table is available but the corresponding full experiment corpus is not. No GPU inference was performed. Existing experiments and manuscripts were not modified.

The accompanying `audit_results.py` reproduces 17 prediction-file rescoring checks with VADE's current scorer, cross-modal row aggregation, composition counts and bootstrap intervals, and dataset split checks. `audit_results.json` contains those results and hashes of the main rescoring inputs. `audit_draft_tables.py` extracts the manuscript's 16 attribute tables into `draft_tables.json`; extraction does not validate their experimental provenance.

## 1. Claims to lead with

### A. A small set of heads is a dominant entity-transfer pathway on Qwen2.5-VL-7B flags

**Suggested wording:** “Ten attention heads selected on training countries support strong transfer of factual answers on unseen countries. Their ablation substantially reduces factual accuracy, whereas block-matched random-head ablations have little effect.”

**Recomputed, full generated-answer matching:**

| Attribute | Held-out consensus heads: cause | Random heads: cause | Consensus heads: isolation |
|---|---:|---:|---:|
| Capital | 98.0% | 0.0% | 2.5% |
| Currency | 72.2% | 0.0% | 0.9% |
| Language | 93.8% | 2.2% | 1.7% |
| Calling code | 95.4% | 0.0% | 2.5% |

Source: `results/tier3/head_swap_vade_heldout/{heads_heldout,random_heads_heldout}.jsonl`. Each target has 14,052 scored rows; cause counts are 3,600 capital, 3,564 currency, 3,288 language, and 3,600 calling-code rows. Both source and base span 25 test countries. Selection used 59 training countries and recovered common10. The patch depth and candidate window were chosen earlier using the broader dataset; this is held-out **head ranking**, not a fully nested discovery pipeline.

The very low isolation is meaningful: these installations change multiple facts. They demonstrate entity-like transfer, not selective attribute editing.

The saved ablation summary gives clean accuracy 88.69%, common10 zero-ablation 38.10%, and five block-matched random sets 87.35–89.58% (`results/tier3/vrh_mover_random/summary.json`). Thus the drop is 50.60 percentage points, compared with at most 1.34 points for those random sets. Language remains at 75.6% under common10 ablation, so the heads are not the exclusive route.

**What to avoid:** “10 of 784 heads carry 95% of all factual knowledge.” Discovery searched an 84-head window, and success varies substantially across facts. The older 88.5% versus 93.0% macro-average covers only capital, currency and calling code. Head installations replay donor activations during decoding; the full-image comparator is a prefill patch. Their ratio is an operational comparison, not a mediated fraction of the model's computation.

**Uncertainty:** 2,000 source-country bootstrap resamples give approximate intervals of 94.3–100.0% for capital, 57.8–85.0% for currency, 83.8–99.5% for language, and 89.0–99.0% for calling code. Base-country intervals are narrower. These are separate one-role cluster bootstraps, not a complete correction for crossed source/base dependence. Thousands of pair/template rows must not be presented as thousands of independent entities.

### B. The image-selected movers support direct cross-modal activation transfer

**Suggested wording:** “On flag factual recall, untransformed mover-head activations from a text-named donor can replace activations in an image-conditioned recipient, with transfer comparable to an image-conditioned donor at the answer-divergence token.”

**Recomputed from `results/text_entity_contrast/flags_crossmodal/crossmodal_rows.jsonl`:**

| Recipient | Same-modality donor | Cross-modality donor | Eligible rows |
|---|---:|---:|---:|
| Image | 211/230 = 91.7% | 211/230 = 91.7% | 230 |
| Text | 211/232 = 90.9% | 206/232 = 88.8% | 232 |

Random-head installs give zero eligible-row transfer. Cross-modal self-donor controls preserve the base token on 99.1% of image rows and 100% of text rows (saved summary). Norm matching does not improve transfer.

**Critical metric qualification:** this is a **divergent-token readout**, not full-answer generation accuracy. The common gold prefix is appended before comparing the first differing answer token. The implementation documents why: calling codes can share an initial whitespace token, making ordinary first-token accuracy meaningless. See `methods/circuit_common.py`, module documentation and `readout_metrics`.

“Identical” is too strong even for the image arm: the two donors have equal aggregate accuracy but disagree on four rows, with two wins each. The text arm has 11 disagreements, eight favoring same-modality and three favoring cross-modality. Similar sample accuracy is not a statistical equivalence test.

This supports **functional interchangeability at specified heads, task and readout**. It does not establish that all entity representations are modality-invariant. Report centered cosine/top-1 retrieval as supporting evidence, not as the main causal result. Near-zero average different-country cosine after centering is not an independent null test.

Brands and celebrities have saved cross-modal runs, but with weaker entity-specific top-8 sets and roughly 30–47% transfer. Cross ≈ same there is useful, but should not be described as a replication of 92% transfer. A common10 comparison with matched full-answer decoding remains an important follow-up.

### C. Entity and question information can be composed through distinct head sets on flags

**Suggested wording:** “Combining entity-donor mover outputs with question-donor relation-head outputs produces the composed answer on 78.8% of eligible flag trials, while random-head composition produces no composed answers.”

Recomputed from `results/circuit_compose/flags/rows.jsonl`:

- All generated trials: 569/768 = **74.1%** composed-answer matches.
- Eligible trials with distinct answer labels: 432/548 = **78.8%**.
- Saved eligible controls: movers alone produce the entity-swapped answer 91.8%; routers alone produce the question-swapped answer 85.6%; target-window installation produces the desired answer 92.2%; random composition 0%.
- The newly computed base-country bootstrap interval is 75.0–82.7%; the source-country interval is 74.5–83.2%.

This is stronger evidence of functional separation than overlapping head rankings or linear probes. Explain the operation explicitly: the recipient originally answers C's question X; the intervention asks the model to produce B's answer to question A.

**Boundary:** sparse composition does not currently generalize convincingly. The saved brands result is 0/112 eligible trials, despite 82.1% target-window transfer. The celebrity run report gives 15.6% on 64 eligible trials in a partial run. Weak entity-specific mover sets are a plausible explanation, not an established resolution. Do not omit these failures or assert that the same 18-head decomposition works across domains.

The original eight-router result also differs between first-token and full-answer success (about 87% versus 58%). Wider-window reranking can select downstream consequence heads, so specify the precise head set and discovery window in every table.

### D. Attribute-selective interventions are much more effective at late MLPs than at mover heads

**Suggested wording:** “Under the tested readout-derived intervention family, late answer-position MLP neurons support substantially more selective factual control than the entity-transport heads.”

This is one of the strongest results in VADE-evals because the **same basic analysis and edit construction** is applied at two sites. Current-scorer results recomputed from saved predictions:

| Target | Head readout edit: cause / iso | MLP 23–26 readout edit: cause / iso | MLP isolated edit: cause / iso |
|---|---:|---:|---:|
| Capital | 93.9 / 4.1 | 91.9 / 76.0 | 62.5 / 91.2 |
| Currency | 56.7 / 3.6 | 59.4 / 78.5 | 43.9 / 94.9 |
| Language | 89.8 / 4.5 | 74.0 / 82.6 | 48.0 / 94.1 |
| Calling code | 55.8 / 21.8 | 60.6 / 92.3 | 53.9 / 94.0 |

All entries are percentages. Files: `results/readout_jacobian/flags/` and `results/readout_jacobian/flags__mlp_hidden_b23-26/`, arms `readout.jsonl` and `isolated.jsonl`. Each target has 1,434 evaluated rows; 354–360 are cause rows. The code fits on training entities and evaluates test tuples. The observed cause subset contains 24 base and 23 source countries.

At the head site, the isolated edit has cause 0/0/1.7/0%, so removing other attributes' readout directions largely removes useful control. At the MLP site, the isolated edit retains 43.9–62.5% cause and 91.2–94.9% isolation. This is a persuasive operational contrast.

The old CPU report's exact “zero non-target transfer” wording uses a different filtering/aggregation convention. On all current iso rows, source-match macro rates for MLP isolated edits are about 0.56% for three targets and 0% for language; the matches coincide with base matches. This is a reason to distinguish **exclusive source leakage** from source matches when both labels coincide. Use the audit JSON to regenerate tables consistently rather than mixing stored summaries.

Do not claim perfect disentanglement or universally superior editing. The site dimensions, effective ranks, causal timing and repeated-decoding intervention differ. Isolation can fail by disruption rather than source leakage. These are activation interventions during inference, not permanent weight edits or demonstrations of durable factual rewriting. Matched-budget methods and random-site controls are still needed for a new-method superiority claim.

Dense learned masks corroborate selectivity: the saved P4 comparison gives trained versus uniform-0.5 final scores 59.3 vs 16.4 (language), 60.3 vs 37.0 (capital), 59.4 vs 36.9 (currency), and 88.2 vs 70.0 (calling code). Describe these masks as dense graded gates, not sparse neuron sets.

### E. Late MLPs mediate much of the installed entity's effect on answers

**Suggested wording:** “Freezing late answer-position MLP outputs strongly suppresses entity-transfer effects, and substituting third-entity MLP outputs redirects answers toward that entity.”

The P10 saved results (`results/tier3/severed_loo_n128_s1/summary.json`, interpreted in `TIER3_RESULTS.md`) give source-answer transfer after freezing MLPs 23–26 at base values: capital 0%, currency 0%, language 3.1%, calling code 0%. Freezing at a third country's values yields that country's answer 100%, 66.4%, 89.1%, and 100%, respectively.

Crucial qualification: base freezing both prevents adaptation and reinstalls a base-answer contribution. Mean freezing leaves language transfer at 25.8%, and some single-free-block configurations leave 43–51%. Do not equate base freezing with removing all possible computation. Third-entity overwriting establishes causal answer-bearing capacity; alone it does not prove where the answer was first computed or where factual memory is stored.

Calling code is especially dependent on block 25: mean freezing that block reduces transfer to 0.8%, while third-country values produce that country's code 93% of the time. This is a useful attribute-specific result, not evidence of one universal lookup block.

The DLA wording in the existing audit needs to be preserved: 17–22 answer logits belongs to **MLPs 23–27**, not 23–26. MLPs 23–26 contribute about 9.9–11.6, while MLP 27 contributes 5.1–10.2. “MLP 27 only formats” should remain an interpretation of the substitution/continuation tests, not an absolute statement that it cannot influence answer choice.

## 2. Strong developing claims, with missing evidence clearly marked

**Additive entity/question composition before the late nonlinear interaction — promising, report only.** `results/mlp_lookup/flags_full/RESULTS.md` reports 384 trials: a leave-one-cell-out additive representation achieves 72.7% at L24 and 71.9% at L25, versus 74.5% and 77.1% for actual target residuals. The implementation excludes the target entity–attribute cell when constructing its row and column means. Entity-only and question-only edits also work at those depths. Residual interaction variance rises from 3.3% at L23 to 25.3% at L27, while additive transfer falls to 34.6% by L27.

This is evidence consistent with an approximately factorized interface followed by joint computation. It does not mean facts were absent from the model before that stage, nor distinguish a pure identity code from a bundle of correlated facts. The report explicitly states that JSON/JSONL/array outputs were not downloaded. Archive those before promoting this to an abstract claim; then add structured nulls, full-answer readout, another domain, and preferably another model. Code for follow-ups is not evidence that they ran.

**Abstention versus recognition — potentially valuable methodological result, report only.** In `results/gate_knockout/flags_full/RESULTS.md`, five gate-head ablations cause 81.7% unknown responses under a known/unknown contract, while open country naming remains 100%, image fact accuracy 97.1% and text fact accuracy 99.4% on their stated eligible populations. This supports “the measured deficit depends on the response contract and does not imply lost recognition on flags.”

The celebrity gate-probe report shows blank/degraded donors increasing abstention without transferring another person's name, but only 36 eligible celebrity trials and no equivalent full open-recognition knockout matrix. It is compatible with familiarity/abstention modulation; it does not prove those heads have no identity information or universally establish a confidence-only mechanism. Raw outputs are also absent locally. Treat this as a focused extension or workshop-paper candidate until domain and prompt controls are complete.

**A learned partial edit can outperform a full swap — verified methodological finding.** Recomputed P1 cause-only rows (n=3,036): all-ones/full swap 37.5% cached, 37.4% uncached; half blend 4.6%/4.5%. The trained runs reported in Tier-3 reach 53.0–62.1%. This invalidates the repository's blanket rule that a full swap is a hard upper bound for sparse or partial edits. A nonlinear network can benefit from retaining some base features. The docs' residual examples should be called full-swap references, not mathematical ceilings. Even where full swaps empirically dominate, an upper-bound theorem has not been established.

## 3. What does and does not generalize

**Across entity types, transfer is heterogeneous.** Saved common10 scores:

| Domain / attribute | Cause |
|---|---:|
| Brands: HQ country | 96.0% |
| Celebrities: nationality | 89.1% |
| Celebrities: native language | 91.3% |
| Brands: founding year | 11.7% |
| Celebrities: birth year | 8.3% |
| Brands: industry | 13.6% |
| Celebrities: occupation | 0.4% |

Sources: `results/paper/x2_swap_brands/scores/heads_common10/` and `x2_swap_celebrities_b/scores/heads_common10/`. Full-image transfer for the year attributes is itself limited (43.9% and 31.8% in the run report), but the sparse sets still recover only about a quarter of that reference. Thus “entity facts transfer; visual categories do not” is too coarse: numeric entity facts also fail. Report the attributes individually; any grouping into name-like, numeric and appearance-related facts is an exploratory interpretation.

Cross-question installs also qualify question independence. The common10 step-zero comparisons reported for brands/celebrities retain decreases of roughly 21–34 points when the donor question changes. On flags, much of the matched-step effect disappears with alignment controls. Say the transported information is **entity-dominant but question-conditioned**, with conditioning strength depending on domain and decoding protocol.

**Across models, the broad pattern is better supported than a universal sparse topology.**

- InternVL3: top-8 sufficiency in the flags pipeline is 84.4% capital, 84.4% currency, 92.2% language, but 1.6% calling code.
- Qwen2.5-VL-3B: 79.7%, 65.6%, 92.2%, and 1.6%, respectively. Multi-token/readout issues are material; the failures cannot simply be ignored.
- Idefics3: the effective window is broader, blocks 16–24. Capital needs a broader set; no window of three blocks or fewer exceeds 4.7% in the cited stage-2 run. Late-MLP freezing strongly suppresses flag transfer, while brands remain weak. Router top-8 transfer is only about 23%, despite a much larger all-head effect.

Sources: model-specific `results/image_head_pipeline_*/flags/SUMMARY.md`, `results/x3_idefics3/`, and `RUN_REPORT_PAPER_BATCH2.md`. These are different metric stages; do not merge their percentages into a single model leaderboard. Idefics3 windows were chosen manually after small-sample automatic selection misfired. InternVL's shared language backbone also limits how independently architecture-level conclusions can be replicated.

Repeated installs versus prefill-only installs show that maintaining a multi-token donor answer can require repeated intervention. Phrase this behaviorally; the evidence does not prove the absence of every persistent entity representation.

## 4. The benchmark paper supported by VADE

**Recommended thesis:** “Selective factual control should be measured jointly with preservation of other attributes and entity identity, across intervention depth and methods.” This extends the RAVEL-style causal evaluation idea to visually specified entities. The current data and scoring support an operational benchmark, with model-conditioned eligibility explicitly disclosed.

The manuscript tables suggest a strong result: **DAS has the highest reported peak geometric score on all 14 non-year attributes, with peaks at layers 12–20.** But this must be qualified as a comparison among the methods with reported metrics: animals has no RLAP identity/geometric-score rows. The original local VADE/results tree contains DBM runs, not the full DAS/RLAP/SAE corpus needed to independently re-score those manuscript claims.

Examples extracted from `../VADE/main (1).tex`:

| Attribute | DAS peak geometric score | DBM peak | DAS peak layer |
|---|---:|---:|---:|
| Flag capital | 91.8 | 64.1 | 14 |
| Flag language | 92.8 | 66.5 | 16 |
| Brand HQ country | 75.7 | 75.2 | 18 |
| Brand founding year | 22.4 | 45.9 | 10 |
| Celebrity birth year | 22.6 | 43.0 | 4 |
| Animal reproduction | 96.4 | 74.9 | 14 |

The HQ advantage is only 0.5 points; no uncertainty supports calling that a decisive improvement. DAS fails on year-valued Cause in the draft (maximum 1.2/1.5%), while DBM has higher geometric scores. “DAS is best for every factual attribute” is false even within these tables. Peak-on-test performance is descriptive and does not estimate a validation-selected method's deployment performance.

**Fix these manuscript inconsistencies before using it as an evidence source:**

1. Dataset table: celebrities is listed as 216 items and 3 attributes; the actual current ground truth contains **84 people and 4 attributes**. Animals' ground-truth prose mentions 155 species but its actual collection contains 100. Use parsed manifests, not stale descriptions.
2. Current actual splits are flags 59/25, brands 90/38, animals 80/20, celebrities 59/25. This audit verified zero train/test entity overlap in the raw factual tuples.
3. The manuscript says identity both is and is not part of the headline score. The scorer implements `(cause + mean_iso)/2`; appendix tables use a geometric mean of cause/iso/identity. Name these separately and settle the protocol.
4. “Whole-entity replacement scores well on both Cause and Iso” is generally incorrect when non-target source and base labels differ. Such swaps destroy isolation, as the mover experiments show. A defensible justification is that aggregate scores and selected attributes can conceal distinct failure modes, and recognition supplies an additional identity diagnostic.
5. Body covering is visually inferable, and taxonomic/reproductive properties are not fully independent. The blanket perceptual-independence and non-entailment statements need an attribute-level audit. Do not classify all animals tasks as purely nonvisual factual lookup.
6. The cross-modal residual-subspace section defines a retention metric but has no complete result table locally. The reported 24% retention mentioned elsewhere is not independently supported by the local transplant outputs. Do not combine it with the 91.7% head result as if they share a metric, depth, site or intervention.

The SAE feature-proxy result is a useful bounded negative result: proxy target decoding around 74–76% coexists with only 2.2%/19.2% actual intervention cause on the two tested token sets. Its proxy isolation equals 1 by construction when other attributes cannot be scored. It demonstrates that this selection pipeline's decoding proxy does not establish causal control, not that SAEs generally cannot disentangle attributes.

## 5. Paper allocation and next experiments

**Paper 1 — benchmark/evaluation:** benchmark construction; cause/iso/recognition and leakage-versus-disruption; entity-disjoint evaluation; depth-dependent selectivity; method comparison with numeric exceptions. Keep the broader manuscript numbers provisional until original outputs and identity judgments are archived.

**Paper 2 — mechanism:** held-out mover sufficiency and controlled necessity; direct cross-modal activation transfer; mover/relation-head composition; late-MLP mediation and selective editing; explicit domain/model boundaries. The most defensible unifying claim is a **stage-dependent change in causal controllability**, not that the model uses one universal pure-identity vector.

**Possible smaller paper:** response-contract dependence of “recognition” knockout conclusions, after recovering raw data and running matched open/contract/fact probes on the same entities across domains. At present this is a promising finding rather than a completed broad paper.

Priority order:

1. Recover X5/X6/X7 raw outputs, metadata and exact execution commits; recover benchmark method and identity outputs. This is more immediately valuable than another exploratory sweep.
2. Freeze a paper manifest: dataset hashes, prompt family, model revision, source/base selection, clean eligibility, site, layer convention, prefill/continuous schedule, metric and denominator. Regenerate every main table from it.
3. Run common10 cross-modal/full-answer and sparse composition on brands/celebrities, with same-budget randoms and window controls. Report all eligible and all attempted rows.
4. Add mean/resample mover ablations, preferably on held-out entities; keep zero ablation as a separate intervention.
5. Repeat the head-versus-MLP selective-edit comparison on another domain and model with matched ranks/budgets, source-leakage versus disruption, and recognition preservation.
6. Reproduce X7 with target-cell exclusion, structured shuffled components, full-answer metrics, and held-out prompt/domain tests. This could become the mechanistic centerpiece if it survives.
7. Use source/base-aware uncertainty and paired comparisons. Distinguish seed replications from subset expansions. Use validation for layer/head/rank choice where the claim concerns generalization.

A compact mechanism-paper figure sequence would be: handoff curves; held-out heads plus ablation controls; cross-modal installations; composition with explicit failure domains; head-versus-MLP cause/isolation tradeoff; secondary-model replication. Keep the strongest causal experiments in the main paper and exploratory probes in the supplement.

## 6. Positioning against prior work

This review did not repeat the repository's entire literature search or certify “first” claims. Two verified primary references are enough to set a conservative boundary: [RAVEL](https://aclanthology.org/2024.acl-long.470/) already benchmarks causal attribute disentanglement in language models, and [Merullo et al.](https://arxiv.org/abs/2305.16130) already provide evidence of additive FFN-mediated relational transformations in text models. Therefore the contribution should be the particular **visual-input, head-level, cross-modal and compositional causal evidence**, rather than claiming the general ideas of attribute disentanglement or relational computation are new.

The existing `PAPER_CLAIM_AUDIT.md` is useful but not a substitute for raw evidence or a current literature verification. Its unconditional/question-blind language, full-swap upper-bound statements elsewhere in the repo, and some earlier claims of zero leakage should not be copied without the qualifications above.
