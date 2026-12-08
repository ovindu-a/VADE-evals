# Entity-first factual recall: focused verification

25 October 2026. Scope: VADE-evals mechanism experiments only. No new GPU inference. `audit_entity_first.py` reaggregates saved Qwen lens/head rows and Idefics intervention rows; its output is `audit_entity_first.json`.

## Revised positioning

The strongest central story is **an entity-mediated transition from visual recognition to factual answer computation**, with attention components transporting entity and question information and later MLPs contributing the requested value. Cross-modal substitution and compositional interventions strengthen that account. Attribute-selective editing can be a downstream consequence rather than the headline.

This is more specific than discovering important visual heads. The scientific question is what the visual pathway delivers to answer computation: an entity-specific intermediate or the already requested answer. Existing evidence favors an entity-mediated mechanism in the principal Qwen setting, with partial cross-model support. It does not establish a pure entity code devoid of all factual information.

## Qwen: what the saved examples actually show

`results/mlp_lookup/flags_full/toptokens.json` is present locally, despite FOLLOWUPS.md saying the artifact remained on molab. It contains 64 prompts: eight countries, four questions, image and text conditions. Lens layers are residuals after block L−1; writes are indexed by the block itself. Thus attention block 23 and MLP block 23 both precede residual lens L24.

Verified examples from the full-vocabulary write lists:

| Prompt | Attention writes | Later MLP writes | Generated answer |
|---|---|---|---|
| Brazil, language | attn22–23: 巴西, Brazil, Brazilian | mlp25: 葡萄牙, Portuguese, pt, Portug | Portuguese |
| Germany, currency | attn22–23: 德国, Germany, German, ドイツ | mlp24: 欧元; mlp25: EUR | EUR |
| Japan, capital | attn23: 在日本, red, crimson, rouge | mlp23: many capital prototypes, including Washington, Beijing and Tokyo | Tokyo |

The Japan example is a useful guard against oversimplification: not every trace yields one clean English country token followed by a single correct value writer. Component outputs include visual properties, generic category prototypes, fragments and other associations.

The Qwen residual lens does **not** support a universal country-name-first top-prediction claim. Recomputed median full-vocabulary ranks across 32 image prompts:

| Residual layer | English name first token | Asked-value first token |
|---|---:|---:|
| 23 | 11,800 | 7,251 |
| 24 | 1,626 | 187 |
| 25 | 85 | 32.5 |
| 26 | 23 | 4 |
| 28 | 12.5 | 1 |

With first entry into top-20 as the threshold, the tracked English name precedes the value on 9/32 image prompts, follows on 11, ties on 3, never enters on 8, and the value never enters on 1. This is an audit of recorded first tokens, not a multilingual semantic onset detector. Chinese names and aliases require a separately defined multilingual analysis. It establishes that the literal English-name-first shorthand is unreliable, not that entity information is absent.

The earlier restricted-candidate analysis of unasked facts must also be distinguished from a full-vocabulary lens. High rank among 43–80 candidate values is not necessarily a dominant vocabulary prediction. FOLLOWUPS.md section 6 already corrects the stronger interpretation of its earlier sections.

## Specific attention roles

Reaggregating 336 saved rows per head (84 countries × four questions), eight of common10 have mean entity-candidate rank 1.42–9.61; the other two score 21.41 and 25.86. These are restricted candidate ranks, not full-vocabulary ranks. Selected examples: 23.4 = 1.42, 23.6 = 2.94, 21.1 = 4.03, 22.17 = 4.03. Seven router8 heads rank entity candidates substantially less well (41.92–58.46). The exception is 21.5, which belongs to both sets.

Therefore roles are preferential, not a perfectly disjoint classification. The evidence for causal roles comes from entity installation, question installation and composition, not vocabulary projection alone. Whole attention-block top-token examples must not be attributed to one particular head without its own decomposition.

The saved Qwen intervention evidence from the prior audit remains important: train-selected common10 strongly transfers held-out countries; its ablation substantially reduces performance; separate entity/question installations compose on 432/548 eligible flag trials. This triangulates transport and control beyond a descriptive lens picture.

## The most relevant causal follow-up: X10

PAPER_TODO.md lines 132 onward records a 16-country pilot, with clean-correct subsets of 60 Qwen, 41 InternVL and 33 LLaVA prompts. The implementation in `methods/attn_cutoff.py` cuts attention at the answer position from a chosen block onward, including each generated token. Earlier blocks remain active. Its self-only arm retains the position's own attention transformation; zero-attention removes that too. “MLPs alone” is therefore too literal for the self-only arm.

Reported results:

| Model / cut | Self-only attention: correct retained | Zero attention | Zero MLP |
|---|---:|---:|---:|
| Qwen / block 24 | 82% | 65% | 2% |
| InternVL / block 24 | 88% | 51% | 24% |
| LLaVA / block 22 | 0% | 79% | 21% |

The report also gives Qwen's asked-token rank under self-only attention at block 24 as 563 → 879 → 10 → 2 → 1 over residual layers 24–28. This is directly relevant: a non-dominant answer becomes dominant without further cross-position attention above the cut.

**Verification status:** code and transcribed report checked; raw X10 run rows were not found locally, so these are reported pilot numbers, not independently reaggregated results. This experiment supports local downstream answer construction and late MLP dependence more directly than third-country output replacement alone. It still does not prove that the cut residual contains only identity rather than latent factual information.

LLaVA self-only failure and zero-attention success show substantial intervention sensitivity. The notes' attention-sink explanation is a hypothesis until a sink-preserving control is run. Report both arms rather than silently choosing the successful one.

## Cross-model replication: precise scope

**InternVL3:** useful replication with a different visual architecture, but the tested model shares the Qwen2.5-7B language backbone. Its X10 result strengthens robustness within that backbone; it is not an independent language-family replication.

**Idefics3 / Llama3:** raw late-MLP-freezing rows are local. Recomputed own-answer divergence-token transfer:

| Attribute | Donor-head install | Also freeze MLP23–31 to base | Third-country MLP output matches third donor |
|---|---:|---:|---:|
| Capital | 32.8% | 0.8% | 14.3% |
| Currency | 46.8% | 0.0% | 63.0% |
| Language | 40.8% | 4.0% | 27.2% |
| Calling code | 74.2% | 0.0% | 78.9% |

These metrics use the model's own clean answers and eligible divergence positions, not uniformly correct full factual answers. Third-donor full-text factual matches are 4.7/54.7/23.4/64.8% respectively. The blanket “63–79% across flags” wording in PAPER_TODO.md overstates the result: it describes currency and calling code only. Late-MLP dependence replicates across all four; strong third-country overwrite does not.

The Idefics mover pathway is spread over blocks 16–24, with weaker sparse installs and more distributed question control. Architectural differences are findings worth reporting, rather than exceptions to conceal.

**LLaVA / Llama2:** X9 notes report the clearest name-before-answer lens sequence: country content around L19–21, answer overtaking it around L28, answer top-1 from L29–32 under the corrected `what_is` prompts. The original prompts mostly elicited country names instead of facts, so the corrected condition must be used. Raw X9 and X10 outputs were not found locally; this is a documented pilot replication awaiting raw-artifact verification, not a fully audited replication of the complete sparse circuit.

## Literature boundary and recommended claim

[Lv et al.](https://arxiv.org/html/2403.19521) already describe attention passing a subject followed by MLP factual computation in text LMs. [Neo et al.](https://arxiv.org/abs/2410.07149) study interpretable visual information processing, and [Feucht et al.](https://arxiv.org/abs/2609.18823) show heads verbalizing visual semantic features. [Ortu et al.](https://arxiv.org/abs/2507.13868) distinguish heads mediating visual evidence versus parametric knowledge. Consequently, neither readable entity names nor specialized heads alone establish priority.

The defensible distinction is connecting **visually supplied entity information, identified head roles, donor-controlled factual changes, and downstream answer computation after further attention is removed** in one causal study. The cross-model story is a shared broad organization with differing concentration and intervention sensitivity, not an identical sparse circuit everywhere.

Suggested main claim:

> We characterize an entity-mediated mechanism for visual factual recall. In Qwen2.5-VL, attention components transport entity-specific and question-related information to the answer position, and subsequent MLP computation contributes the requested factual value. Donor substitutions and compositional interventions support this functional division. Experiments on other VLMs provide partial support for the same organization while revealing substantial differences in how sparsely and at what depth it is implemented.

Suggested title: **From Seeing Entities to Recalling Facts: A Causal Study of Visual Factual Recall**.

Priorities for making the stronger version submission-ready: retrieve X9/X10 raw artifacts, expand the attention-cutoff experiment, measure entity/value onset with preregistered multilingual token criteria, and show the lens of a donor-entity intervention followed by the corresponding donor fact. The last comparison links the illustrative trajectory directly to the counterfactual mechanism.
