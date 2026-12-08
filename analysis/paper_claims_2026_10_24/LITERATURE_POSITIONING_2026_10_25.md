# Literature and paper positioning — 25 October 2026

## Recommendation

Lead the mechanism paper with **compositional causal control of visual factual recall, and how attribute selectivity changes between attention and MLP intervention sites**. Treat raw cross-modal donor activation transfer as a central supporting experiment. The novelty argument is the specific conjunction of interventions and measurements, not the discovery that sparse heads, shared representations, or late MLP factual computation exist.

Suggested title: **From Entity Transport to Selective Factual Control in Vision–Language Models**.

This is a targeted primary-source literature review against the local result audit, not an exhaustive systematic review or proof of priority. Full relevant sections were examined for the closest methodological comparisons; several surrounding papers were checked at abstract level. Results from this repository are grounded in [REPORT.md](REPORT.md), with reproducible local aggregates in `audit_results.json`. No new model inference was run.

## 1. What the literature already establishes

| Prior work | Established claim relevant to your paper | Positioning consequence |
|---|---|---|
| [Geva et al., Dissecting Recall, EMNLP 2023](https://aclanthology.org/2023.emnlp-main.751/) | Subject enrichment, propagation of relation information, and attribute extraction form a structured factual-recall process. | Entity/relation separation is established. Avoid presenting one canonical text-model mechanism as the universal baseline. |
| [Lv et al., Interpreting Key Mechanisms, 2024](https://arxiv.org/html/2403.19521) | Attention can pass the subject while subsequent MLP computation produces a related fact. | The generic “move then recall” pipeline is not your novelty. |
| [Chughtai et al., Summing Up the Facts, 2024](https://arxiv.org/abs/2402.07321) | Factual recall receives multiple additive component contributions. | A clean serial diagram should acknowledge distributed contributions. |
| [Cohen et al., Performance Gap, ACL 2025](https://arxiv.org/abs/2412.14133) | Recognizing an image entity does not guarantee equally successful extraction of its factual knowledge; delayed information transfer is implicated. | Strong motivation for studying the interface between recognition and factual answers. |
| [Zhang et al., Cross-modal Information Flow, CVPR 2025](https://arxiv.org/abs/2411.18620) | Image information can pass through question tokens before reaching the prediction. | Visual routing and stage structure are established topics. |
| [Kim et al., Interpreting Attention Heads, 2025](https://arxiv.org/abs/2509.17588) | Specific heads mediate image-to-text flow and carry semantic information. | “We discover semantic visual heads” is insufficient differentiation. |
| [Park et al., Retrieval Heads Meet Vision, 2026](https://arxiv.org/abs/2608.27417) | Small head subsets have large causal effects across grounding tasks and multiple VLMs. | Sparsity and ablation effect alone are crowded contributions. |
| [Wu et al., Semantic Hub Hypothesis](https://arxiv.org/html/2411.04986) | Shared cross-modal semantics are supported by causal interventions, including language-derived interventions into visual representations. | Do not claim the first causal evidence for a shared cross-modal representation. |
| [Luo et al., Cross-Modal Task Representations, ICML 2025](https://arxiv.org/abs/2410.22330) | Task representations can transfer causally across modalities and presentation formats. | Distinguish entity-donor transfer from task-vector transfer. |
| [Agarwal, Relation Before Entity, 2026](https://arxiv.org/abs/2609.17537) | Relation information becomes generation-controlling before entity information at the final token; entity information is available elsewhere earlier. | Temporal ordering alone is already claimed. Independent composition is a stronger contribution. |
| [Hernandez et al., Linearity of Relation Decoding](https://arxiv.org/abs/2308.09124) | Some subject-to-attribute relations admit useful local linear approximations, while others do not. | Credit the readout/Jacobian lineage; your result concerns comparative causal selectivity at two sites. |
| [Lietzow et al., Vision-Default, Prior-Override, 2026](https://arxiv.org/html/2606.28273) | Sparse components influence prior-knowledge versus visual-evidence choices, with routing/writing distinctions. | Define your “router” as controlling the requested attribute, rather than any generic routing function. |

## 2. The three comparisons to handle most carefully

### Same Task, Different Circuits

[Nikankin et al.](https://arxiv.org/html/2506.09047v3) localize position-specific heads and neurons across modalities, including factual recall. Their circuit-swapping experiment exchanges **component-set membership**, mapped across token positions. Your experiments install **activation values from a different entity's run**. This distinction matters: overlapping sufficient components and transferable donor-specific content answer different causal questions.

Suggested distinction: “We test whether activations carried by identified components can substitute a donor entity and combine with independently supplied question information.” Do not claim that earlier circuit work lacks causal interventions.

### Too Late to Recall

[Venhoff et al.](https://arxiv.org/html/2512.03276) explicitly find early entity-site and late last-token causal sites in Qwen2.5-VL-7B and Gemma3. Their missing-early-pathway account is model-dependent. Their ImageNet representation probe averages question-token residuals, which is not a direct probe of factual content at image positions.

Your late-MLP interventions do not contradict the existence of early processing. The stronger question is whether early and late sites permit different counterfactual operations. Use matched image/text prompts and the same freezing protocol before attributing differences to modality. Neither failure of a probe nor late intervention success proves that earlier representations contain no facts.

### Pathways of Visual Information Flow

[Salazar et al., v2 revised 22 October 2026](https://arxiv.org/html/2607.03358v2) find direct and text-mediated pathways whose use depends on task, data and prompt; interventions can induce fallback routing. This is particularly relevant to ablation and freezing interpretations.

Present your intervention results as evidence of causal participation and supported operations. A necessity result under one intervention is not a complete account of ordinary computation. Residual accuracy after mover ablation can reflect alternative pathways; it need not invalidate the identified pathway.

## 3. Claims ranked against your actual results

### Strongest: different sites permit different kinds of factual control

On flags, whole mover activation installation transfers multiple facts together. Under readout-derived interventions, late MLPs permit substantially more selective control. For capital, head cause/isolation is 93.9/4.1%, compared with MLP 91.9/76.0%. An MLP intervention that removes other attributes' readout directions retains 62.5% cause with 91.2% isolation; its head analogue has zero cause.

**Claim:** “Under the tested intervention family, entity-transfer heads and late MLP neurons exhibit different attribute-selectivity profiles.”

This provides an operational distinction beyond locating important components. It does not establish exclusive storage locations, equal intervention capacity across sites, or permanent model editing. Match dimensions, rank, optimization budget and layer controls before making a general superiority claim.

### Strong: composing entity and question information

Distinct donor installations produce the composed answer on 432/548 eligible flag trials (78.8%). The entity donor and question donor supply different parts of the counterfactual. This is stronger than observing different probes, rankings or activation onset depths.

**Claim:** “On flag factual recall, separate component interventions support compositional control of entity and requested attribute.”

Scope is essential: brands have 0/112 eligible sparse-composition successes, despite 82.1% target-window success; the partial celebrity run is weak. The evidence does not support a domain-general sparse decomposition. The failed transfer can become a useful boundary result if investigated, rather than omitted.

### Strong supporting result: raw cross-modal donor interchange

For image recipients, same-modality and text-donor interventions both succeed on 211/230 eligible trials (91.7%); text recipients score 90.9% versus 88.8%. Random-head transfer is zero. The measure is the answer-divergence token after a shared gold prefix, not unconstrained full-answer generation. Equal aggregate accuracy also hides row-level disagreement.

**Claim:** “Image-selected head activations support donor-entity transfer across image and text conditions without a learned alignment transformation, under the tested readout.”

Do not broaden this to all representations being modality-invariant, statistical equivalence, or first-ever causal cross-modal transfer. Replicate with full generation and stronger head sets in other domains.

### Supporting rather than headline: sparse dominant transport

Heads selected on 59 training countries yield held-out cause of 98.0/72.2/93.8/95.4% for capital/currency/language/calling code. Ablation reduces factual accuracy from 88.69% to 38.10%; five matched random sets leave it around 87–90%. These validate the intervention target.

Head ranking is held out, but the candidate layer window was informed by the broader dataset. Do not describe discovery as fully nested or the ten heads as an exhaustive global search. Their very low isolation supports multi-attribute transfer, not successful selective editing.

### Promising, currently weaker: factorized interface followed by joint computation

The X7 run report describes substantial recovery from additive entity and question means on held-out entity-question cells, with later interaction growth. This could connect composition to downstream computation. Raw outputs are absent locally, so treat it as provisional. Additive reconstruction does not distinguish a pure identity code from a bundle of correlated entity facts.

Drop “heads carry identity and no attributes” as a proved claim. Use “entity-specific information” or “entity-like transfer.” Cross-question effects in brands and celebrities also challenge an entirely question-independent payload.

## 4. Position the VADE benchmark separately

[RAVEL](https://arxiv.org/abs/2402.17700) already operationalizes attribute disentanglement with causal criteria. [MIB](https://arxiv.org/abs/2504.13151) already benchmarks circuit and causal-variable localization, and reports strong DAS performance. Therefore “DAS wins” or “we introduce causal intervention evaluation” does not establish a distinct benchmark contribution.

The defensible VADE question is: **Can an intervention change one fact about a visually presented entity while preserving its other facts and identity?** Explain why visual grounding makes the distinction consequential: donor-entity substitution can produce the target answer while changing other attributes, and damage can suppress answers without selectively controlling the desired variable.

Contributions should be the grounded entity/attribute dataset, explicit evaluation protocol, reliable held-out comparisons, and diagnosed failure modes. Show cause, isolation and identity separately, with an unambiguous aggregation rule. Reconcile the manuscript's identity-score definitions and dataset counts before submission. Current DAS results are manuscript-table evidence rather than independently re-scored raw runs.

A public [MMIB counterfactual-image dataset card](https://huggingface.co/datasets/AnonymousECCV15285/MMIB_Counterfactual_image_Dataset) already describes a synthetic visual causal benchmark. I could verify the card, but not the author/venue attribution in the older repository notes. Avoid “first multimodal causal benchmark”; obtain the actual paper before making a detailed comparative claim.

Keep the papers complementary: VADE asks how to measure selective control; the mechanism paper asks where and how different kinds of control become possible.

## 5. Reviewer objections and the experiments with most value

| Likely objection | Current response | Best next experiment |
|---|---|---|
| These are merely known sparse visual heads. | Donor content, independent question composition and attribute selectivity go beyond importance. | Put the combined intervention design in the main figure. |
| Strong editability does not imply localization. | Natural donor swaps, ablation and selective interventions offer different evidence. | Site-matched random and optimized controls with equal edit capacity. |
| Composition is a flag-specific phenomenon. | That is presently the demonstrated scope. | Rerun brands/celebrities with validated strong mover sets, then fully held-out composition. |
| Cross-modal success is an artifact of the readout. | Current metric is explicitly conditional divergent-token success. | Matched full-answer generation with both donor modalities and self/random controls. |
| Shared factual values inflate success. | Eligible distinct-label subset is available. | Report all-trial and distinct-label metrics, wrong donor/question controls, entity-cluster uncertainty. |
| Early facts are being overlooked. | Late control does not imply absence elsewhere. | Matched text/image early-site and last-token freezing, with third-entity controls. |
| Head discovery depends on query and layer choices. | Existing held-out ranking and matched random sets help. | Fully nested discovery and a larger random-control distribution. |

Three methodological references should shape the response. [Wang and Veitch](https://arxiv.org/abs/2502.11447) caution that editable sites need not be uniquely localized mechanisms. [Makelov et al.](https://arxiv.org/abs/2311.17030) show that subspace interventions can exploit dormant pathways. [Kadir and Sonntag, October 2026](https://arxiv.org/abs/2610.13111) show sensitivity to visual-head discovery choices and random controls. These do not refute your results; they limit the inference from intervention success alone.

[Alignment Illusion](https://arxiv.org/abs/2609.30210) also cautions that standard geometric similarity can reflect shared architecture while missing semantic degradation. Make donor-specific causal outcomes the primary cross-modal evidence, with similarity measurements supplementary.

## 6. Suggested introduction and contributions

Draft framing, to insert with the citations above:

> Prior work identifies sparse visual pathways and shared cross-modal representations, but these findings leave a more specific question: which parts of factual recall can be controlled independently? We investigate this question through donor-based interventions that vary entity information and the requested attribute separately. In Qwen2.5-VL-7B flag factual recall, a small attention-head set supports entity-specific transfer, including across image and text conditions. Combining entity and question interventions produces composed factual answers, while late MLP interventions permit substantially greater attribute selectivity than interventions at the transport heads. These results distinguish multi-attribute entity transfer from selective factual control, and characterize the limits of this decomposition across domains.

Suggested contribution order:

1. An intervention framework that separates entity substitution, question substitution, their composition, and selective attribute change.
2. Evidence for raw cross-modal donor transfer and compositional control in a specified factual-recall setting.
3. A measured change in attribute selectivity between attention and late MLP sites, plus domain/model boundaries.

The paper should move from **what can be independently changed** to a bounded mechanism interpretation. Avoid claiming a complete universal circuit or the unique storage site of knowledge.

## 7. Verification and changes relative to older notes

The closest full-text checks covered Nikankin's circuit-set operation, Venhoff's model-specific early/late sites, Salazar's current v2, Lv's subject-to-MLP mechanism, and Semantic Hub's intervention examples. Other table entries include abstract-level checks; their detailed experimental protocols should be read before implementing a reproduction. No exhaustive citation-forward search or universal novelty guarantee is implied.

Older notes label some claims “novel in VLMs” and treat identity-only transport as established. Those statements are too strong given both the literature overlap and the local evidence. The OpenReview gate/confidence submission referenced in the notes could not be freshly retrieved; its claims should remain unverified in this review. MMIB author/venue details also remain unverified. The arXiv page for Relation Before Entity has inconsistent identifier-month/submission-date metadata; use the stable identifier and year until bibliographic details are resolved.
