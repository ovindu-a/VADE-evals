# Literature review: "see → move → recall" in VLM factual recall (checked 2026-10-21)

**How this was checked.** Each entry marked **[V]** has a title, authors and ID taken from an arXiv abstract page, ACL Anthology, CVF, NeurIPS, ICLR or PMLR page, or a search-result listing seen this session. The per-paper details (layers, numbers) come from WebFetch summaries of the HTML or PDF bodies. Spot-check any number against the PDF before quoting it in the paper. **[UNVERIFIED]** means the paper was not checked this session. The methods and scoop sub-search was stopped before it reported, so most of section B3 is UNVERIFIED (IDs given from memory are marked as such).

> **Update (later the same day):** a second search has since checked the §B3 methods IDs (RAVEL, DAS, pyvene, Makelov, Zhang & Nanda, Heimersheim & Nanda, path patching, AtP*, MIB, De Cao, Csordás, Hase, Hydra, AxBench, Pach 2504.02821). It also found a close ICLR 2027 submission and several critiques; those are summarized in PAPER_CLAIM_AUDIT.md §4.5.

---

## A. The intro's citations, checked

### A1. Cohen et al., ACL 2025 [V]
**Citation.** *Performance Gap in Entity Knowledge Extraction Across Modalities in Vision Language Models.* Ido Cohen, Daniela Gottesman, Mor Geva, Raja Giryes. ACL 2025 (Long), pp. 29095–29108. arXiv:2412.14133; aclanthology.org/2025.acl-long.1411.

**Data and models.**
- The paper introduces PopVQA: about 15k entity–image pairs (celebrities ~64%, landmarks, paintings, brand logos ~4%). It separates recognizing the entity from answering about it.
- Models: LLaVA-1.5-7B, LLaVA-MORE-8B (CLIP and SigLIP), LLaVA-1.6-34B and Qwen2-VL.

**Accuracy gap.** Models answer worse when the entity is shown than when it is named, by up to ~18%. Qwen2-VL has the smallest drop (4.3 points).

**Mechanistic tests.** These were run only on LLaVA-style models, mainly LLaVA-1.5-7B. There were three tests:
- *Cross-patching of image-token hidden states between entities.* The "critical point" is after the middle layer: L17–24 depending on the model, with injected-entity wins up to about L14.
- *Freezing image tokens.*
- *Attention knockout* from text and generated tokens to image tokens. The sharpest effect is at L15–20.

**Their conclusion.** Meaningful flow from image tokens happens only in deeper layers, and image processing takes up the middle layers, leaving few layers for recall.

**What they do not do.**
- They name no heads and no MLPs.
- They run no text↔image interchange test.
- They propose no fix.

**Is the paper's description of them fair?** Yes. "Entity resolved late" is a fair summary. Note that their evidence is a layer-window and token-group analysis on LLaVA, not on Qwen2.5-VL.

### A2. Venhoff et al., NeurIPS 2025 [V]
**Citation.** *Too Late to Recall: Explaining the Two-Hop Problem in Multimodal Knowledge Retrieval.* Constantin Venhoff, Ashkan Khakzar, Sonia Joseph, Philip Torr, Neel Nanda. NeurIPS 2025 poster (neurips.cc/virtual/2025/poster/115850). arXiv:2512.03276.

**Benchmark.** 14 VLMs are compared with their LLM backbones. 11 of the 14 lose factual recall; LLaVA-style models lose ~36–44% relative.

**Attribution patching (sublayer level: MLP and attention outputs, not heads).**
- The LLM backbones use two sites: an *early* site at the entity tokens and a *mid-to-late* site at the last token.
- LLaVA-style VLMs use only the late last-token site, i.e. they resolve the entity too late for the early-MLP recall circuit.
- **Qwen2.5-VL-7B and Gemma-3-12B use both sites, like their backbones.** Linear probes also show that these two models encode the entity at every layer.

**Interventions.**
- Patching backbone-LLM early-MLP outputs into the LLaVA models recovers ~35% of the gap, against ~13% for back-patching and ~16% for random patching.
- Chain-of-thought prompting also helps.

**What they do not do.** They name no heads. The closest thing to a cross-modal patch runs one way only: text-LLM states into the VLM.

**Is the paper's description of them fair?** The "None identifies components" claim is fair at head level. However, Venhoff *does* localize sublayer sites (early entity-token MLPs versus late last-token MLP and attention).

**Tension to address in the paper.** Venhoff report that *Qwen2.5-VL-7B already uses the early entity-site pathway*, i.e. Geva-style enrichment at the entity positions. The "see → move → recall" claim that the lookup happens at the last token in MLPs 23–26 must engage with this directly. The repo's E1 (image_enrichment) was designed for exactly this, and its result should be cited against Venhoff.

### A3. Zhang et al., CVPR 2025 [V]
**Citation.** *Cross-modal Information Flow in Multimodal Large Language Models.* Zhi Zhang, Srishti Yadav, Fengze Han, Ekaterina Shutova. CVPR 2025, pp. 19781–19791. arXiv:2411.18620.

**Setup.** Attention knockout on LLaVA-1.5-13B (main text), with 1.5-7B, 1.6-Vicuna-7B and Llama3-LLaVA-NeXT-8B in the appendix. The tasks are GQA-style.

**Findings by edge.**

| Edge blocked | Layers | Effect |
|---|---|---|
| image → question tokens | layers ~0–4 (general image) | sharp drop |
| image → question tokens | around layer 10 (question-relevant objects) | second drop |
| question → last position | middle layers | significant drop, up to ~30% |
| image → last position (direct) | not localized | "does not directly and significantly impact the final prediction in most tasks" |

They also find that answers first appear in lowercase in middle layers and are capitalized later.

**Is the paper's description of them accurate?** **It is inaccurate.** If the intro says Zhang show "image info reaches the answer position in later layers, question earlier", that is not what they show. Zhang find a **text-mediated** route: image → question tokens early, then question → last position. Direct image → last flow is negligible.

That is the *opposite* of this paper's direct-route claim (movers read the image at the last token). Cite Zhang as the contrasting result, and cite Salazar et al. 2026 (A6) for the finding that the route depends on task and model. They name no heads and make no image-vs-text component comparison.

### A4. Nikankin et al., NeurIPS 2025 (most important) [V]
**Citation.** *Same Task, Different Circuits: Disentangling Modality-Specific Mechanisms in VLMs.* Yaniv Nikankin, Dana Arad, Yossi Gandelsman, Yonatan Belinkov. NeurIPS 2025. arXiv:2506.09047 (v3, 3 Oct 2025).

**Models and tasks.**
- Models: Qwen2-VL-7B-Instruct, Pixtral-12B and Gemma-3-12B-it, plus PaliGemma2 3B/10B/28B for back-patching.
- Five tasks, each in a text and an image version: counting, arithmetic, spatial/color ordering, sentiment, and **factual recall**.
- The factual-recall items are athletes → sport, persons → instrument, landmarks → country, using Wikimedia photos. Text vs image accuracy on this task: Qwen2-VL 73.5 vs 68.1, Pixtral 83.4 vs 45.0, Gemma-3 80.7 vs 66.5.

**Method.** Circuit discovery with attribution patching with integrated gradients (AP-IG). The components are **individual attention heads and individual MLP neurons at specific positions**. Circuits are split into data, query and generation (last-token) sub-circuits by position.

**Findings.**
- *Low structural overlap across modalities.* About 18% of components are shared on average: near 0 at data positions, ~12% at query positions, ~38% at generation positions.
- *Functional interchangeability.* Swapping the query or generation sub-circuit across modalities keeps faithfulness high, so those sub-circuits are "functionally equivalent". Swapping the data sub-circuit drops faithfulness to the random baseline. **Note:** the swap exchanges component *set membership* (which heads and neurons count as the circuit, with the rest mean/counterfactual-ablated), **not activation values** computed on the other modality's prompt.
- *Representation alignment.* Visual data-token representations align with the textual ones (by cosine, after Wu et al.'s semantic hub) **only in later layers**, "too late" to influence later positions.
- *Back-patching.* Patching later-layer visual-token activations into earlier layers (e.g. Qwen counting 20→15) closes ~32% of the gap. **For factual recall the back-patching gain is minimal**; a control beats it in over half the cases.

**What they do not do.** They name no heads or MLPs that carry entity identity, and they do not separate entity from attribute.

**Is "None of this work identifies which components carry the entity, or whether they carry the same thing for both modalities" fair to Nikankin? It is overstated.** Nikankin explicitly asks whether image and text use the same components. Their answer is mostly no structurally, but functionally equivalent at query and generation positions. They also report late cross-modal alignment. They do work at head and neuron granularity, but they report results in aggregate.

A defensible rewording: *"Nikankin et al. compare image and text circuits in aggregate and find low component overlap but functional equivalence at query/generation positions; no prior work identifies the specific heads that carry the entity, or tests whether their activations are interchangeable across modalities."*

Note the apparent tension. Nikankin report ~12–38% component overlap at query and generation positions, while this paper reports the *same* ~10 mover heads in both modalities. The two can be reconciled, since AP-IG top-p% circuits on different tasks are not the same thing as a head-level causal trace. But a reviewer will raise it.

### A5. Park et al. 2026, Visual Retrieval Heads [V]
**Citation.** *Retrieval Heads Meet Vision: Uncovering How VLMs Locate and Extract Visual Information.* Chanho Park, Daehyeon Choi, Jihyun Lee, Minhyuk Sung. arXiv:2608.27417 (27 Aug 2026; no venue listed).

**What it shows.**
- VRHs make up about 1.7–2.6% of heads. They are scored by attention mass from output tokens onto the ground-truth referent region.
- Tested on 11 VLMs (including Qwen2.5-VL-7B and InternVL3-8B) and five referring-expression benchmarks.
- Masking the top 20 VRHs costs up to 80 points of grounding accuracy; random heads have little effect.
- VRHs stay causal on attribute, spatial, counting and visual-math tasks.
- They transfer across models that share an LLM backbone.

**Relation.** Head-level, but about grounding and localization, not entity facts. This is a natural comparison set for the movers, and the repo's vrh_ablation and head_overlap already compare against it.

### A6. Salazar et al. 2026 [V]
**Citation.** *Pathways of Visual Information Flow in Vision-Language Models.* Israfel Salazar, Stella Frank, Dan Oneata, Desmond Elliott, Constanza Fierro. arXiv:2607.03358 (3 Jul 2026). A neurips.cc/virtual/2026 poster page appeared in search results; it was not opened.

**What it shows.**
- There are two routes: *direct* (the final token reads the image tokens in later layers) and *text-mediated* (image → query tokens → final token).
- Which route is used depends on the task, the data and the prompt.
- When one route is ablated, the model falls back on the other, i.e. ablation shows what a model can do, not what it normally does.
- They name no heads and test no factual recall.

**Relation.** Supports the paper's direct-route claim as *possible* and explains the contrast with Zhang. It also warns that the −51-point zero-ablation result and the knockout results may understate redundancy.

### A7. Lietzow et al. 2026 [V]
**Citation.** *Vision-Default, Prior-Override: Causal Mechanisms of Perception-Knowledge Conflict in Vision-Language Models.* Niclas Lietzow, Danielle Bitterman, Carsten Eickhoff, William Rudman, Michal Golovanevsky. arXiv:2606.28273 (26 Jun 2026; no venue listed).

**What it shows.**
- Patching at residual, head and MLP granularity on Visual-CounterFact, across Qwen2.5-VL 3B/7B, LLaVA-NeXT and PaliGemma.
- Answering from prior knowledge depends on 2.5–4.8% of heads in the second half of the network.
- Ablating these heads flips 68–96% of prior-based answers.
- The heads split into "routing" and "writing" heads.

**Relation.** Head-level knowledge-versus-vision work on the same model. Overlap of its promoting and writing heads (e.g. L23H6) with the movers should be reported.

### A8. Other repo references [V unless noted]

**Geva et al. 2023.** *Dissecting Recall of Factual Associations in Auto-Regressive Language Models.* Geva, Bastings, Filippova, Globerson. EMNLP 2023. arXiv:2304.14767.
- Three steps: early MLPs enrich the last subject token; relation information propagates to the last token; upper-layer attention extracts the attribute.
- Specific heads' W_OV matrices encode subject→attribute maps.
- **Caveat:** by their own extraction measurements, MLPs extract in ~31–41% of cases (MHSA 68–77%). Do not set up Geva as "attention-only extraction".

**ROME.** Meng, Bau, Andonian, Belinkov. *Locating and Editing Factual Associations in GPT.* NeurIPS 2022. arXiv:2202.05262.
- Two sites: an early site in mid-layer MLPs at the last subject token, and a late site in attention at the last token.

**Neo et al. 2025.** *Towards Interpreting Visual Information Processing in Vision-Language Models.* Neo, Ong, Torr, Geva, Krueger, Barez. ICLR 2025. arXiv:2410.07149.
- Models: LLaVA-1.5-7B, plus LLaVA-Phi-3 and Qwen2-VL-2B. Task: COCO object identification.
- Ablating object tokens costs >70% of accuracy; image tokens become vocabulary-decodable with logit lens.
- Blocking object tokens → last token hurts most in mid-to-late layers (~L15–24).
- They draw an explicit parallel to Geva's extraction at the last token. They name no heads and test no factual recall.

**RAVEL** [UNVERIFIED this session]. Huang et al., ACL 2024; arXiv:2402.17700 (ID from memory).

**DAS** [UNVERIFIED this session]. Geiger et al., *Finding Alignments Between Interpretable Causal Variables and Distributed Neural Representations*, CLeaR 2024; arXiv:2303.02536 (ID from memory).

**pyvene** [UNVERIFIED this session]. Wu et al., NAACL 2024 demo; arXiv:2403.07809 (ID from memory).

**Makelov et al.** [UNVERIFIED this session]. *Is This the Subspace You Are Looking For? An Interpretability Illusion for Subspace Activation Patching*, ICLR 2024; arXiv:2311.17030 (this ID appears in the repo's own docs).

---

## B. Related work that may be missing

### B1. Factual recall in text LMs (all [V])

**Lv et al. 2024: the most direct pre-emption of "move → recall".**
- *Interpreting Key Mechanisms of Factual Recall in Transformer-Based Language Models.* Ang Lv et al. arXiv:2403.19521 (v4, May 2024). No venue is listed; cite as a preprint.
- Their abstract gives three steps:
  1. task-specific attention heads extract the topic or subject (e.g. "France") and pass it to the final position;
  2. a following MLP amplifies or erases head outputs;
  3. a deeper MLP turns the subject into the answer, acting as an implicit function.
- They name heads: GPT-2 L9H8 is an "argument passer" and L10H0 a "mover head".
- MLP10's intercept aligns with the capital-minus-country direction.
- A final-layer mechanism suppresses the correct answer.
- Models: GPT-2 family, OPT-1.3B, Llama-2 up to 7B.
- **This is the text-LM version of claims 1, 3 and 6.**

**Biran et al. 2024: a very close analogue.**
- *Hopping Too Late: Exploring the Limitations of LLMs on Multi-Hop Queries.* Biran, Gottesman, Yang, Geva, Globerson. EMNLP 2024. arXiv:2406.12775.
- The bridge entity is resolved early and moved by attention to the last token in middle layers.
- At the last token, MLPs drive the second-hop answer (68.5% MLP vs 28.8% attention, LLaMA-2-13B).
- Back-patching fixes up to 66% of failures.
- Venhoff's and Cohen's "two-hop / too late" framing comes directly from this paper.

**Merullo et al. 2024.**
- *Language Models Implement Simple Word2Vec-style Vector Arithmetic.* Merullo, Eickhoff, Pavlick. NAACL 2024. arXiv:2305.16130.
- The argument (e.g. "Poland") appears at the last token, and then the FFN at that layer "applies" the function (e.g. get_capital).
- This is last-token MLP function application. They only speculate that mover heads copy the argument in.

**Yan & Jia 2025.**
- *Promote, Suppress, Iterate: How Language Models Answer One-to-Many Factual Queries.* EMNLP 2025. arXiv:2502.20475.
- Attention propagates subject information to the last token, and MLPs promote the candidate answers. Heads are not named individually.

**Chughtai et al. 2024.**
- *Summing Up the Facts: Additive Mechanisms Behind Factual Recall in LLMs.* Chughtai, Cooney, Nanda. arXiv:2402.07321 (NeurIPS 2023 ATTRIB workshop).
- Four mechanisms act at the END position: subject heads, **relation heads** (boosting relation-consistent answers regardless of subject; an analogue of the "routers"), mixed heads, and relation-generic MLPs.
- Their subject heads move *attributes*, not identity.

**Nanda et al. 2023.**
- *Fact Finding: Attempting to Reverse-Engineer Factual Recall on the Neuron Level.* Alignment Forum, Dec 2023. https://www.alignmentforum.org/posts/iGuwZTHWb6DFY3sKB/
- In Pythia-2.8B, early MLPs at the name token look up the sport, then sparse mid-to-late heads extract it. This is the opposite division of labour to the paper's.

**Ferrando et al. 2025.**
- *Do I Know This Entity? Knowledge Awareness and Hallucinations in Language Models.* Ferrando, Obeso, Rajamanoharan, Nanda. ICLR 2025. arXiv:2411.14257.
- Entity-recognition SAE directions steer downstream "heads that typically move entity *attributes* to the final token".

**Choe et al. 2025: important because the paper's model is Qwen.**
- *Do All Autoregressive Transformers Remember Facts the Same Way? A Cross-Architecture Analysis of Recall Mechanisms.* Choe, Cho, Seo, Kim. EMNLP 2025. arXiv:2509.08778.
- In **Qwen** models, early attention contributes more than early MLPs to recall, unlike GPT-2 and LLaMA.
- This is independent evidence that Qwen does not follow the Geva/ROME early-MLP pattern, so the "unlike text-LLM recall" contrast may be partly a Qwen property rather than a modality property. **Run the paper's text-named condition through the same MLP-freeze analysis to separate the two.**

**Other background [V].**
- Geva et al. 2021, *Transformer Feed-Forward Layers Are Key-Value Memories*, EMNLP 2021, arXiv:2012.14913.
- Geva et al. 2022, *…Build Predictions by Promoting Concepts in the Vocabulary Space*, EMNLP 2022, arXiv:2203.14680.
- MEMIT (Meng et al.), ICLR 2023, arXiv:2210.07229.
- Knowledge Neurons (Dai et al.), ACL 2022, arXiv:2104.08696.
- Hernandez et al., *Linearity of Relation Decoding*, ICLR 2024, arXiv:2308.09124.
- IOI (Wang et al.), ICLR 2023, arXiv:2211.00593. This is the origin of the "name mover heads" term.
- Haviv et al., EACL 2023, arXiv:2210.03588 (ID seen only in a search-result PDF link).
- Sen Sharma et al., *Locating and Editing Factual Associations in Mamba*, COLM 2024, arXiv:2404.03646.
- Feng & Steinhardt, *How do LMs Bind Entities in Context?*, ICLR 2024, arXiv:2310.17191.
- Prakash et al., *Fine-Tuning Enhances Existing Mechanisms: Entity Tracking*, ICLR 2024, arXiv:2402.14811.
- Prakash et al., *Language Models use Lookbacks to Track Beliefs*, arXiv:2505.14685 (venue UNVERIFIED).
- Yang et al., *Do LLMs Latently Perform Multi-Hop Reasoning?*, ACL 2024, arXiv:2402.16837.
- Patchscopes (Ghandeharioun et al.), ICML 2024, arXiv:2401.06102.
- Ferrando & Voita, *Information Flow Routes*, EMNLP 2024, arXiv:2403.00824.
- Allen-Zhu & Li, *Physics of LMs 3.1*, ICML 2024, arXiv:2309.14316.
- Todd et al., *Function Vectors in LLMs*, ICLR 2024, arXiv:2310.15213. A small set of mid-layer heads carries a task/relation vector; relevant to the routers.
- Feucht et al., *The Dual-Route Model of Induction*, COLM 2025, arXiv:2504.03022. Concept-level induction heads copy whole lexical units; relevant to "movers copy an entity concept".

### B2. Mechanistic interpretability of VLMs

**Head-level image → text flow (closest to claim 1).**

*Kim et al. 2025* [V]. *Interpreting Attention Heads for Image-to-Text Information Flow in Large Vision-Language Models.* Jinyeong Kim, Seil Kang, Jiwoo Park, Junhyeok Kim, Seong Jae Hwang. arXiv:2509.17588 (Sep 2025; no venue listed).
- Ten LVLMs (LLaVA-1.5/NeXT, InternVL2.5 1–8B, Qwen2-VL-2B/7B) on single-word main-object identification over COCO.
- "Head attribution" (mean-ablation plus ElasticNet) finds a sparse set of **mid-to-late-layer heads** that carry image → text.
- Head selection depends on object *semantics*, not appearance.
- Image information flows directly to the "assistant" role token and the final token, not to the question tokens.
- **Partially anticipates claim 1**: sparse mid-to-late heads, a direct route, and semantics-dependent selection. It covers object category only: no entity facts, no text-entity comparison, no entity/attribute split.

*Feucht et al. 2026* [V]. *Using OCR Heads to Verbalize Image Semantics.* Feucht, Krojer, Wang, Abrahamsen, Wallace, Bau. arXiv:2609.18823 (Sep 2026).
- Qwen3-VL-8B and three other models (not named in the content read).
- The heads that are causally needed for OCR turn out to be general heads that output interpretable semantic features (names) for any image token. Directing them at an object makes the model say its name.
- **Partially anticipates claim 3's "heads write the entity name directly"** (logit-lens name rank), for objects rather than entities.

*Basile et al. 2025* [V]. *Head Pursuit: Probing Attention Specialization in Multimodal Transformers.* NeurIPS 2025 spotlight, arXiv:2510.21518. Concept-specific heads; editing about 1% of heads suppresses or enhances a concept.

*Bi et al.* [V]. *Unveiling Visual Perception in Language Models: An Attention Head Analysis Approach.* CVPR 2025, arXiv:2412.18108. Nine LLaVA variants; early "visual heads" matter most, and many late heads are dispensable (a contrast).

*Kang et al.* [V]. *Your LVLM Only Needs a Few Attention Heads for Visual Grounding.* CVPR 2025, arXiv:2503.06287.

*Golovanevsky et al.* [V]. *What Do VLMs NOTICE? A Mechanistic Interpretability Pipeline for Gaussian-Noise-free Text-Image Corruption and Evaluation.* NAACL 2025, arXiv:2406.16320. Head-level patching in BLIP and LLaVA; not about entity facts.

*Hua, Yun, Pavlick 2025* [V]. *How Do Vision-Language Models Process Conflicting Information Across Modalities?* arXiv:2507.01790.
- **They already use the term "router heads"**: modality-agnostic heads that promote answers about the modality the instruction asks for.
- **This is a terminology collision with claim 5.** Cite it and distinguish their routers (which modality) from the paper's (which attribute), or rename the paper's.

*Zhang Y. et al. 2026* [V]. *Instruction Anchor(s): Dissecting the Mechanistic/Causal Dynamics of Modality Arbitration.* arXiv:2602.03677 (v1 Feb 2026, v2 May 2026).
- Instruction tokens act as anchors.
- Shallow attention routes cues to the instruction tokens; deep attention resolves modality competition.
- MLPs show "semantic inertia".
- A sparse set of heads drives the arbitration: blocking 5% of them hurts modality-following, and amplifying them repairs up to ~60% of failures.
- Related to the routers and the question → readout path, but about modality selection, not attribute selection.

**Layer-level flow and representations.**

*Basu et al.* [V]. *Understanding Information Storage and Transfer in Multi-modal Large Language Models.* NeurIPS 2024, arXiv:2406.04236.
- MultimodalCausalTrace on LLaVA-7B and multimodal Phi-2, using the VQA-Constraints dataset.
- Storage is in **early** MLPs (LLaVA layers 1–4). A small set of late visual tokens feeds them through first-layer attention.
- Mid-layer (16–17) attention carries information to the final token.
- Attention is analysed per layer, not per head.
- **This contrasts with claim 6's late-MLP lookup**; different model and prompts.

*Kaduri et al.* [V]. *What's in the Image? A Deep-Dive into the Vision of VLMs.* CVPR 2025, arXiv:2411.17491. On InternVL2-76B and LLaVA-1.5, query tokens hold global image information, and the flow happens in the middle ~25% of layers.

*Yu & Lee* [V]. *How Multimodal LLMs Solve Image Tasks: A Lens on Visual Grounding, Task Reasoning, and Answer Decoding.* COLM 2025, arXiv:2508.20279. Probing finds three stages (grounding, then lexical integration, then answer decoding) whose layer boundaries shift with the base LLM.

*Palit et al.* [V]. ICCV-W 2023, arXiv:2308.14179 (BLIP causal tracing).

*Jiang et al.* [V]. *Interpreting and Editing Vision-Language Representations to Mitigate Hallucinations.* ICLR 2025, arXiv:2410.02762. Logit lens on image tokens; a precedent for E1.

*Multimodal neurons.*
- Schwettmann et al. [V], ICCV-W 2023, arXiv:2308.01544.
- Goh et al. [V], Distill 2021, doi:10.23915/distill.00030. Concept neurons that fire for a photo, a drawing and the written name; this is the CLIP-level precedent for "entity, not appearance".

*Gandelsman et al.* [V]. ICLR 2024, arXiv:2310.05916. Per-head CLIP decomposition.

*Campbell et al.* [V]. *Understanding the Limits of VLMs Through the Lens of the Binding Problem.* NeurIPS 2024, arXiv:2411.00238.

*Cui et al. 2026* [V]. *The Dual Mechanisms of Spatial Reasoning in Vision-Language Models* (a v2 listing on an aggregator reads "…Spatial Variable Binding…"). Kelly Cui, Nikhil Prakash, Ayush Raina, David Bau, Antonio Torralba, Tamar Rott Shaham. arXiv:2603.22278.
- Content-independent spatial binding in the LM is secondary; most of the spatial information comes from the vision encoder and is spread across tokens, including background.
- Low overlap with the paper's claims. It is useful precedent for the observation that information sits outside object tokens (cf. `seq:after`).

*Shahgir et al. 2026* [V]. *VLMs Need Words: Vision Language Models Ignore Visual Detail In Favor of Semantic Anchors.* arXiv:2604.02486.
- VLMs do much better on fine-grained visual tasks (including face matching) when the entities are *nameable*. Logit lens supports this, and teaching names helps.
- **Supports claim 2/3's picture that the image is converted into a name-like entity code.** Cite it as converging evidence.

*Kim, Kim, Han 2025* [V]. *Map the Flow: Revealing Hidden Pathways of Information in VideoLLMs.* arXiv:2510.13251. Video-LLMs on temporal reasoning: cross-frame interaction early-to-mid, video–language integration in the middle, answers in mid-to-late layers. Low overlap; an information-flow analogue only.

**Cross-modal shared representations (closest to claim 2).**

*Wu et al.* [V]. *The Semantic Hub Hypothesis: Language Models Share Semantic Representations Across Languages and Modalities.* ICLR 2025, arXiv:2411.04986.
- Equivalent inputs across languages, code, arithmetic, **images (LLaVA, Chameleon)** and audio (SALMONN) share intermediate-layer representations, anchored to the dominant language.
- Intervening in one modality changes the others; e.g. replacing Chameleon image states with a colour word's unembedding flips the reported colour.
- **The most direct prior for "one modality-invariant code"**, at the representation level, without heads, entities or factual lookup. Adopt or position against the "semantic hub" framing.

*Luo, Darrell, Bar* [V]. *Vision-Language Models Create Cross-Modal Task Representations.* ICML 2025, arXiv:2410.22330 (v1 was titled "Task Vectors are Cross-Modal"). A task vector taken from text drives image-input behaviour. Cross-modal interchangeability for *task* vectors, which is closer to the routers than to the movers.

**Modality gap, knowledge conflict and editing (motivation and applications).**
- Paraselli, Hua, Pavlick 2026 [V]. *Slow to See, Slow to Suppress: Understanding the Effects of Modality in Context-Memory Conflicts.* EMNLP 2026 Findings (per arXiv comments), arXiv:2609.00293. Image entities lean parametric, attributed to "late representational alignment across modalities".
- Vo et al. 2026 [V]. *Failing to See or Failing to Know? Attributing Errors in Vision-Language Models.* arXiv:2607.04683.
- Golovanevsky et al. [V]. *Pixels Versus Priors.* EMNLP 2025, arXiv:2505.17127.
- Ortu et al. [V]. *When Seeing Overrides Knowing.* arXiv:2507.13868 (ACL 2026 per a search listing; not opened).
- Alonso et al. [V]. *VLMs Struggle to Align Entities across Modalities* (MATE). Findings of ACL 2025, arXiv:2503.03854.
- Li J. et al. 2026 [V]. *Seeing or Knowing? Visual Context Sensitivity in MLLMs.* arXiv:2607.26326.
- Wu S. et al. 2026 [V]. *Uncovering Entity Identity Confusion in Multimodal Knowledge Editing.* arXiv:2605.06096.
  - After an edit, the model still perceives the image as the original entity: image→entity binding and entity→entity knowledge are separate stages, and constraining edits to the image→entity stage helps.
  - **Converging support for the paper's split between identifying the entity and recalling facts about it.** Strongly worth citing.
- Editing benchmarks and methods [V]:
  - MMEdit (Cheng et al., EMNLP 2023, arXiv:2310.08475);
  - VLKEB (Huang et al., NeurIPS 2024 D&B, arXiv:2403.07350);
  - MIKE (Li et al., Findings ACL 2024, arXiv:2402.14835);
  - VisEdit (Chen et al., AAAI 2025, arXiv:2408.09916), whose attribution places causal visual representations in mid-to-late layers.
  - The title "Is it possible to edit LVLMs via LLM editing?" was not found (UNVERIFIED).
- Entity-VQA datasets [V]:
  - SnapNTell (Qiu et al., Findings EMNLP 2024, arXiv:2403.04735);
  - InfoSeek (Chen et al., EMNLP 2023, arXiv:2302.11713);
  - Encyclopedic-VQA (Mensink et al., ICCV 2023, arXiv:2306.09224).

### B3. Methods (mostly UNVERIFIED: the methods sub-search did not report)

Only Patchscopes (2401.06102) and Function Vectors (2310.15213) were verified this session. The rest are standard references; the IDs below are from memory. **Check each before citing.**

| Reference | ID (from memory) |
|---|---|
| Zhang & Nanda, *Towards Best Practices of Activation Patching*, ICLR 2024 | arXiv:2309.16042 |
| Heimersheim & Nanda, *How to Use and Interpret Activation Patching* | arXiv:2404.15255 |
| Goldowsky-Dill et al., *Localizing Model Behavior with Path Patching* | arXiv:2304.05969 |
| Syed et al., *Attribution Patching Outperforms Automated Circuit Discovery* | arXiv:2310.10348 |
| Kramár et al., *AtP\** | arXiv:2403.00745 |
| Geiger et al., *Causal Abstractions of Neural Networks*, NeurIPS 2021 | arXiv:2106.02997 |
| Mueller et al., *MIB: A Mechanistic Interpretability Benchmark*, ICML 2025 | arXiv:2504.13151 |
| De Cao et al., *How Do Decisions Emerge across Layers… Differentiable Masking*, EMNLP 2020 | arXiv:2004.14992 |
| Csordás et al., *Are Neural Nets Modular?*, ICLR 2021 | arXiv:2010.02066 |
| Hase et al., *Does Localization Inform Editing?*, NeurIPS 2023 | arXiv:2301.04213 |
| McGrath et al., *The Hydra Effect: Emergent Self-repair*, 2023 | arXiv:2307.15771 |
| Wu et al., *AxBench*, 2025 | arXiv:2501.17148 |
| Pach et al., *SAEs Learn Monosemantic Features in VLMs*, 2025 | ID not recalled |

What each is for:
- **Zhang & Nanda; Heimersheim & Nanda:** metric choice (logit diff vs probability) and noising vs denoising. The paper's "sufficiency vs necessity" phases map directly onto their denoising and noising terminology.
- **Path patching; attribution patching; AtP\*:** relevant to the router/mover and route-knockout experiments.
- **Geiger 2021; DAS; RAVEL; pyvene; MIB:** the interchange-intervention lineage. VADE is RAVEL-style, and MIB is the current benchmark.
- **De Cao 2020; Csordás 2021:** differentiable binary masks, the lineage of the DBM/NDM masks.
- **Makelov et al.:** dormant-subspace illusions. They matter for the 0.93 cosine claim and the trained neuron masks.
- **Hase et al.:** cautions against "localization ⇒ the place to edit".
- **McGrath et al.:** self-repair, which bears on the redundancy and fallback results (cf. Salazar).
- **AxBench:** an argument for generation-based evaluation of steering.

### B4. Cross-lingual analogues of the cross-modal claim (all [V])

**Dumas et al.** *Separating Tongue from Thought: Activation Patching Reveals Language-Agnostic Concept Representations in Transformers.* ACL 2025, arXiv:2411.08745. Earlier titled *How Do Llamas Process Multilingual Text? A Latent Exploration through Activation Patching*, ICML 2024 MI workshop.
- Patching latents between translation prompts shows that concept and output language are encoded separately and can be swapped independently.
- Patching the cross-language mean of a concept does not hurt translation and can improve it.
- **The closest methodological analogue to "interchangeable across modalities"**; it is residual-level and cross-lingual.

**Wendler et al.** *Do Llamas Work in English?* ACL 2024, arXiv:2402.10588.

**Schut, Gal, Farquhar.** *Do Multilingual LLMs Think In English?* arXiv:2502.15603.

**Fierro et al.** *How Do Multilingual Language Models Remember Facts?* arXiv:2410.14387 (venue UNVERIFIED).
- "Subject enrichment is language-independent, while object extraction is language-dependent."
- This is a language-invariant subject stage, the closest analogue of the modality-invariant entity code.

**Wang et al.** *Lost in Multilinguality: Dissecting Cross-lingual Factual Inconsistency in Transformer Language Models.* ACL 2025, arXiv:2504.04264.

**Lu et al.** *Paths Not Taken: Understanding and Mending the Multilingual Factual Recall Pipeline.* arXiv:2505.20546 (venue UNVERIFIED).

**Ferrando & Costa-jussà.** *On the Similarity of Circuits across Languages: a Case Study on the Subject-verb Agreement Task.* Findings EMNLP 2024, arXiv:2410.06496. **The same circuit appears across two languages**: the closest precedent for "the same heads across input conditions", though syntactic rather than factual.

**Brinkmann et al.** *LLMs Share Representations of Latent Grammatical Concepts Across Typologically Diverse Languages.* NAACL 2025, arXiv:2501.06346.

**Summary:** none of these identifies the same *attention heads* moving the same *entity* across input conditions.

### B5. Scoop check (2025–2026)

**Searches run.** Several queries on entity mover heads in VLMs, modality-invariant entity codes, shared image/text circuits for recall, and Qwen2.5-VL factual recall. A Semantic Scholar citation scan of Venhoff (arXiv:2512.03276), which had 9 citers.

**Not completed.** The Cohen and Nikankin citation scans were assigned to a sub-search that did not report, so they are **UNVERIFIED (not done)**.

**No paper found that identifies specific heads carrying entity identity from image to answer position AND shows they are shared and interchangeable with the text-named condition.**

Closest overlap, ranked:

| Overlap | Paper | Overlaps on | Missing / differs |
|---|---|---|---|
| HIGH (text LM) | Lv et al. 2024 (2403.19521) | Heads move the subject to the last token; last-position MLPs look up the answer | Text LM |
| HIGH (text LM) | Biran et al. 2024 | Attention moves the bridge entity; last-token MLPs answer | Text LM |
| MED-HIGH | Nikankin et al. 2025 | Image vs text circuits; functional equivalence at query/generation positions; late alignment; factual recall is one of their tasks | No named heads; set-membership swaps; no entity/attribute split |
| MEDIUM | Kim et al. 2025 (2509.17588) | Sparse mid-late image→text heads; semantics-dependent; direct to final token | Object ID only |
| MEDIUM | Wu et al. 2025 (Semantic Hub) | Cross-modal shared representation with interventions | Representation level |
| MEDIUM | Venhoff et al. 2025 | Two-hop framing; Qwen2.5-VL-7B in scope | Sublayer level; contradicts the location of the lookup |
| MEDIUM | Cohen et al. 2025 | Motivation; late resolution | LLaVA only |
| LOW-MED | Feucht et al. 2026 (OCR heads) | Heads write object names | Objects, not entities |
| LOW-MED | Wu S. et al. 2026 (Entity Identity Confusion) | Separate image→entity stage | — |
| LOW-MED | Shahgir et al. 2026 (VLMs Need Words) | Image converted to a name-like code | — |
| LOW-MED | Hua et al. 2025 | "Router heads" term | Different meaning |
| LOW-MED | Zhang Y. et al. 2026 (Instruction Anchor) | Heads routing by instruction | Modality arbitration |
| LOW-MED | Lietzow 2026; Park 2026; Salazar 2026 | Head- or route-level work on the same models | Not entity recall |
| LOW | Cui et al. 2026; Kim et al. 2025 (Map the Flow) | — | — |

---

## C. Gap analysis per claim

**Claim 1: ~10 heads in blocks 21–23 carry ~95% of the image effect, held-out selection, −51 points vs block-matched random.**
- **Partially anticipated.**
  - *Layer window:* Cohen (critical L15–24 in LLaVA), Neo (object→last mid-late) and Nikankin (late alignment).
  - *Sparse mid-late image→text heads:* Kim et al. 2509.17588 (object identification, 10 LVLMs including Qwen2-VL).
  - *Small causal head sets in Qwen2.5-VL:* Park VRH and Lietzow, for other tasks.
- **Novel:** the specific head set for *entity factual recall*, its sufficiency (~95%), the held-out-entity selection, and the block-matched random control.
- **Reconcile with Zhang 2025, which found a text-mediated route.** Use Salazar 2026 to argue that the route is task- and model-dependent.

**Claim 2: the same movers serve named-text entities; 91.7% cross-modal transfer of head outputs; cosine 0.93 after an offset.**
- **Partially anticipated.**
  - Nikankin: functional equivalence of query/generation sub-circuits and late image→text alignment, but at the level of circuit membership, not activation transplant.
  - Wu Semantic Hub: shared cross-modal intermediate representations with interventions.
  - Luo: cross-modal task vectors.
  - Venhoff: one-way text→VLM patching.
  - Cross-lingual analogues: Dumas, Ferrando & Costa-jussà.
- **Novel:** a head-level *activation* interchange between image and text for entity identity, and the modality-offset-plus-shared-code decomposition.
- **Risks.**
  - Makelov-style illusions for a cosine computed after removing an offset.
  - Nikankin's report of low structural overlap. Explain why their AP-IG circuits differ from a head-level causal trace.

**Claim 3: movers carry identity, not the attribute; they write the entity name; failures go to regional neighbours.**
- **Novel in VLMs.**
- It contrasts with text-LM work where heads move *attributes*: Geva 2023 attribute-extraction heads, Nanda's fact-finding, Chughtai's subject heads, and Ferrando 2025's "heads that move entity attributes".
- It agrees with Lv 2024, whose argument-passer heads move the topic, and with Merullo.
- The heads-write-names result is partially anticipated by Feucht 2026 (OCR heads) and by logit-lens work on image tokens (Neo; Jiang).

**Claim 4: appearance-readable category attributes bypass the movers.**
- **Novel** as a mechanistic finding.
- Loosely consistent with Nikankin (data-position processing differs by modality) and with Cui 2026 (encoder-side information is used directly).
- No prior work separates "readable from pixels" from "requires recall" at component level.

**Claim 5: "router" heads in blocks 19–21 carry which attribute was asked; composing movers and routers gives 79%.**
- **Partially anticipated in text LMs:** Geva 2023 (relation propagation to the last token, which happens *before* attribute extraction), Chughtai's relation heads, Todd's function vectors, Luo's cross-modal task vectors.
- **Novel:** head-level and compositional (movers from run 1 + routers from run 2) in a VLM.
- **Terminology collision:** Hua et al. 2025's "router heads" (modality selection), and Lietzow's "routing heads". Rename the paper's heads (e.g. "query/relation heads") or cite and distinguish.

**Claim 6: last-token MLPs 23–26 do the lookup; freezing them to a third entity writes that entity's answer; masks give attribute-selective edits.**
- **Established in text LMs:** Lv 2024 (deep MLP = function application at the last position), Merullo 2024, Biran 2024 (second-hop MLPs at the last token), Yan & Jia 2025. Geva 2023 itself credits MLPs with 31–41% of extraction.
- **Contested in VLMs:**
  - Basu 2024: early MLPs store the information (LLaVA).
  - Venhoff 2025: Qwen2.5-VL-7B uses the early entity-site pathway.
- **Novel:** the third-entity freeze, i.e. freezing the MLPs at a third entity's values makes the model write that entity's answer; and attribute-selective neuron masks on VADE.

**Claim 7: InternVL3-8B and Idefics3 (Llama-3.1 LM).**
- **Novel.** Nikankin, Venhoff and Kim cover several models, but none replicates a head-level entity circuit.
- The Idefics3 Llama backbone matters: it addresses Choe 2025's Qwen-specific recall pattern.

### Framings to adopt or avoid
- **Avoid presenting "move → recall" as new relative to text LMs.** Lv 2024 and Biran 2024 already describe heads moving the subject or bridge entity to the last token, with last-position MLPs doing the lookup.
  - Frame the contribution as: (a) the *source* is image tokens, and the same heads serve text; (b) what moves is *identity*, contrasting with the attribute-moving heads of Geva, Nanda, Chughtai and Ferrando; (c) a head-level, cross-modal, causal account.
  - The contrast with Geva 2023 should be "enrichment-then-extraction vs move-then-lookup", stated with Geva's own 31–41% MLP-extraction share and Choe 2025's Qwen caveat.
- **"Two-hop":** adopt it, citing Biran, Cohen and Venhoff, but engage with Venhoff's specific claim that Qwen2.5-VL-7B uses the early entity site. The paper's E1 enrichment results are the rebuttal or reconciliation.
- **"Mover heads":** cite the IOI name movers (Wang 2022) and Lv's "mover head" (GPT-2 L10H0) as the term's lineage; "entity movers" is fine.
- **"Router heads":** collides with Hua et al. 2025 (and Lietzow's "routing heads"). Rename or explicitly distinguish.
- **"Modality-invariant entity code":** position it relative to Wu et al.'s semantic hub, Nikankin's late alignment, and Dumas's language-agnostic concepts. Keep the "after removing a modality offset" qualifier visible.
- **Fix the Zhang et al. characterization.** They find a *text-mediated* route (image → question tokens early, question → last in the middle layers) and negligible direct image → last flow.
- **Soften "None of this work identifies which components…".** Nikankin compares components across modalities, and Venhoff localizes sublayer sites. The accurate claim is: no prior work names the specific heads that carry the entity, or tests head-output interchangeability across modalities.

---

## References (verified this session unless marked)

**Cited in the intro and repo**
- Cohen et al. 2025, ACL. arXiv:2412.14133; https://aclanthology.org/2025.acl-long.1411
- Venhoff et al. 2025, NeurIPS. arXiv:2512.03276; https://neurips.cc/virtual/2025/poster/115850
- Zhang, Yadav, Han, Shutova 2025, CVPR. arXiv:2411.18620
- Nikankin, Arad, Gandelsman, Belinkov 2025, NeurIPS. arXiv:2506.09047
- Park, Choi, Lee, Sung 2026. arXiv:2608.27417
- Lietzow et al. 2026. arXiv:2606.28273
- Salazar et al. 2026. arXiv:2607.03358
- Neo et al. 2025, ICLR. arXiv:2410.07149
- Geva et al. 2023, EMNLP. arXiv:2304.14767
- Meng et al. 2022 (ROME), NeurIPS. arXiv:2202.05262

**Text-LM factual recall**
- Lv et al. 2024. arXiv:2403.19521 (preprint)
- Biran et al. 2024, EMNLP. arXiv:2406.12775
- Merullo et al. 2024, NAACL. arXiv:2305.16130
- Yan & Jia 2025, EMNLP. arXiv:2502.20475
- Chughtai et al. 2024. arXiv:2402.07321
- Nanda et al. 2023. https://www.alignmentforum.org/posts/iGuwZTHWb6DFY3sKB/
- Ferrando et al. 2025, ICLR. arXiv:2411.14257
- Choe et al. 2025, EMNLP. arXiv:2509.08778
- Geva et al. 2021. arXiv:2012.14913
- Geva et al. 2022. arXiv:2203.14680
- MEMIT. arXiv:2210.07229
- Dai et al. 2022. arXiv:2104.08696
- Hernandez et al. 2024. arXiv:2308.09124
- Wang et al. 2023 (IOI). arXiv:2211.00593
- Haviv et al. 2023. arXiv:2210.03588 (PDF link only)
- Sen Sharma et al. 2024. arXiv:2404.03646
- Feng & Steinhardt 2024. arXiv:2310.17191
- Prakash et al. 2024. arXiv:2402.14811
- Prakash et al. 2025. arXiv:2505.14685
- Yang et al. 2024. arXiv:2402.16837
- Ghandeharioun et al. 2024 (Patchscopes). arXiv:2401.06102
- Ferrando & Voita 2024. arXiv:2403.00824
- Allen-Zhu & Li 2024. arXiv:2309.14316
- Todd et al. 2024 (Function Vectors). arXiv:2310.15213
- Feucht et al. 2025 (Dual-Route Model of Induction). arXiv:2504.03022

**VLM mechanistic interpretability, heads and representations**
- Kim et al. 2025. arXiv:2509.17588
- Feucht et al. 2026 (OCR heads). arXiv:2609.18823
- Basile et al. 2025 (Head Pursuit). arXiv:2510.21518
- Bi et al. 2025. arXiv:2412.18108
- Kang et al. 2025. arXiv:2503.06287
- Golovanevsky et al. 2025 (NOTICE). arXiv:2406.16320
- Hua, Yun, Pavlick 2025. arXiv:2507.01790
- Zhang Y. et al. 2026 (Instruction Anchor). arXiv:2602.03677
- Basu et al. 2024. arXiv:2406.04236
- Kaduri et al. 2025. arXiv:2411.17491
- Yu & Lee 2025. arXiv:2508.20279
- Palit et al. 2023. arXiv:2308.14179
- Jiang et al. 2025. arXiv:2410.02762
- Schwettmann et al. 2023. arXiv:2308.01544
- Goh et al. 2021. doi:10.23915/distill.00030
- Gandelsman et al. 2024. arXiv:2310.05916
- Campbell et al. 2024. arXiv:2411.00238
- Cui et al. 2026. arXiv:2603.22278
- Shahgir et al. 2026 (VLMs Need Words). arXiv:2604.02486
- Kim, Kim, Han 2025 (Map the Flow). arXiv:2510.13251
- Wu Z. et al. 2025 (Semantic Hub). arXiv:2411.04986
- Luo, Darrell, Bar 2025. arXiv:2410.22330

**Modality gap, knowledge conflict, editing and datasets**
- Paraselli et al. 2026. arXiv:2609.00293
- Vo et al. 2026. arXiv:2607.04683
- Golovanevsky et al. 2025 (Pixels Versus Priors). arXiv:2505.17127
- Ortu et al. arXiv:2507.13868 (not opened)
- Alonso et al. 2025 (MATE). arXiv:2503.03854
- Li J. et al. 2026. arXiv:2607.26326
- Wu S. et al. 2026. arXiv:2605.06096
- MMEdit. arXiv:2310.08475
- VLKEB. arXiv:2403.07350
- MIKE. arXiv:2402.14835
- VisEdit. arXiv:2408.09916
- SnapNTell. arXiv:2403.04735
- InfoSeek. arXiv:2302.11713
- Encyclopedic-VQA. arXiv:2306.09224

**Cross-lingual analogues**
- Wendler et al. 2024. arXiv:2402.10588
- Dumas et al. 2025. arXiv:2411.08745
- Schut et al. 2025. arXiv:2502.15603
- Fierro et al. arXiv:2410.14387
- Wang et al. 2025 (Lost in Multilinguality). arXiv:2504.04264
- Lu et al. 2025. arXiv:2505.20546
- Ferrando & Costa-jussà 2024. arXiv:2410.06496
- Brinkmann et al. 2025. arXiv:2501.06346

**UNVERIFIED this session (IDs from memory; check before citing)**
- RAVEL. arXiv:2402.17700
- DAS. arXiv:2303.02536
- pyvene. arXiv:2403.07809
- Makelov et al. arXiv:2311.17030 (ID also appears in the repo docs)
- Zhang & Nanda. arXiv:2309.16042
- Heimersheim & Nanda. arXiv:2404.15255
- Path patching. arXiv:2304.05969
- Syed et al. arXiv:2310.10348
- AtP\*. arXiv:2403.00745
- Geiger et al. 2021. arXiv:2106.02997
- MIB. arXiv:2504.13151
- De Cao et al. 2020. arXiv:2004.14992
- Csordás et al. arXiv:2010.02066
- Hase et al. arXiv:2301.04213
- Hydra effect. arXiv:2307.15771
- AxBench. arXiv:2501.17148
- Causal scrubbing (Alignment Forum, 2022)
- Pach et al. 2025 (VLM SAEs)
- Stoehr et al. 2024
- The title "Is it possible to edit LVLMs via LLM editing?" (not found)
- "Not all attention heads matter (MLLM)" (not found)
- Citation scans of Cohen and Nikankin (not completed)
