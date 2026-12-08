# Audit of the paper draft's claims (2026-10-21)

The draft is the "Analysing counterfactual QA in VLMs" text: movers, routers and the late-MLP lookup. This file
matches every claim in it to the experiment that backs it. It points out where a number or its wording goes past
what the data show, and section 4 places the work in the literature.

How to read the verdicts:
- **S**: the claim holds as worded.
- **S-**: it holds, but the wording needs a qualifier.
- **M**: partly supported, or an important confound is still open.
- **W / ✗**: weak, misattributed, or contradicted by our own results.

Numbers marked "re-checked" were recomputed from raw files in this session. All other numbers are quoted from the
run reports named in the table.

---

## 1. Claim → experiment → verdict

### 1.1 Where and how the entity is moved

| # | Claim (draft wording) | Experiment / file | Verdict | Problem |
|---|---|---|---|---|
| 1a | Image info is read into the answer position in blocks 21–23 | `ndm/ceiling_sweep.py` residual curves (full_image vs last_token); `image_head_pipeline` stage 1; `results/text_entity_contrast/flags/summary.json` curves (image entity@21 97%, @22 67%, @23 19%; readout@23 48%, @24 96%; re-checked) | **S** | The README's head_trace table still says 100% at L22 / 0% at L23 (Z15). Quote the curve values, not that table. |
| 1b | 10 heads (of 784) carry ~95% of the full image's effect (88.5 vs 93.0) | `head_swap_vade.py`, `results/head_swap_vade/flags/scores/` (re-checked: common10 95.5 / 98.0 / 72.1 vs full_image 97.1 / 97.3 / 84.4) | **S-** | (i) The 88.5/93.0 mean covers **3 attributes**: language is not scored in that run. The held-out run (P3) covers all 4. (ii) "Of 784" overstates the search: heads were ranked only inside the 84 heads of blocks 21–23. (iii) Currency is the weak case: 72.1 vs 84.4. (iv) The two arms are different interventions. The head install replays donor values at **every decode step**; the full-image arm is a prefill-only image-position swap. Say so in a footnote. |
| 1c | The same set is recovered on held-out countries | P3: `results/tier3/heldout_heads/`, `results/tier3/head_swap_vade_heldout/` (selected on 59 countries, tested on 25; consensus = common10; 93.8 / 98.0 / 72.2 / 95.4%) | **S** | Only the head ranking was held out. The patch layer and block window were chosen on all 84 countries. 25 test countries give wide country-clustered CIs; report them. |
| 1d | Random head sets transfer 0% | Same files (block-matched random: 0–2.2%) | **S** | — |
| 1e | Zeroing the movers costs 51 points vs ≤1.3 for block-matched random heads | P2: `results/tier3/vrh_mover_random/summary.json` | **S-** | (i) This is zero-ablation, which is off-distribution; add a mean-ablation or resample-ablation arm. (ii) Necessity depends on the attribute. After zeroing, language keeps 75.6% (clean 93.5%), while calling_code drops to 12.5%. (iii) P27 (`results/tier3/route_ko_groups/`): with every mover key knocked out and the question route cut, the image patch still transfers 45.1%. The movers are the **dominant** conduit, not the only one. The draft's "carry ~95%" (sufficiency) reads as if they were the whole path. |
| 1f | Common10 installed unchanged transfers 96% (brands hq) and 89–91% (celebrity nationality / native_language) | X2: `results/paper/x2_swap_*` (RUN_REPORT_PAPER.md §4) | **S-** | It holds only for these three attributes. On the same entities, common10 moves **founded_year 11.7%** and **birth_year 8.3%** (full_image: 43.9 / 31.8%), industry 13.6% and occupation 0.4%. "Generalizes across attributes" needs that qualifier (see 1.4). |
| 1g | Each entity's own top-8 shares 7/8 heads with common10 | E10: `results/head_overlap/` (pool and block nulls) | **S** | common10 was built from flags traces, so the flags rows are derived, not independent. Animals body_covering shares ~0 heads. |

### 1.2 Same heads, same content, for images and names

| # | Claim | Experiment / file | Verdict | Problem |
|---|---|---|---|---|
| 2a | The same heads move a text-named entity (9/10 shared on flags, 7–8/10 on brands / celebrities) | E6: `results/text_entity_contrast/flags/summary.json` → `heads` (re-checked); `results/paper/x2b_tec_*` | **M: right conclusion, wrong evidence** | The 9 shared heads are mostly **not movers**. Each top-10 holds only 5 movers (21.1, 22.19, 23.3, 23.4, plus 23.17 or 23.6). The rest are late heads (24.25, 26.22, 26.24, 26.25, 26.26), which sit downstream of the handoff. RECONCILE_ROUTER8.md §2 shows that delta-based rankings over windows that include blocks ≥22 mix consequences with causes. Brands / celebrities show the same pattern ("21.4, 22.15, 23.3 and the 26.x group"). **Better evidence is already on disk:** installing the *image* movers into the text run transfers **87.1%**, and installing text_top10 into the image run transfers 88.3%. **[Review C2: these are head-SET installs (recipient's own source values); the activation interchange is `flags_crossmodal`.]** Lead with those installs and drop the overlap count. |
| 2b | The entity enters at the same depth in both modalities | E6 curves; X2b L_e 12–13 | **✗ as worded** | What the curves show is the *departure* of the entity, not its entry. An entity-position patch stops working at L22–23 in both modalities, and the readout becomes causal at L23–24 in both. The text entity is already present at L0 (88%). On flags, L_e = 21 in both conditions. On brands / celebrities it is 12–13. L_e is defined as the deepest plateau layer before the readout's onset, so it is not an arrival time either. The draft also omits a **difference** between the modalities. In P22 (`results/tier3/text_Le4_freeze/`), freezing the entity-position MLPs 4–9 at their base values leaves text at **0.9%** but image at **32.3%**. Text depends on early subject-position MLPs (Geva-style enrichment); images much less. This bears directly on Cohen et al. and Venhoff et al. Report it, don't drop it. |
| 2c | Text-run mover values installed into an image run transfer 91.7%, identical to an image donor; the self donor from the other modality changes nothing (99–100% kept); norm-matching is unnecessary | X1: `results/text_entity_contrast/flags_crossmodal/summary.json` (RUN_REPORT_PAPER.md §3) | **S on flags; M in general** | On brands / celebrities, cross ≈ same holds, but only at **30–47%** transfer (RUN_REPORT_PAPER_BATCH2.md §3.4). That run used each entity's weak top-8, not common10. The P0 rerun with `--movers common10` is still open. Until it runs, say "on flags". |
| 2d | After removing the modality offset, cosine is 0.93 for the same country vs ≈0 for different countries | Same summary.json → `representation.movers_write.centered` (re-checked: same 0.934, diff −0.010; concat 0.878; ridge 0.78) | **S-** | (i) **"≈0 for different countries" holds by construction.** Centering each condition on its own per-question mean forces the mean cross-country cosine to about −1/(N−1) = −0.012 for N = 84. The observed −0.010 is that identity, not evidence. Report top-1 retrieval (100%, chance 1.2%) and the ridge number instead. (ii) Also report the size of the removed modality offset (the uncentered cosine). Otherwise "modality-invariant" hides how large the modality-specific part is. (iii) The last-token **residual** is already cross-modally identifiable at L20 (92% centered top-1), before the movers write. The entity site reads 80% at L1, which is implausible and needs a permutation null (X1 follow-ups a and b). Neither result contradicts the claim, but a reviewer will ask why the alignment shows up before the heads that supposedly create it. |

### 1.3 What the movers carry: the entity, not the attribute

| # | Claim | Experiment / file | Verdict | Problem |
|---|---|---|---|---|
| 3a | A donor asked about B's Y, installed into a run asking about A's X, outputs B's X, never B's Y (0% in every cell) | R11 `results/head_cross/flags/cross_n64.jsonl`; P5 seed 1; X2r `results/paper/x2r_cross_*` (re-checked) | **S-** | (i) "Never B's Y" is partly forced by the design. The answer *format* comes from the base question (B9), so B's Y in Y's format is unlikely whatever the heads carry. (ii) 30% of the different-question flags cell is "other". Only exact matches are counted, so mixed outputs are invisible. (iii) The content *is* question-conditioned in amount. The shift is −16pp on flags (removed by step0 / hold0) and **−21 to −34pp on brands / celebrities, surviving step0**. The draft reports this as "gating", which is fine, but it then cannot also call the payload question-blind without qualification. |
| 3b | Each mover writes the entity's name directly (rank 1.4–9.6 of 156; chance ≈52), but almost none of the answer logit | `head_vocab_projection.py`; `results/cpu_followups/` name_rank_null; DLA logs `logs/tier1/e2_dla_*` | **S-** | (i) **8 of 10** movers, not "each". (ii) On brands / celebrities the movers are only 2.5× / 1.6× better than the null (29.9 vs 75.0; 30.2 vs 48.7). Say "flags". (iii) The "<1.2 logit" figure is the total of **all** attention in blocks 21–23, not of the mover heads alone. |
| 3c | The payload must be re-asserted at every generated token | A6 (`cross_n64_step0`: 81.2 → 51.6%; calling_code 93.8 → 1.6%); P11 (`results/tier3/decode_calling_code_k10/`: 6.2 → 95.3%) | **S-, but reframe** | This is mostly G5's multi-token mechanics. A patch at one column controls only that column, so later answer tokens re-read the base image through their own attention. For single-token answers (language) re-assertion makes no difference. The real, citable finding is: **no persistent entity state is carried forward through the generated tokens; the entity is re-retrieved from the image at each step.** State it that way and tie it to G5. |
| 3d | Failed transfers land on the source's regional neighbours (56% vs a 6% null) | `cpu_followups` error_geography | **M** | Only 35–53% of "other" answers map to any country at all. Language is excluded and the calling-code first digit is discounted. Any continuous embedding has neighbours, so "partly regional code" needs the dose sweep (P28: α-scaled install) to become a mechanism claim. "Suggests" is the right verb; keep it. |
| 3e | Trained masks in these heads never become attribute-selective; the attributes' readouts of the heads overlap 50–66% | `head_attribute_edit/flags/masks/*`; R16.3 `results/readout_jacobian/flags/geometry.json` (held-out) | **S-** | (i) "Never" is overstated. calling_code's soft top-8 mask is partly selective: 46.9% on target vs 3–19% off target (A4). (ii) The 50–66% range leaves out calling_code, whose overlap with the others is 0.31–0.41. (iii) Non-selectivity is partly structural. A question-blind edit at a site that is 77–89% entity variance cannot be selective (R13.2). So this is consistent with the claim, but it is not independent evidence for it. |
| 3f | On brands / celebrities: a donor asked another entity fact ≈ same question; a year about half; a category 16–34% | X2r rows (re-checked; table below) | **M** | The "another entity fact" cell is **only nationality ↔ native_language on celebrities**: two near-synonymous attributes, n = 43–63. Brands has no such cell. Per-cell n is 38–105, so CIs run ±10–16pp. The flags version (PAPER_TODO §0 (a)) has not been run. |

Recomputed X2r split (informative rows; B's answer to Q1; matched alignment):

| entity / Q1 | donor asked same | another entity fact | a year | a category |
|---|---|---|---|---|
| brands / hq_country | 85.9 (n=163) | — | 57.7 (n=78) | 34.3 (n=105) |
| celebrities / nationality | 73.4 (n=79) | 61.9 (native_language, n=63) | 43.6 (n=39) | 16.4 (n=73) |
| celebrities / native_language | 70.5 (n=61) | 76.7 (nationality, n=43) | 52.6 (n=38) | 21.4 (n=56) |

B's answer to Q2 is 0.0% in every cell.

### 1.4 Entity facts vs category attributes

| # | Claim | Experiment / file | Verdict | Problem |
|---|---|---|---|---|
| 4a | Category attributes barely move with the movers (1–14%) | P14 `results/tier3/head_swap_animals/` (1.4–6.9%); X2 industry 10.6–14.3%, occupation 0–0.9% | **S-** | Industry's clean baseline is already 5.7%, so its net effect is 5–9%. The full-image swap at the patch layer is itself low for some of these (reproduction 27.4%, occupation 5.5% at L19), so their install ceiling is low too. Normalize by the full-image arm. |
| 4b | Entity-specific facts move 50–96% | Same runs | **✗ (contradicted by own data)** | Years are entity-specific facts, and they move **8–12%** under common10. Even normalized by full_image (31.8–43.9%) they reach only ~26%. Native_continent (49.6%) is counted as an entity fact, yet it is a property *shared by a class* of animals. That makes the "readable from appearance" half of the definition carry the split, and it was written after the fact. The data actually show **three** groups: name-like entity facts (country, language, HQ: 50–96%), numeric entity facts (years: ~10%), and appearance-readable class attributes (0–14%). |
| 4c | Category attributes leave the image through a different, earlier route | D5 stage-1 curves (n = 32 per layer) | **W** | The supporting curves have 32 rows per point (3.1% steps). P16 (n = 128) and P17 (the text-position two-hop test) were deferred. There is also an alternative nobody has tested. In the head install, the *base image stays visible*. A class attribute is readable from the base's appearance through any other head or position, so the base re-asserts it. An entity fact needs identity, which the install replaces. Low transfer can therefore come from **redundant visual evidence**, with no separate route needed. Test it: knock out the base image's other routes during the install (route_knockout's `readout_all`), and see whether category transfer rises. |

### 1.5 Routers carry which attribute was asked

| # | Claim | Experiment / file | Verdict | Problem |
|---|---|---|---|---|
| 5a | A second set of heads sits in blocks 19–21, just before the movers | `attribute_switch_sweep.py`; ATTRIBUTE_SWITCH_FINDINGS.md | **S** | Qualitatively this replicates Zhang et al. (question information arrives earlier). The novelty is the head-level localization, not the ordering. |
| 5b | 8 heads alone transfer the asked attribute at the first token (87%; 87% held-out); restoring them removes 96%; 8 random heads do nothing | `logs/attr_head_trace/flags/..._n84.json`; `results/tier3/attr_heads/{sel_A,eval_B_rankA}.json`; RECONCILE_ROUTER8.md | **S-** | (i) First token only; the full answer is **58.3%**. (ii) With the donor asking language, the top-8 reaches only 40.5% (P19). (iii) Run on the controlled `Answer:` prompts, not VADE templates (B5 / P32 open), while the movers were measured on VADE templates. (iv) Never cite P6's own "top-8"; it is a different set. |
| 5c | The routers recur on brands / celebrities (4 heads in all three top-8s), with more redundancy | X2b `results/paper/x2b_attr_trace_*.json` | **S** | On those entities the top-8 alone transfers only 16–24%, and phases 2–3 are non-monotone in k. The routers are *located* there, but 8 of them do not *suffice*. Say so plainly. |
| 5d | Movers from one run plus routers from another (18 heads) give B's answer to A's question 79% of the time | E4 `results/circuit_compose/flags` (78.8%, n = 548) | **S on flags; omits a failure** | With each entity's own heads, composition **fails on brands (0.0%) and celebrities (15.6%, n = 64, partial run)**. Whole-window patching still composes (82–88%). On flags, 17.7% of composed outputs have the right entity in the wrong format. The likely cause is weak movers (entity top-8s install only 25–42%); the P0 common10 rerun will tell. Until then, do not imply that composition generalizes. |

### 1.6 The answer is looked up in late MLPs at the answer position

| # | Claim | Experiment / file | Verdict | Problem |
|---|---|---|---|---|
| 6a | Freezing last-token MLPs 23–26 at their clean values removes the movers' entire effect | E2; P10 `results/tier3/severed_loo_n128_s1/summary.json` (0 / 0 / 3.1 / 0%) | **S-** | Freezing at **base** values does two things at once: it stops the MLPs reacting, and it re-writes the base's answer, because these MLPs carry most of the answer logit. The @mean control separates the two, and there the effect does *not* vanish entirely: with all four frozen at the mean, **language keeps 25.8%**. In E6, freezing 23–26 at the mean leaves 36.7% (image) and 20.8% (text). Write "at base values", and give the @mean numbers. |
| 6b | Freezing them at a third country's values makes the model output that country's answer | P10 (100 / 66.4 / 89.1 / 100%) | **S-** | Given 6e, this is close to expected: overwrite the main direct writers with another run's values and you get that run's answer. It shows the MLPs **carry** the answer. It does not show they **compute** it from the movers' entity. The better evidence for a lookup is already on disk and should be cited: the item × attribute interaction appears in MLP outputs at blocks 24–26 (0.08 → 0.40), while the residual stays ≤3.4% through block 22 (C1 / R13.1); and the @base freeze removes the install. |
| 6c | The lookup is spread across 23–26 (any three frozen still remove it); block 25 is a bottleneck for calling_code and currency | P10 LOO | **S-** | At base values, yes. At the mean, with one block left free, **language keeps 43–51%**, so "any three remove it" is false for language at @mean. The block 25 bottleneck holds for calling_code (0.8%). For currency it is partial (21.9%). |
| 6d | Block 27 formats but does not decide; late attention barely matters | P10; E2 | **S- (flags only)** | By DLA, MLP 27 is the **largest single direct writer** (5.1–10.2 logits, 23–41%), so "does not decide" depends on the @other test. Say that. "Late attention barely matters" holds on flags only. On brands / celebrities, freezing late attention *raises* transfer (64.6 → 73–84%, C6). On Idefics3, freezing attention 25–31 never hurts and often helps. |
| 6e | These MLPs write 17–22 of a ~22–25 logit answer; the mover heads write under 1.2 | DLA `logs/tier1/e2_dla_*.log` (re-checked) | **✗ (misattributed)** | 17.5–22.3 is **MLPs 23–27**. MLPs **23–26 alone write 9.9–11.6** (~41–47%); MLP 27 alone writes 5.1–10.2. The "<1.2" is all attention in blocks 21–23, not the movers. Recompute DLA for exactly {common10} and {MLP 23–26}, or change the text to "MLPs 23–27" and "attention in blocks 21–23". |

Re-checked DLA (gold_minus_mean, flags):

| attribute | MLP 23–26 | MLP 27 | total |
|---|---|---|---|
| capital | 11.6 | 9.7 | 24.9 |
| currency | 10.2 | 10.2 | 23.9 |
| language | 10.6 | 5.1 | 21.6 |
| calling_code | 9.9 | 9.4 | 24.7 |

| # | Claim | Experiment / file | Verdict | Problem |
|---|---|---|---|---|
| 6f | Trained masks on the 23–26 neurons give attribute-selective edits that a uniform blend does not | P4 `results/tier3/head_das_gate0.5/`, `results/tier3/head_das_e3_scores/` (final 59–88 vs 16–70; calling-code leak 10–14% vs 93–94%) | **S-** | (i) The masks are **dense**: n_selected = 0, gates graded over 0.02–0.98. **[Review C11: the gates are a temperature artefact; logits move ≤0.042 in 63 steps at lr 1e-3, so do not interpret mask sparsity.]** (ii) Iso is still only 49–53% for language and capital, so the selectivity is relative. (iii) The baseline (gate 0.5) is weak. The comparison reviewers will want, matched-budget DAS / DBM / SAE / PCA (PAPER_TODO §6, P0), has not been run. The E3 readout edit (entity-swap index 0.00–0.05, G1) is the cleaner selectivity result; lead with it. |
| 6g | The lookup replicates on brand and celebrity birth / founding years | X2 `results/paper/x2_severed_*` | **M** | (i) The freeze span was **22–27**, not 23–26. (ii) The install effect being removed is small: first-divergence source hits 22.7% (brands) and 7.8% (celebrities), and text-matched 9.4% / 0.8%. So "kills the install" removes very little. (iii) @other → third item 97–98% is strong, but it has the caveat in 6b. A fair wording: "the late MLPs carry the year (frozen @other they write a third item's year 97–98%), but the movers barely deliver it." |

---

## 2. Things the draft leaves out that a reviewer will find

1. **The draft names one model, so its framing is single-model.** The cross-model evidence is mixed:
   - InternVL3-8B shares Qwen2.5-7B's language model, so it does not count as generalization.
   - On Idefics3 (Llama-3.1) the windows were **hand-picked**, after both automatic rules misfired.
   - The Idefics3 read is **distributed**: no window of ≤3 blocks exceeds 4.7%, against Qwen's 21–23.
     **[Corrected 2026-12-08, review C5]** It is two-wave (blocks 16–19, then 24); 4.7% holds for capital only.
   - Its top-8 install reaches only 17–74%, against ~90% on Qwen.
   - Its routers sit *before* the movers rather than overlapping them.
   - Late attention behaves differently there.

   Either report Idefics3 honestly as "same circuit shape, different concentration", or frame the paper as a
   Qwen2.5-VL case study.
2. **Necessity is weaker than sufficiency throughout.** The draft leads with sufficiency numbers (95%, 87%, 79%).
   The necessity numbers are smaller:
   - zeroing the movers leaves language at 75.6%;
   - with mover keys cut, 45% still gets through (P27); **[review C4: that arm cut every head of 21–23]**;
   - the @mean MLP freeze leaves language at 26%.

   Say it plainly: the circuit is the dominant path and has backups, and language has a mover-independent route
   (E3, `survivors`).
3. **The "full swap is an upper bound" rule fails at image positions** (P1: DBM 53–62% vs the full swap's 37.5%).
   Any sentence that uses an image-position ceiling as a bound needs this caveat.

---

## 3. Cross-cutting methodological issues

| Issue | Where it bites | Fix |
|---|---|---|
| **Inconsistent metrics.** First-token transfer (routers, severed `src 1st`), full-answer exact match (head_cross), VADE text-match cause (head_swap_vade), stored-label vs own-answer golds | Percentages are compared across claims that use different readouts (e.g. routers 87% first-token vs movers 88.5% full-answer cause) | One table in the paper giving each number's readout; report first-token *and* full answer everywhere |
| **Intervention types differ.** Continuous every-step replay of the donor's per-step values (matched alignment) vs prefill-only patches | Matched-step replay on a recipient with a different prefix is the M3 artefact (calling_code's 33% cross-question cell) | State the alignment for each number; use hold0 / step0 as the controls they are |
| **@base freezing** | 6a, 6c, 6g, E6 freezes | Lead with @mean (or resample) freezes; use @base only as the "writes the answer" arm |
| **Zero-ablation** | 1e | Add a mean-ablation arm (cheap: `vrh_ablation` already has the machinery) |
| **`delta_resid` rankings over windows with blocks ≥22** | 2a's top-10 overlap; any top-k ranked past the handoff | Rank inside the handoff window, or rank by sufficiency |
| **Effective n is entities, not pairs.** 84 countries; 25 held-out test countries in P3; ~64–128 pairs in many runs | Every CI | Country-clustered bootstrap throughout (PAPER_TODO §8) |
| **Stimuli.** Fixed-canvas renders: the object is 8 (flags) to 16 (faces) tokens, the background is identical | Ecological validity; it also makes `seq:before` a null by design (and P8 shows it is not quite null: 15.6%) | Say so in the setup. One natural-image check (e.g. real photos of the same celebrities) would help a lot |
| **Prompt format.** Routers and composition use controlled `Answer:` prompts; movers use VADE templates | 5b, 5d, the variance decompositions (B5, C1) | P32 (attr_capture on VADE templates) |
| **Numerics.** sdpa vs eager base-kept 90.6% vs 78.1% (G7); the cached engine drifts beyond tolerance (P26, max \|Δlogit\| 0.23) | Attribute-switch numbers produced by the cached engine | Report the backend for every number; either re-verify the cached engine or give a justified tolerance |
| **Pruning checks only the source** | Base-side accuracy on cause rows is not guaranteed (56% on brands / founded_year) | Report clean base accuracy next to each install |
| **Hand-chosen windows, 32-row stage-1 curves (3.1% per row)** | Idefics3; D5 | Rerun at n = 128 with a robust plateau rule (PAPER_TODO §0) |
| **Stale numbers in the repo docs** (Z2–Z15) | Any number copied from the README / ATTRIBUTE_HEAD_EXPERIMENTS | Quote only from the run reports / JSONs; e.g. the name-rank null is 52.4, not 39 or 78.5 |

---

## 4. Literature review and gaps


The full annotated review, with a reference list, is in [PAPER_LIT_REVIEW.md](PAPER_LIT_REVIEW.md).

How it was checked:
- **[V]** entries were checked against arXiv, ACL Anthology or the venue pages this session.
- These three claims were re-checked by hand against arXiv: Venhoff's Qwen2.5-VL result, Zhang's text-mediated route, and Lv's mechanism.
- Most of the methods references are still **UNVERIFIED**: RAVEL, DAS, pyvene, Makelov, the activation-patching best-practice papers, MIB, and DBM/De Cao.
- The citation scans of Cohen and Nikankin were not finished.

### 4.1 What the intro's citations actually show, and where the intro misstates them

| Paper | What it actually shows | Fix to the draft |
|---|---|---|
| **Cohen et al.**, ACL 2025, arXiv:2412.14133 | PopVQA: recall is up to ~18% worse when the entity is shown; Qwen2-VL drops only 4.3 pts. Mechanistic tests (cross-patching image tokens, freezing them, attention knockout) are on **LLaVA only**, with critical layers ~15–24. No heads or MLPs are named, and there is no image↔text swap. | "Entity resolved late" is fair. Note that the evidence is from LLaVA, not Qwen. |
| **Venhoff et al.**, NeurIPS 2025, arXiv:2512.03276 | Sublayer attribution patching. LLaVA-style VLMs use only the late last-token site. **Qwen2.5-VL-7B and Gemma-3-12B are the high-performing models and use the same two sites as their backbone, including early MLP and attention at the entity tokens** (§3.2, re-checked). They patched only the LLaVA models. | **This contradicts the draft's framing**: a late lookup at the last token, with no subject enrichment, on the *same model*. The paper must answer it. The repo has the material: D7 (facts are not decodable at image tokens until L24; ≤0.06 through L23) and D1 (every single sublayer and 1–5-block span reads 0% at image positions). But two repo results show early LM blocks *do* write entity information at image tokens: P7 (`blocks:10@10` swaps 78–97%) and P22 (freezing image-side entity MLPs 4–9 @base drops the entity patch to 32.3%). Reconcile them: early processing at the image refines *identity*; the *fact* lookup is late. |
| **Zhang et al.**, CVPR 2025, arXiv:2411.18620 | Attention knockout on LLaVA. The route is **text-mediated**: image → question tokens (general features in low layers, question-relevant objects in middle layers) → last position in higher layers. Direct image → last flow is negligible in most tasks. | **The intro misstates this.** Zhang does not show "image info reaches the answer position in later layers" by a direct route. Cite it as the contrasting result. Then cite Salazar et al. 2026 (arXiv:2607.03358: both routes exist, the choice depends on task, data and prompt, and one route substitutes when the other is ablated). The repo's own E5/E1 results show the direct route plus a question-token fallback. |
| **Nikankin et al.**, NeurIPS 2025, arXiv:2506.09047 | Head- and neuron-level circuits (AP-IG) for image vs text versions of five tasks, **including factual recall**, on Qwen2-VL-7B, Pixtral and Gemma-3. About 18% of components are shared (≈0 at data positions, ~12% query, ~38% generation). Swapping *component membership* of the query/generation sub-circuits across modalities keeps faithfulness high ("functionally equivalent"). Alignment appears only late. Back-patching barely helps factual recall. | **"None of this work identifies which components … or whether they carry the same thing for both modalities" is overstated.** Nikankin asks exactly the second question, at component level. Defensible version: *no prior work names the heads that carry the entity, or swaps their **activations** across modalities.* Also expect a reviewer to ask why the draft finds the *same* 10 heads when Nikankin finds ~12–38% overlap. Answer: their top-p% AP-IG circuit membership vs a causal head trace; and the draft's own overlap number (2a) is the weak one, so lead with the install. |

### 4.2 Prior work the draft is missing, by threat level

**High: this work already contains "move → recall" (text LMs).**
- **Lv et al. 2024** (arXiv:2403.19521, re-checked):
  - task-specific heads pass the subject to the final position;
  - an MLP amplifies or erases the head outputs;
  - a deeper MLP turns the subject into the answer, as an implicit `get_capital(X)`;
  - they even name a GPT-2 "mover head".
- **Biran et al. 2024** ("Hopping Too Late", EMNLP, arXiv:2406.12775): attention moves the bridge entity to the last token, and last-token MLPs answer the second hop. Venhoff's and Cohen's "two-hop / too late" framing comes from here.
- **Merullo et al. 2024** (NAACL): last-token FFN "function application".
- **Yan & Jia 2025** (EMNLP).

→ "See → move → recall" is **not** new as a mechanism shape. The draft's contrast with "text-LLM recall (Geva 2023)" is also unfair:
- Geva credits MLPs with 31–41% of attribute extraction.
- **Choe et al. 2025** (EMNLP, arXiv:2509.08778) find that *Qwen* text models rely on early attention more than early MLPs.

Part of the "unlike text LMs" contrast may therefore be a property of Qwen, not of the modality. The repo can test this directly: run the text-named condition through the same early/late MLP freezes (P22 began this).

**Medium: partial anticipation of specific claims.**

| Paper | What it anticipates | What it lacks |
|---|---|---|
| Kim et al. 2025 (arXiv:2509.17588) | A sparse set of mid-to-late heads carries image→text in 10 LVLMs (incl. Qwen2-VL, InternVL2.5). Selection depends on object *semantics*, and the flow goes direct to the final token. This is claim 1's shape. | Object identification only: no facts, no text comparison, no entity/attribute split |
| Wu et al. 2025, Semantic Hub (ICLR, arXiv:2411.04986) | Shared cross-modal intermediate representations, with interventions (LLaVA, Chameleon) | Representation level only, not heads, not entities. This is the prior for "one modality-invariant code" |
| Luo, Darrell & Bar 2025 (ICML, arXiv:2410.22330) | Cross-modal **task** vectors | Closer to the routers than to the movers |
| Dumas et al. 2025 (ACL, arXiv:2411.08745); Fierro et al. (arXiv:2410.14387: subject enrichment is language-independent) | The cross-lingual analogue of cross-modal interchangeability | — |
| Basu et al. 2024 (NeurIPS, arXiv:2406.04236) | **Early** MLPs store information in LLaVA | A second contrast for claim 6 |
| Feucht et al. 2026, OCR heads (arXiv:2609.18823) | Heads that write object names | The "heads write the name" result (3b), for objects, not entities |
| Wu S. et al. 2026, Entity Identity Confusion (arXiv:2605.06096) | Image→entity binding and entity→knowledge are separate stages in multimodal editing | Converging support for the split |
| Shahgir et al. 2026, VLMs Need Words (arXiv:2604.02486) | Images get converted to a name-like code | Converging support |

**Terminology collisions.**
- **"Router heads"**: Hua, Yun & Pavlick 2025 (arXiv:2507.01790) already use the term for heads that select *which modality* to follow. Lietzow et al. 2026 (arXiv:2606.28273) have "routing" heads. Rename the draft's routers ("query heads" / "relation heads", after Chughtai et al.'s relation heads) or distinguish them explicitly.
- **"Mover heads"**: credit IOI's name movers (Wang et al. 2023) and Lv's "mover head".

**Same-model, head-level comparison sets (already partly in the repo).**
- Park et al. 2026, Visual Retrieval Heads (arXiv:2608.27417).
- Lietzow et al. 2026.
- Salazar et al. 2026.

Report the movers' overlap with each one's lists; `head_overlap.py` already does this.

### 4.3 Gap analysis: what is actually new

| Claim | Status | Prior work | What only this paper shows |
|---|---|---|---|
| 1. ~10 heads carry the image→answer entity transfer | **Partly anticipated** | Layer window: Cohen, Neo, Nikankin. Sparse mid-late image→text heads: Kim 2025 | The specific head set for **entity fact recall**; its sufficiency vs the full image; held-out-entity selection; block-matched necessity controls; transfer to brands / celebrities |
| 2. Same heads, interchangeable outputs across image and text | **Partly anticipated** | Nikankin (membership swaps, late alignment); Semantic Hub; Luo; Dumas | Head-level **activation** interchange between modalities (91.7% = same-modality donor), with self and random controls. This is the strongest novelty. Fix 2a/2b, and replicate on brands/celebrities with common10 before leaning on it |
| 3. Movers carry identity, not the attribute | **Novel in VLMs**; agrees with Lv | Contrasts with text work where heads move **attributes** (Geva 2023 extraction heads, Nanda fact-finding, Chughtai subject heads, Ferrando 2025) | The cross-question test and the variance decomposition (77–89% item, 3–15% question). Worth stating as a contrast |
| 4. Appearance-readable category attributes bypass the movers | **Novel**, but **weakest internally** (4b, 4c) | No component-level precedent | Needs the redundant-visual-evidence control before it is a claim |
| 5. Routers carry which attribute was asked | **Partly anticipated** | Geva 2023 (relation propagation before extraction); Chughtai relation heads; function vectors; Zhang (question info arrives earlier) | Head-level, held-out, and **compositional** (movers × routers → a new answer); but flags only so far (5d) |
| 6. Late last-token MLPs do the lookup | **Established in text LMs; contested in VLMs on this very model** | Text: Lv, Merullo, Biran, Yan & Jia. VLM: Basu (early MLPs, LLaVA), **Venhoff (Qwen2.5-VL-7B uses the early entity site)** | The third-entity freeze; the variance-decomposition onset at 24–26; attribute-selective neuron masks scored on VADE. The paper must engage Venhoff head-on |
| 7. Cross-model replication | **Novel**, but mixed results (§2.1) | Nikankin, Venhoff and Kim span several models but none replicates a head-level entity circuit | Idefics3 (Llama LM) also answers Choe's Qwen-specificity worry, *if* the result is stated honestly |

### 4.4 Suggested repositioning

1. **The contribution is not the shape "move → recall".** That shape is in Lv 2024 and Biran 2024. The contribution is:
   - (a) the source is image tokens, and the **same heads and the same activations** serve a named entity;
   - (b) what moves is **identity**, not attributes (contrast with Geva, Chughtai, Ferrando);
   - (c) a head-level, causal, held-out account, with the attribute question routed separately and composable.
2. **Rewrite the "None of this work…" sentence** along the lines of 4.1, and **fix the description of Zhang**.
3. **Add a paragraph on Venhoff** that sets out where the two papers agree and where they differ. Agreement: Qwen2.5-VL resolves the entity early, which is why it barely degrades. Difference: early LM blocks at the image refine identity (P7, P22), but the facts are not written there (D7) and the fact-specific item × attribute interaction appears only in last-token MLPs 24–26 (C1). That would turn the most dangerous citation into support.
4. **Rename the routers.**

### 4.5 Late additions from the scoop and methods search (arXiv / OpenReview, 2026-10-21)

**Closest prior work: an anonymous ICLR 2027 submission.** "Localizing and Disrupting Entity Identification in Vision-Language Models" (OpenReview `2M35KkgY5g`). Read in full, 2026-10-21, from the PDF the user supplied.

What it does:
- **Intervention.** It mean-ablates attention: each head's `o_proj` input at every position is replaced by its mean over the sequence. Layers are 0-based. Windows of up to 4 layers are swept on Qwen2.5-VL-7B (up to 5 on Qwen3-VL and Gemma-4, 2 on LLaVA-1.5).
- **Measure.** Recognition = the model answers `known,<name>` on an identity probe with a `known`/`unknown` output contract. Controls are separate perceptual probes on the same image: dominant colour, "contains text", "contains a circle".
- **Result on Qwen2.5-VL-7B: a gate at layers 16–17.**
  - The knockout removes 89–99% of recognition on the known tiers, while 3–18% of control answers change.
  - General VQA drops 1–3 pts.
  - On face edits, the edited hair colour is still reported correctly on 99% of images, while the name survives on only 15% of them (58% before).
  - Five heads carry most of the effect, 16.1, 16.14, 16.17, 16.20 and 17.21: logos drop from 96% to 3% when those five are ablated, vs 88% after five random heads.
  - In a logit lens, the correct name becomes positive at the last position only from layer 22.
- **How Qwen fails under the knockout.** ~90% of answers become `unknown`; another entity is named in ≤8%. With the open occupation prompt, which has no `unknown` option, explicit "unknown" answers rise from 2% to 62% (highly known) and from 8% to 85% (known). The authors call this "a refusal, not a substitution".
- **Their stated limitation.** The knockout is necessary, not sufficient. It "does not distinguish disruption of identity-relevant visual processing, retrieval, confidence, or answer production."
- **No text-named control.** At no point is the entity named in text under the knockout.

What it means for our draft:
- **It pre-empts a weaker form of claim 1 on the same model:** a few mid-network heads are necessary for entity recognition.
- **It does not touch our main claims:** sufficiency, the movers' content, the cross-modal swap, the routers, composition, or the late-MLP lookup.
- **The two papers fit together.** Their gate (16–17) lies *upstream* of our movers (21–23). Their name logit turning positive at L22 matches our readout onset (L23–24).
- **Their heads are not our routers or movers.** Ranked by our own question-swap traces (`delta_resid`), the five gate heads sit at 32–143 of 224 on flags, 64–165 of 224 on brands, and 74–176 of 196 on celebrities. No mover lies below block 21.
- **On our data their layers have a definite role.** Blocks 16–17 are where the *question* starts moving to the answer position (question swap 98.8 → 78.6 → 28.6% at blocks 16 / 17 / 18; ATTRIBUTE_SWITCH_FINDINGS §1). They are *not* where identity is built at the image tokens (P7: swapping the LM's writes at image positions in blocks 10–19 transfers 0–6%).
- **So their "gate" may act on the answer side rather than on recognition:** a familiarity / abstention control, or routing of what was asked. Their own limitation allows this.
- **Tested (X5, flags, 2026-10-21, `results/gate_knockout/flags_full/RESULTS.md`).** The paper's knockout
  does not remove recognition here:
  - open identification stays at 100%;
  - fact recall stays at 95-97% on images and 99% when the country is named in text.
  - Only the `known`/`unknown` contract breaks: the 5 heads give 81.7% `unknown`, vs 0% for random heads.

  On flags it is therefore an abstention / confidence gate, not an entity-recognition gate. Brands and
  celebrities are still to run.
- **Dissected (X6, flags + celebrities, 2026-10-22, `results/gate_heads_probe/*/RESULTS.md`).**
  - **Where they look.** At the answer column the 5 heads attend to the question / instruction text, not the
    image (image ≤0.1; 17.21 also reads the assistant prefix).
  - **No direct vote.** Their direct write on `known`−`unknown` is about 1% of the gap.
  - **The decision flips.** Knocking them out moves the gap from +1.92 to −0.24 (flags) and from +0.35 to
    −0.80 (celebrities), while random heads leave it alone.
  - **No identity, graded familiarity.** Swapping in another entity's values transfers the name 0% of the
    time. Swapping in a blank image's values makes 34% (flags) / 78% (celebrities) of answers `unknown`, and
    a degraded image's 11% / 47%.

  These are question-reading familiarity / abstention heads, not entity-recognition heads.
- **Implication:** cite it as complementary necessity evidence. Lead with claim 2 (cross-modal activation interchange) and composition, not claim 1. Offer the reconciliation above in the related work.

**The team's own ARR submission ("Dissecting Selective Control of Factual Attributes in VLMs", VADIS; ARR Oct 2026, forum `WpZAr8iEUi`).**
- `../VADE/main (1).tex` §"Do Visual and Textual Entities Share Attribute Subspaces?" has the matching section. It concludes the structure is only "partially shared".
- The search agent reports that the submitted abstract gives **24% mean retention** for image↔text DAS-subspace transplants. That figure is not in the local .tex.
- Next to this paper's 91.7% and "one modality-invariant entity code", reviewers who see both papers will flag the gap.
- Reconcile them explicitly. The two numbers measure different things:
  - the site (residual at the image or entity tokens, layers 10–20, vs mover-head outputs at the answer column after the handoff);
  - the object transplanted (a trained attribute rotation vs raw head activations);
  - the metric (floor-corrected retention vs transfer rate).
- One line: "below the handoff the two pathways encode attributes differently; at the movers they carry the same entity."

**Critiques to answer.**

| Critique | Claim it threatens | Response |
|---|---|---|
| Wang, Wang & Ding, "The Alignment Illusion in MLLMs" (NeurIPS 2026, arXiv:2609.30210, checked): visual–text cosine similarity can be weight-induced and blind to the content (noise images still score as similar) | The cosine of 0.93 (2d) | The causal install (91.7%, self 0%, random 0%) is immune to this. Lead with it, and treat the cosine as secondary. A noise-image control on the cosine would be cheap. |
| Kadir & Sonntag, arXiv:2610.13111 (checked): visual-head discovery depends on scoring choices; layer-matched random controls are needed; steerability does not separate discovered heads from random ones | Head selection (1b–1e) | The repo's block-matched randoms and held-out selection already meet the necessity bar. Say so explicitly, and cite this paper as the reason. |
| Wang & Veitch, "Does Editing Provide Evidence for Localization?" (arXiv:2502.11447): optimal edits at *random* sites can work too | The trained MLP masks (6f) | Add a random-site trained-mask control (same budget, e.g. MLPs 10–13 or random neurons) |
| Mueller 2024 (arXiv:2407.04690: counterfactuals miss over-determined causes); Rushing & Nanda 2024 (self-repair); Li & Janson 2024 (optimal ablation, arXiv:2409.09951) | The necessity results (1e, §2.2) | Use them to frame the backup routes; replace zero-ablation with optimal or mean ablation |

**Other new priors.**
- **Agarwal, "Relation Before Entity: Deferred Commitment in LM Factual Recall"** (ICML 2026 MI workshop, OpenReview `gcgoa7EN4v`). In text LMs, relation information controls the last token 10–16 layers before entity information. This is the text analogue of routers-before-movers (claim 5); cite it.
- **Liao et al., "Brand-as-Memory"** (arXiv:2607.03365). Same models (Qwen2.5-VL-7B plus InternVL3-8B) and logos. Last-token patching shows onset at L19–21, at a matched relative depth. It studies a credibility prior, not facts.
- **Ko et al., "Where Identity Lives"** (EMNLP 2026 Findings, arXiv:2608.30649). Person identity localizes to *early-to-mid* decoder MLPs. It sits with Basu and Venhoff as a contrast for claim 6, and its early-MLP identity result fits the P7/P22 "early blocks refine identity" reading.
- **MMIB** (AL-Dweikat et al., 2026 workshops). Extends MIB to VLMs, including interchange-intervention accuracy. It is relevant to any "first RAVEL-style benchmark for VLMs" claim made for VADE.
- **Cross-check status:** the methods references in PAPER_LIT_REVIEW.md §B3 now check out: RAVEL 2402.17700, DAS 2303.02536, pyvene 2403.07809, Makelov 2311.17030, Zhang & Nanda 2309.16042, MIB 2504.13151, De Cao 2004.14992, and the others in that list.

**Still not found anywhere:**
- the same heads with interchangeable outputs for shown vs named entities;
- attribute-router heads in a VLM;
- cross-question patching that separates entity from attribute;
- a head- or neuron-level late last-token MLP lookup in a VLM;
- flags as stimuli.

These remain the paper's open ground.

---

## 5. Priority fixes before submission

**Wording (no GPU):**
- 1b: say "3 attributes".
- 2a: lead with the installs, not the top-10 overlap.
- 2b: say "leaves the entity position at the same depth", and add P22.
- 2d: drop "≈0 for different countries"; report the offset size.
- 3b: say 8/10 movers, on flags.
- 3e: drop "never".
- 4b: three groups, not two.
- 6a/6c: say "at base", and give the @mean numbers.
- **6e: fix the misattributed DLA numbers.**
- Zhang and Nikankin characterizations.

**CPU:**
- DLA restricted to exactly common10 and MLP 23–26 (the per-head DLA rows exist in `methods/dla/*_report.jsonl`).
- Uncentered and centered cosine, side by side.
- Country-clustered CIs everywhere.

**GPU, already on PAPER_TODO:**
- X2b compose / crossmodal with common10 (decides 2c and 5d off flags).
- Idefics3 windows by rule at n=128.
- Matched-budget DAS / DBM / SAE / PCA vs the MLP readout edit (6f).

**GPU, new:**
- Mean-ablation arm for 1e.
- The redundant-visual-evidence control for category attributes (4c).
- Text-condition early/late MLP freezes, to separate the Qwen effect from the modality effect (4.2).
