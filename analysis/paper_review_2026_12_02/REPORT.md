# Raw-data review of every experiment, and how to position the paper (2026-12-02)

## How this was done

Seven reviewers each read one experiment family from the raw per-row `.jsonl` files, the per-layer
JSONs and the run logs, and recomputed the numbers themselves. No summaries were reused, and no GPU
or model was used. An eighth did a fresh literature pass. Its sources were checked as follows:
- about 60 arXiv IDs checked through the arXiv API;
- Venhoff and Nikankin read in full;
- new 2026 papers checked at abstract level, and flagged as such.

The main session then re-checked the most surprising claims directly against the raw files. Those
claims are marked **[re-checked]**.

| Detail report | Family |
|---|---|
| `detail/A_localization.md` | handoff curves, head_trace, position sets, InternVL / 3B pipelines |
| `detail/B_movers.md` | mover installs, ablation, P9 subsets, head_cross, route knockouts, name projection |
| `detail/C_image_vs_text.md` | text-entity contrast, cross-modal interchange, early / late freezes |
| `detail/D_routers_compose.md` | attribute switch, routers, composition, gate, cached engine |
| `detail/E_mlp_editing.md` | late-MLP freezes, attention cut-off, readout edits, DAS/DBM masks |
| `detail/F_cross_model.md` | Idefics3, brands / celebrities / animals, X2 / X2r |
| `detail/G_early_methods.md` | SAE / PCA / DBM / NDM, VADE DAS, the benchmark itself |
| `detail/H_literature.md` | literature, scoop check, positioning, reviewer objections |

The `scripts/` folder holds the recomputation scripts. Some hard-code scratchpad paths; edit the
paths before rerunning.

---

## 1. Bottom line

1. **The core result survives a line-by-line read, and some parts get stronger.**
   - The movers are a real, tightly cooperating unit. Installing all ten moves the logit
     difference 3.3× (image) and 3.9× (text) as much as the ten single-head installs added together.
     No single head transfers more than 0.8% **[re-checked]**.
   - The heads rank in the same order when the entity is named in text.
   - The text-named donor substitutes for the image donor on three entity types.
   - Mean ablation hurts more than zero ablation.
   - The late MLPs carry the answer.
2. **Several claims are worded more strongly than the data allow.** The biggest:
   - The "text vs image upstream difference" exists only under @base freezing **[re-checked]**.
   - The 87.1% / 88.3% figures are head-*set* transfers, not activation interchange.
   - Blocks 21–23 have a bypass.
   - The P27 "mover keys" arm actually cut every head in blocks 21–23.
   - The Idefics3 read is two waves (blocks 16–19, then 24), not "distributed" **[re-checked]**.
3. **The off-flags failures have concrete, testable causes, and the circuit may not be missing.**
   - **Composition off flags:** the router k-curve goes up, down, then up, and k = 8 sits in the
     dip **[re-checked]**.
   - **X14:** the readout edit was fit to the wrong candidate tokens.
   - **Birth-year cut-off:** a stopping failure **[re-checked]**.
   - **Year attributes under DAS:** the training target is capped at 3 tokens, i.e. the century
     **[re-checked]**.
4. **Narrative recommendation.** Lead with *seen and named entities meet at the same heads*: a
   causal cross-modal interface, then the late lookup. The literature pass found no scoop of this
   (searches not exhaustive). Present composition and site-selectivity as flags-scoped, or rescue
   them with the cheap reruns below.

---

## 2. Corrections: things the paper currently says that the raw data do not support

Ranked by how much they would hurt if a reviewer found them.

| # | Current claim / doc | What the raw data show | Fix |
|---|---|---|---|
| C1 | "Text depends on early entity MLPs (0.9%), images much less (32.3%)" (P22; I repeated this to you earlier) | **[re-checked]** `results/tier3/text_Le4_freeze/summary.json`: that is the @base arm only. @mean gives text 80.1% vs image 84.3%. @base re-imposes the base name's own MLP outputs, which re-write the base answer 96.1% of the time. Also, the image "entity site" is all 144 image tokens (120 of them background), pooled via `ids == m.image_id` (`text_entity_contrast.py:156`), not the 8 object tokens; RUN_REPORT_PAPER.md:132 says "object tokens". `rows.jsonl` for this run is empty. | Do not claim an upstream asymmetry yet. Rerun with an object-only image site and report @base and @mean together. Until then: "the modalities share everything from the handoff on; whether they differ upstream is open." |
| C2 | "Image movers into text runs 87.1%; text top-10 into image 88.3%" as **activation** interchange (PAPER_FLOWS:178) | These install a head *list*, with values taken from the recipient's own source run. The real interchange is `flags_crossmodal` (91.7 / 91.7, 88.8 / 90.9). The 91.7 = 91.7 tie is aggregate: 2 discordant rows each way. | Call 87.1 / 88.3 "same head set suffices in both modalities"; keep the activation claim on `flags_crossmodal` + X13a. |
| C3 | "The 10 movers are necessary" / "restoring the top-8 gives 0%" | **[re-checked]** head_trace logs: with the image patched at L21 and **all 84 heads of 21–23 zeroed** at the last token, cause is still 21.9–67.2%; zeroing one or two of the three blocks leaves 73–92%. Phase-2 restore partly measures base re-writing. Necessity also depends on the patch layer: patched at L21, restoring common10 sends 90.6% back to base (random 3.1%); patched at L16, a question-token route carries 86–95% when only one route is cut, and 45.1% with both cut. | "Dominant route with a text-mediated backup." Add a necessity-vs-patch-layer curve (L14→22); it turns this into a finding. |
| C4 | P27: "all mover keys knocked out → 45.1%" | The `*_movers` arm cuts **every head** in blocks 21–23 (`route_knockout.py`'s EdgeKnockout is all-heads; `run_tier3.sh:322`), not the 10 movers. Single-cut arms exist only in E5, on different pairs. | Relabel. Run a 2×2 on the same pairs restricted to the 10 heads. |
| C5 | Idefics3: "distributed over 16–24; no ≤3-block window exceeds 4.7%" | **[re-checked]** The image curve falls at 16–19 (language 88→41→34→31), stays flat at 19% over L20–24, then falls to 3% at L25; the last-token curve mirrors it (≈47–50 flat, 94 at L25). Same shape for capital and currency. calling_code finishes in wave 1. The 4.7% holds only for capital (calling_code 16–18 = 20.3%). Top-16 heads reach 92–100% of the window ceiling; random-8 reaches 0–4.7%. | "Two-stage read (16–19 + 24), sparse in heads." That is a *more* interesting cross-model finding than "diffuse". The window rule only searched contiguous ≤3-block windows, so it could not see this. |
| C6 | "Head overlap with Idefics3 consensus p = 0.0005" | Circular: driven by four flags traces sharing one image patch. The independent comparison (brands vs flags) is 2/8 heads, p ≈ 0.011–0.017. | Report the independent number. |
| C7 | Layer-28 last-token values (e.g. currency 46.9%, the 17 L28 "other" rows) | They predate the L28 double-norm fix (1073f8c); the "other" answers (' Tatar', ' Bokmål', CJK) are the bug's signature. | Drop or rerun L28 cells. |
| C8 | `seq:before` is a guaranteed null (CLAUDE.md) | It reads exactly 5/32 = 15.6% at L0 and L1 in all three entities, while rings 3–4 read 0 at every layer. The exact equality is suspicious. | Per-token rerun at n=128 before using it as a null. |
| C9 | X12 "holds on all three entities" | Birth year: under self-only attention the year is correct but generation never stops (`' 182104140'`; 37/84 rows have the clean prefix then extra digits) **[re-checked]**. The brands zero-attention arm emits empty strings on 112/128 founded_year rows. Zeroing MLPs makes the model answer in **Chinese** (33–55% of outputs from L20–26); on celebrities occupation, 63/84 are correct Chinese answers. | State it for single-span answers. Note that late cross-position reads are needed to *stop* multi-token answers. Report the Chinese-answer effect: the MLPs pick the output language as well as the fact. |
| C10 | "MLP 27 formats but does not decide" | It has the largest single direct-logit term (+9.4 to +10.2), but frozen @other it writes the third country on only 0–7%: an amplifier, not a lookup. | Wording is fine; give the numbers. |
| C11 | Trained MLP masks are "graded gates", "dense" | All 8 DBM masks on MLPs 23–26 select 0 neurons. Logits end within ±0.042 after 63 Adam steps at lr 1e-3; selection needs > 0.046 at T = 0.01. The gates are a temperature artefact. Early DBM/NDM masks are ~0.5 blends (53–62% of logits positive, including at the null L24). | Do not interpret mask sparsity. Raise `mask_lr`, use ≥2 seeds (two identical L16 runs differ by 7 points). |
| C12 | SAE/PCA baselines "2.2% / 19.2% cause" | flags/language has 48 cause rows where base and source share a label ("Spanish"); the SAE's 1.5% is exactly 48/3288. A no-op scores 2.37% on pruned flags/language, which equals DBM@L24, NDM@L14 and RLAP/DBM at L22–26: those are null runs. PCA "cause" is whole-entity transfer (it leaks the source's other attributes 59–63%). The committed scores were made with an older score.py; under the current one the real-only vs Kaggle SAE contrast disappears. | Re-score everything with the current scorer. Drop same-label rows. Add an explicit no-intervention row to every table. |
| C13 | DAS fails on year attributes (VADE manuscript) | **[re-checked]** `VADE/methods/common/targets.py: MAX_ANSWER_TOKENS = 3`; Qwen splits digits one per token, so the target is the century, and base and source share the century on 46–52% of cause rows. | Retrain with ≥5 target tokens, or drop the claim. |
| C14 | Benchmark labels | **[re-checked]** `ground_truth.json` gives Argentina's language as "Guaraní"; the model answers Spanish 0/138. It alone causes most language misses (P3 language 93.8 → 97.9% without AR) and the random arm's 2.2%. Language templates v3/v6 ask "a language spoken", so Twi/Chichewa/Creole answers are correct but scored wrong. Currency: ZMK vs ZMW; clean accuracy is only 82.6%. Base correctness on cause rows is only 58% (brands founded_year). | Fix the labels (AR; check NA, UZ, BZ, BD, ZM currency) or score against the model's own answers, and re-score. This raises several headline numbers. |
| C15 | Attribute-switch numbers | All headline runs used the cached engine (hash a3c6a29c). In `text_full_cached_b64`, self arms that should reproduce clean differ from clean on 12.5% of arms (5 base prompts). P26's verify ran one arm and crashed. Pooled rates move < 1 pp, but the differences cluster at L19–21, where the "block-19" cells are. | Report this; the cells that differ at L19–21 cannot be relied on. |
| C16 | vrh_ablation clean baseline | Garbled correct answers ("Reykkjavik", "37." for 374, `addCriterion`) differ by run: P2 vs X11 share only 586/672 identical texts, and clean currency is 82.7 vs 77.4. Likely batched left-padding (untested). The paired −51 / −62 pp results still hold. | Rerun the clean arm at batch size 1, or length-sorted. |
| C17 | head_cross "−16 pp shift is open" (PAPER_TODO §1) | Already settled: it is entirely calling_code; step0-hold gives −1.1 pp. `cross_n256` is truncated (1,082/8,192 rows). R10 (`head_swap_vade/flags`) was killed mid-run (KeyboardInterrupt), so language was never scored, not left out by design. | Close the TODO; relabel R10. |

---

## 3. Findings that are in the data but never written up

These are the review's main yield. Several are paper-worthy.

**For the central claim (seen = named).**
- **N1. Same head ordering in both modalities, at head level.** P9 singles, pairs and leave-one-out
  rank 23.4 first, then 22.19 and 21.1, for both image and text (`mover_subsets/heads_rows.jsonl`).
  All 45 pairwise interactions are ≥ 0. 22.13 and 23.17 contribute nothing in either modality.
  These are also the two heads with the weakest name projection (rank 23 / 25 vs 1.4–10), so two
  independent experiments agree head for head.
  → Make this a main-text panel: "same heads, same roles, same synergy."
- **N2. Failures are the same items in both modalities.**
  - P(text fails | image fails) = 0.79–0.95, against P(text fails | image ok) = 0.02–0.13, in every
    run.
  - On flags, excluding currency, cross installs hit 172/172 (image) and 172/174 (text).
  - The 15 rows that fail in all four arms are all currency.

  Strong evidence for one mechanism.
- **N3. The text payload is *stronger*.** In all 5 crossmodal runs, mean(ld_cross − ld_same) is
  positive into image and negative into text. Text-run mover values push harder toward the source
  whichever run receives them (rough t ≈ 5–9; not formally tested). Same identity, different
  strength: unreported, and a natural fit for the image-vs-text recall gap (Cohen; Ashok).
- **N4. Image entity transfer ends about half a block earlier than text.** Entity@22 is 67% vs 87%
  (54 image-only vs 11 text-only failures). The text entity@L0 = 88% is a patch-site artefact:
  multi-token names fail, single-token names read 162/162.
- **N5. Category attributes route differently between modalities.** Brands industry readout@22:
  image 3/53 vs text 49/53; celebrity occupation 13/59 vs 53/59. "Same handoff depth" holds only for
  entity facts. For category attributes on images, neither the image nor the last token carries the
  answer for 7–12 layers, so it must sit at intermediate text positions (a two-hop route; inferred,
  not measured).

**Mechanism.**
- **N6. Superadditivity inside block 23.** At the last token, attention-only / MLP-only / both:
  language 9.4 / 0 / 75.0, capital 9.4 / 6.2 / ~42, currency 3.1 / 0 / 31.2. This is direct evidence
  that the movers' write *feeds* the MLP lookup. Cheap figure.
- **N7. A measured predictor of which attributes the movers carry.** The block where the full-image
  swap collapses predicts common10 transfer:
  - collapse at blocks 21–22 → 50–96% (hq_country, native_language, nationality, native_continent);
  - collapse at ≤ 15 → ≤ 14% (industry, years, animal traits, occupation).

  This replaces the post-hoc "three groups" taxonomy with a single measured variable. Years are
  transported early, but their lookup works: @other writes the third item's year 97–98%. So the
  bottleneck is transport.
- **N8. Coarse-to-fine arrival.** At L23 (69.5% transfer), wrong answers stay in the source's
  region / language family: Belarus/Ukraine → Russian, Iceland → Danish/Swedish, Uganda → Swahili.
  Cape Verde is the one systematic mover failure: capital 56%, calling code 29%, currency 0%, with
  answers 239 / Bissau / 230. The movers carry "small Lusophone African island state", not which
  one. Here the heads *beat* the full-image swap (39%), so the full image is not a ceiling.
- **N9. Late attention fights the install on Llama.** On Idefics3, freezing attention 25–31 at the
  mean *raises* transfer (language 41→78, capital 33→64, brands 17→44). On Qwen brands/celebrities,
  freezing attention 24–27 also raises it a little. So the weak Idefics3 top-8 numbers understate
  what the heads carry.
- **N10. Routers carry the question, not the item.** Giving each row another item's router values
  (donor attribute fixed) keeps its own answer 87–99.6%. Per-head variance on the `attr_capture`
  memmap:
  - router8 heads: 0.96–0.99 question;
  - movers: 0.66–0.97 item;
  - 21.5 is mixed (0.49 / 0.36), and it is in both sets.

  The ICLR gate heads (16.1/14/17/20) are 83–98% question-driven, consistent with the abstention
  reading.
- **N11. Mean ablation injects an "average flag" entity.** 66/75 language errors become "Arabic",
  calling codes become African. Zero ablation gives prior answers (USD, Santiago, English).
  Language's "backup route" is mostly shared labels: after zeroing, languages shared by ≥ 5
  countries keep 98.6%, unique ones 66.7%.

---

## 4. Why the off-flags failures happen, and the cheapest test for each

| Failure | Diagnosis from rows | Cheapest decisive test |
|---|---|---|
| Composition, brands 0% / celebrities 12% | **Routers, not movers.** Routers-alone C.A is 9–22%, while movers-alone B.X is 25–47% and the whole window B.A is 82–88%. A circuit from one consistent run also fails (0.9% / 17.2%), so mixing runs is not the cause. The sufficiency k-curve is non-monotone **[re-checked]**: brands k=4 39.1, k=8 15.8, k=16 32.0; celebrities 49.4 / 23.5 / 68.2. All 14 celebrity successes are nationality↔native_language. | Rerun X13b compose with router_k 4 and 16, or rank routers by sufficiency instead of `delta_resid`. Forwards only. |
| Flags composition's weak pairs | calling_code→language 37%, currency→language 48%; router8 carries only 40.5% when language is asked. `compose_rk16` already gives 76.7 / 80.0 (overall 82.5%). Of the 17.7% "other": 28 are right-entity codes in the base format; 23 are calling codes with appended digits (a stopping failure: 2-digit golds fail 24/54). | Report rk16 next to rk8. Count the stopping failures separately (they give 83.0%). |
| X14 MLP readout edit on celebrities | Near no-op: byte-identical to clean on 79–84% of cause rows, and 0 of 156 nationality flips where the full swap works. The plumbing gates all pass. The candidates are the first token of the stored lowercase label: " united" collides for US/UK (34/84 people), while the model says " the United States." The singular spectrum is capped by the number of distinct candidates, so a higher rank will not help. | Refit `--site mlp_hidden --blocks 23-26` with candidates = the model's own answer tokens at the divergence point (as `head_severed --gold own` does). Zero-GPU pre-check: count first-token label collisions. |
| Years under the movers | Transported early (the image swap collapses ≤ L15); the lookup itself works (@other 97–98%). | Text-position ceilings at L8–24 for years / categories (P17) to find the intermediate holder. |
| DAS on years | 3-token target cap. | Retrain with ≥5 tokens. |
| Idefics3 install weak (17–74%) | Late attention re-reads the base; the read is two-wave. | `head_window_sweep --extra_windows 16-19 24 16.17.18.19.24 16.24` + a late-attention@mean install arm. |

---

## 5. Positioning (from `detail/H_literature.md`, checked against the corrections above)

**Scoop check (Oct 25 – Dec 2, 2026, plus ICLR 2027 submissions).** No paper swaps *activations* of
named VLM heads between a shown and a named entity. None does a third-entity freeze of last-token
MLPs either. Not exhaustive; postings from late November may not be indexed yet.

**Papers to handle:**
- **Venhoff et al.** (same model): conjectures "the same circuit" for image and text from sublayer
  attribution only, and never patches inside Qwen. **Our result is the causal test of their
  conjecture.** This is the strongest framing.
- **Nikankin et al.**: swaps component *membership* (the rest mean-ablated), not activations.
- **ICLR 2027 gate paper**: upstream (16–17), and an abstention gate on our data (N10 supports it).
- **Semantic Hub / Luo / Dumas**: representation- or task-level sharing, not entity content at named
  components.
- **New since October:**
  - Yona et al. 2604.01404, early "entity cells" (supports the text upstream route);
  - Hochman et al. 2606.21345, redundant attribute paths (will be cited against "MLPs 23–26 are the
    lookup");
  - Steele et al. 2607.10248, an additive "router" in text LMs (a precedent for composition and
    another name collision);
  - Park J. 2611.04903, pointer vs writer heads (supports ranking by write);
  - Ashok 2508.18297, recall roughly halves when the entity is shown (motivation);
  - Wybitul 2601.08017, alignment from layer 1 (don't claim "alignment only late").

**Recommended title.** *Seen or Named, the Same Entity: A Shared Attention Interface for Factual
Recall in Vision–Language Models.* Fallback: *From Seeing to Recalling: Entity Transport Heads and
Late Lookup in VLMs.*

**Thesis.** When a VLM answers a question about an entity it *sees*, it reuses the machinery it
uses for an entity it *reads*, at a narrow, causally testable interface:
- **Same depth:** both become decisive at the answer position at blocks 23–24.
- **Same heads, same roles:** ten heads in blocks 21–23, selected on training entities, with the
  same ranking and synergy in both modalities.
- **Interchangeable content:** a text-named donor installs an entity into an image prompt as well
  as an image donor does, for countries, brands and people, and the same items fail in both
  modalities.
- **Shared lookup:** last-token MLPs then turn the entity into the asked value without further
  attention.

The interface is the dominant route, not the only one: a question-token route backs it up. It
covers entity-like facts and not attributes that leave the image early (years, categories), and the
block where the image swap collapses predicts which is which.

**Contributions (main text):**
1. **The causal cross-modal interface.** Activation interchange at parity, on three entity types;
   same head ordering and synergy (N1); the same items fail (N2); the text payload is stronger (N3).
2. **Held-out sufficiency and necessity of the 10-head set.** Block-matched random sets; mean
   ablation; necessity as a function of where the entity enters (C3 → a new finding);
   superadditivity (P9).
3. **A position-local late lookup.** The attention cut-off (stated for single-span answers); the
   third-entity overwrite; the block-23 superadditivity (N6); the MLPs also choose the output
   language (C9).
4. **Scope, with a measured predictor.** Image-swap collapse depth predicts mover transport (N7);
   year and category routes.
5. **Intervention pitfalls.** The literature pass found no earlier explicit statement of the
   last-token cap on multi-token answers. Also: full swaps are not upper bounds; classifier proxies;
   "recognition" knockouts measure abstention; stopping failures masquerade as errors; label and
   no-op floors in benchmarks.

**Appendix / boundary:**
- routers and composition (flags; plus the rk4/rk16 rerun if it rescues brands);
- site-dependent selectivity (flags; plus the X14 refit);
- Idefics3's two-wave read;
- the early-methods baselines as bounded negatives.

**Drop from the main text:**
- the cosine numbers (Alignment Illusion);
- the P22 upstream asymmetry until rerun (C1);
- "MLPs 23–26 *store* facts" (say "convert the entity into the value");
- "router" as a name (collides with Hua, Lietzow, Steele; use "attribute-selector heads").

**VADIS reconciliation (24% vs 91.7%).** They differ on five axes:
- entities: brands/celebrities vs flags;
- depth: L10–20, before the handoff, vs 21–23;
- site: image tokens vs heads at the answer column;
- what is moved: a trained rank-512 subspace vs raw head activations;
- metric: floor-corrected retention vs transfer.

One line for both papers: *before the handoff the modalities' attribute subspaces are only partly
shared; at the movers they carry the same entity.* The 24% source table is not in either checkout;
get it before quoting it.

---

## 6. What to run, in order

**CPU only (days, no GPU):**
1. Fix the flags labels (C14) and drop same-label rows. Re-score P3, X11, X13, the crossmodal runs
   and Phase C with the current scorer. Add no-op rows (C12).
2. A paired equivalence test (row-level TOST, ±5 pp, entity-clustered) on every crossmodal run, plus
   the ld-asymmetry test (N3).
3. Write up P9 (N1) and the block-23 superadditivity (N6). Close the head_cross TODO (C17).
4. The collapse-depth predictor (N7), the X2r gating split re-scored on rows valid for every donor
   question, and swap_trace re-scored by region / language family (N8).
5. A first-token label-collision count for X14 (pre-check for the refit).

**GPU, small (each is forwards-only or one short run):**
6. X13b compose with router_k 4 / 16, or a sufficiency ranking. Decides whether composition goes back
   in the main text.
7. X14 refit with own-answer candidates. Decides whether site selectivity generalizes.
8. P22 rerun with an object-only image site, @base + @mean, on flags + brands + celebrities.
   Decides whether the upstream asymmetry is real.
9. Necessity vs image-patch layer (L14→22), plus a same-pairs 2×2 route knockout restricted to the 10
   heads (C3, C4).
10. A text arm with the name in the image's slot (prompt-order control: in image prompts the
    instruction can attend to the entity, in text prompts it cannot).
11. A cross-modal interchange at MLPs 23–26 (extends "same lookup" from freezes to interchange).
12. One full-coverage head_trace (`--blocks 21..27`) so the phase-1c identity is actually exercised
    (it has never run with full coverage).

**GPU, the generality block (still the top reviewer risk):**
13. Idefics3 non-contiguous windows (`--extra_windows`), then the crossmodal chain on Idefics3: no
    new code. Or LLaVA X4 / Gemma-3 X15: Gemma-3-12B is the model Venhoff and Nikankin used, so
    running there answers both directly.
14. Nested discovery (the window also chosen on training entities) with 100+ block-matched random
    sets (Kadir & Sonntag used 250).
