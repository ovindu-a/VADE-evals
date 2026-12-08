# Paper flows: strongest results, the bar, and three ways to write it (2026-10-29)

Sources:
- every run report, `PAPER_CLAIM_AUDIT.md`, and `analysis/paper_claims_2026_10_24/` (whose numbers were
  recomputed from the raw rows);
- a survey of 16 comparable papers for scale and robustness (§2).

Every number below has its readout attached:
- **full** means a VADE text match on the whole answer;
- **div** means the first token where the two golds differ;
- **1st** means the first answer token.

---

## 1. The strongest results, ranked

Grades: **A** = paper-ready headline. **B** = good, but needs one more run. **C** = appendix or pilot.
Every result below is on Qwen2.5-VL-7B / flags unless stated otherwise.

| # | Result | Headline numbers | Controls already in place | Raw data in repo? | Grade |
|---|---|---|---|---|---|
| 1 | **Ten mover heads (blocks 21–23), selected on training countries, carry the entity to held-out countries** (P3) | full cause 98.0 / 72.2 / 93.8 / 95.4 (capital / currency / language / calling code); block-matched random 0–2.2. Bootstrap CIs over source countries: 94–100 / 58–85 / 84–99.5 / 89–99. 14,052 rows per target, 25 test countries. | held-out head ranking; block-matched random; read-back check | yes | **A** |
| 2 | **Zeroing those heads removes about half of accuracy; random heads remove ≤1.3 pp** (P2) | 88.7 → 38.1 vs 87.4–89.6 (5 random draws); n = 672 per arm | 5 block-matched draws | yes | **A−** (zero-ablation only) |
| 3 | **The movers' activations are interchangeable between a shown and a named entity** (X1) | div: image recipient 91.7 (same-modality donor) vs 91.7 (cross); text recipient 90.9 vs 88.8. Cross-modal self donor keeps the base 99–100%; random heads 0%. Norm matching is unnecessary. | self donor, random heads, norm match | yes | **A−** (flags only, div readout) |
| 4 | **Late answer-position MLPs (23–26) mediate the answer** (P10, DLA, E7) | Freezing them at the mean → source transfer 0 / 3.9 / 25.8 / 1.6. Freezing at a third country's values → that country's answer 100 / 66 / 89 / 100. DLA: MLPs 23–26 write 9.9–11.6 logits, MLP 27 writes 5–10, attention in blocks 21–23 writes <1.2. Replicates on brands/celebrities (third-entity overwrite 82–92%) and on Idefics3 (freezing at base → 0–4%). | base / mean / third-country arms; leave-one-block-out | yes | **A−** |
| 5 | **The same edit construction is attribute-selective at the MLPs and not at the heads** (E3 readout edit + P4) | iso 3.6–21.8 at the heads vs 76–92 at MLPs 23–26, at similar cause. The isolated MLP edit gives cause 44–63 with iso 91–95; the same isolated edit at the heads gives cause ≈0. Fit on 59 countries, evaluated on 25. | random subspace of matched rank gives 0 cause | yes | **A−** as a contrast between sites; B as a claim about methods |
| 6 | **Movers from one run plus question heads from another produce a third answer** (E4) | 432/548 = 78.8% (bootstrap 75–83); random composition 0%; movers alone 91.8%, routers alone 85.6% | random composition; single-donor arms | yes | **B+** (flags only; fails on brands, 0/112) |
| 7 | **Eight heads in blocks 19–21 carry which attribute was asked** (router8) | 1st sufficiency 87.3% held-out (split half); restoring them removes 96%; random 0.4%; full answer 58.3%. A single steering direction flips 95.8% (1st) of held-out countries. | held-out; random heads; shuffled donor; matched-norm random direction | yes | **B+** |
| 8 | **The handoff happens at the same depth for an image and a named entity** (E6) | entity-site swap ≥96% up to L21, 19–20% at L23, 0% at L24, in both modalities; the last token takes over at L23–24 | — | yes | **A** (descriptive) |
| 9 | **The movers carry the entity, not the asked answer** (R11/P5, R13.1) | donor asked the same question 81.2 vs a different one 65.1; the difference is ~0 once calling code is excluded (multi-token replay). Mover columns hold 77–89% item variance vs 3–15% question variance. A seed-1 replication falls inside the CIs. | step0 / hold0; second seed | yes | **B+** ("entity-dominant, question-conditioned"; the conditioning is larger on brands/celebrities) |
| 10 | **Methodological findings** | (a) A last-token patch steers only the first answer token: calling code 3.4 full vs 99.7 1st; prefill-only install 6.2 → continuous 95.3. (b) A trained partial edit beats the full swap (53–62 vs 37.5), so the full swap is not an upper bound. (c) Proxy ≠ causal: SAE selection proxy 0.75 vs real cause 2–19%. | — | yes | **A** (methods) |
| 11 | **Attention cut-off: from block 24 the answer is built without further cross-position attention** (X10) | Qwen: 82% kept with self-only attention vs 2% with MLPs zeroed; InternVL 88 vs 24; LLaVA 0 (self-only) / 79 (zero attention) | — | **no (molab)** | **B** (64 prompts; could become a centerpiece) |
| 12 | **An additive entity + question residual reproduces the composed answer before the late interaction** (X7) | at L24 72.7 (additive) vs 74.5 (real); interaction share ≤3% up to L23, rising to 25% at L27 | target cell left out; scrambled entity | **no (molab)** | **B** |
| 13 | **Early processing differs between modalities** (P22) | freezing entity-position MLPs 4–9 at base → text 0.9% vs image 32.3% (**review C1: @mean 80.1 vs 84.3, no asymmetry; image site = all 144 tokens; downgrade to C until R9**) | mean arm | yes | **B+** (answers Venhoff) |
| 14 | **The "recognition gate" is an abstention gate** (X5/X6) | 5 gate heads → 81.7% "unknown", while open naming stays at 100% and facts at 97% | random heads | **no (molab)** | **B** as a side result |

Appendix only (grade C):
- routes and key knockouts (E5, P27, E11);
- category vs entity attributes (P14 / X2: three groups, not two);
- head overlap with published lists (E10);
- lens illustrations (X9, toptokens);
- the method comparison in the VADE manuscript (raw DAS outputs not local).

### What replicates off Qwen-7B

| Component | InternVL3-8B (same Qwen2.5-7B LM) | Qwen-3B | Idefics3-8B (Llama-3.1) | LLaVA-1.5-7B (Llama-2) |
|---|---|---|---|---|
| Handoff window | 21–23 | 27–33 | 16–24 (hand-picked) | ~17–24 (X8 pilot) |
| Movers / top-8 install (1st) | consensus = common10; 84 / 84 / 92 / **1.6** | 80 / 66 / 92 / **1.6** | 28–78 (spread out) | not run (X4) |
| Routers | — | — | blocks 12–17, top-8 only 23% | lens only |
| Late MLPs | X10: zeroing them drops to 24% | — | freezing at base → 0–4% ✓; third-country overwrite only for currency and calling code | X10: weaker dependence |
| Cross-modal / compose | — | — | — | X4 queued |

**Reading:** the shape (handoff, then sparse-ish transport, then a late MLP lookup) recurs. The concentration does
not: Qwen packs transport into 3 blocks, while Llama-based models spread it out.

---

## 2. The bar set by comparable papers

There are 16 papers in the survey:
- VLM papers: Nikankin [2506.09047], Salazar [2607.03358], Venhoff [2512.03276], Zhang [2411.18620],
  Neo [2410.07149], Kaduri [2411.17491], Cohen [2412.14133], Park VRH [2608.27417], Lietzow [2606.28273];
- text-LM and methods papers: Geva [2304.14767], ROME [2202.05262], IOI [2211.00593],
  Merullo [2310.08744], RAVEL [2402.17700], MIB [2504.13151], Biran [2406.12775].

All are arXiv IDs.

| Dimension | Typical bar (ICML / NeurIPS VLM interpretability) | Us now | Gap |
|---|---|---|---|
| Models | ~3 models from ≥2 LM families, with the headline mechanism run on all of them (Nikankin, Salazar, Lietzow). CVPR: 2–4, often one family. | Full chain on Qwen-7B only. Idefics3 is partial; LLaVA has pilots only. InternVL and 3B share the Qwen LM. | **Largest gap.** Needs one non-Qwen family with the whole chain. |
| Examples | median 500–1,000; costly analyses ~100 | 84 countries; thousands of rows for the main installs; X10 has 64 | Fine, except the pilots. Reviewers count entities, not pairs. |
| Random baselines | present in ~60%; 1–3 draws; size-matched | block-matched, 5 draws (P2) | Above the bar. Raise to 10 draws cheaply. |
| CIs / significance | about 1/3 of papers; the closest ones have them (Nikankin bootstrap ×1000, ROME 95% CI) | bootstrap on only a few numbers | Add entity-clustered CIs everywhere (CPU only). |
| Held-out selection | expected whenever components are selected or trained | heads (P3), router8 (split half), readout edit (item-held-out) | Good. Note that the windows were chosen on all items. |
| Multi-token answers | almost everyone scores the first token | div + full VADE scoring | **Above the bar; sell it.** |
| Prompt robustness | paraphrases expected (Salazar) | movers on 6 VADE templates; routers and compose on controlled prompts | P32 (routers on VADE templates). |
| Patching pitfalls | Zhang & Nanda; Makelov illusion; Wang & Veitch random-site | P1 is our own pitfall finding; no random-site mask control | Add a random-site control for any editing claim. |

---

## 3. Work every flow needs (shared core)

### CPU only (days)
1. Entity-clustered bootstrap CIs on every headline number. The rows are local for #1–10.
2. Pull the X5–X10 raw outputs off molab into `results/`, so #11, #12 and #14 can be re-aggregated.
3. One metrics table: each number with its readout (full / div / 1st) and intervention (prefill vs continuous).
4. Fix the stale claims first (see the reconcile-docs card).

### GPU (small)
5. Raise P2 / P3 to 10 random draws, and add a **mean-ablation** arm for the movers.
6. Rerun **common10** cross-modal and compose on brands/celebrities (already P0). This decides whether #3 and #6 are "flags" or "general".

### GPU (the real one)
7. Run the **whole headline chain on one Llama-family model**. Pick LLaVA (X4, already queued) or Idefics3 at n=128
   with windows chosen by rule. The chain is: handoff, top-k install + random, mean-ablation, late-MLP freeze
   (base / mean / third), and X10 cut-off.

---

## 4. Three paper flows

### Flow A: "From Seeing Entities to Recalling Facts" (mechanism paper; ICML)

**Thesis.** Visual factual recall in VLMs is entity-mediated.
- A few attention heads transport the *entity*, not the answer, from image tokens to the answer position.
- These are the same heads, with interchangeable activations, as when the entity is named in text.
- A separate set of heads transports *which attribute was asked*.
- The two compose.
- Late answer-position MLPs then compute the value.

| § | Content | Results | Status |
|---|---|---|---|
| 1 | Setup: VADE entities, interchange interventions, div + full readouts and why (#10a) | — | ready |
| 2 | **Where:** handoff curves, identical for image and named entity | #8 | ready |
| 3 | **Who moves:** held-out sufficiency, necessity against random, the backups (P27 45%, language route) | #1, #2 | + CIs, 10 draws, mean ablation |
| 4 | **What moves:** entity, not answer; same activations whether seen or named | #9, #3 | + common10 on brands/celebrities |
| 5 | **Which question:** routers, and composition into a new answer | #7, #6 | + composition with common10 off flags; P32 |
| 6 | **Where the fact is computed:** late MLPs (mean / third freezes, DLA), attention cut-off, additive interface | #4, #11, #12 | X10 at 84 flags + brands; archive X7 |
| 7 | **Generality:** the same shape with different concentration across 4 VLMs | §1 replication table | Llama chain (item 7) |
| 8 | Related work | Lv / Biran (shape known in text LMs); Venhoff (reconcile using #13); the ICLR gate paper (X5 as a reconciliation) | — |

- **Novelty.** The "move then recall" shape is already in text LMs (Lv 2024, Biran 2024). What is new here:
  - cross-modal **activation** interchange at named heads;
  - identity being moved rather than attributes;
  - head-level composition.

  Say this plainly in the intro.
- **Main risks.**
  - Composition fails off flags (0/112 on brands). If the common10 rerun does not fix it, §5 becomes "on flags".
  - The Llama model may show only a diffuse version.
- **Figure order:**
  1. handoff curves;
  2. installs with the random null and CIs;
  3. cross-modal 2×2;
  4. composition;
  5. MLP freezes plus the cut-off;
  6. cross-model strip.

### Flow B: "Transport vs. Lookup: where attribute-selective control is possible in a VLM" (mechanism + editing; ICML / NeurIPS)

**Thesis.** Along the recall pathway, which sites can be selectively edited is a property of the **site**, not of the
editing method.
- Patching the transport heads swaps the whole entity: high cause, iso ≈ 3%.
- The same edit construction applied at the late MLPs is attribute-selective: iso 76–95%.
- This explains why selective-editing scores vary so much with depth.
- It also yields practical rules for interchange-based editing.

| § | Content | Results | Status |
|---|---|---|---|
| 1 | Metric: cause / iso, and leakage vs disruption (VADE's scorer) | — | ready |
| 2 | Brief localization: handoff → movers → MLPs | #8, #1, #4 (compressed) | ready |
| 3 | **Head site = identity:** installs swap every attribute, the payload is the entity, and it is shared across modalities | #1, #9, #3 | ready (flags) |
| 4 | **MLP site = attribute:** readout edit vs isolated edit; trained masks | #5 | ready |
| 5 | **Method × site at a matched budget:** DAS / DBM / SAE / PCA at the image site, the head site and the MLP site; random-site mask control (Wang & Veitch) | — | **new GPU (P29/P30, already P0)** |
| 6 | **Lessons for interchange evaluation:** last-token cap; full swap ≠ upper bound; proxy ≠ causal | #10 | ready |
| 7 | Generality: brands/celebrities edit contrast; one Llama model | — | new GPU |

- **Strengths.**
  - Its two central results (#1, #5) are local, held-out and A-grade *today*.
  - It turns the VADE benchmark into a mechanistic explanation.
  - It has a practical payoff that reviewers like.
  - It is least exposed to the novelty objection that the "move → recall" shape is already known.
- **Main risks.**
  - §5 is a real GPU block.
  - Editing reviewers may expect weight edits. Frame these as inference-time interventions.
  - The two sites differ ~37× in width, so a matched rank or budget is needed.

### Flow C: "Seen or Named: VLMs move the same entity code for images and text" (focused cross-modal paper; CVPR or a short ICML)

**Thesis.** A shown entity and a named entity converge on the same heads and the same activations at the handoff. The two
modalities differ only upstream, and that difference explains why some VLMs recall facts worse from images than from names.

| § | Content | Results | Status |
|---|---|---|---|
| 1 | The image-vs-text recall gap (Cohen) and the open question | — | — |
| 2 | Same handoff depth | #8 | ready |
| 3 | **Activation interchange:** image movers into text runs 87.1% (**review C2: a head-SET install with the recipient's own source values, not interchange; use `flags_crossmodal` 88.8 / 90.9**); text values into image runs 91.7%; self and random controls; representation retrieval (top-1 100%, with the uncentered offset reported) | #3 | + common10 on brands/celebrities, + full-answer readout, + noise-image control for the cosine |
| 4 | **Upstream difference:** text depends on early subject MLPs, images do not (P22) | #13 | + brands/celebrities |
| 5 | **Shared downstream:** freezing the late MLPs kills both modalities (1.7 / 1.3) | #4 subset | ready |
| 6 | **"Recognition" knockouts measure abstention** (reconciles the ICLR gate paper) | #14 | archive the raw data; brands |
| 7 | Across models: cross-modal interchange on LLaVA (X4, queued) + Idefics3 | — | new GPU |

- **Strengths.**
  - Smallest scope and the fastest to finish.
  - The cross-modal interchange is the novelty that `PAPER_CLAIM_AUDIT.md` §4.3 rates strongest.
  - CVPR-friendly if broadened to 3 models.
- **Main risks.**
  - It rests on one result family.
  - It needs the brands/celebrities and Llama replications to land.
  - "Identical" must become "statistically indistinguishable", with a paired test.

---

## 5. Recommendation

- **Write Flow A for ICML, and end it with Flow B's head-vs-MLP contrast (#5) as §6's payoff.** That
  combination uses every A-grade result. Its novelty does not depend on the "move → recall" shape, because
  cross-modal interchange, composition and site-dependent selectivity each carry it.
- **Keep Flow B as the pivot** if the Llama chain comes back diffuse or composition fails off flags. B needs the
  least cross-model luck.
- **On CVPR (Nov 16): only Flow C is realistic**, and only if two things are in hand by ~Nov 5:
  - LLaVA X4's cross-modal arm;
  - the common10 brands/celebrities reruns.

  Otherwise, target ICML.
