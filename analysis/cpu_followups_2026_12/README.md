# CPU follow-ups R1-R8 (2026-12-08)

These are the CPU-only items of PAPER_TODO.md §10a, from the raw-data review in
`analysis/paper_review_2026_12_02/REPORT.md`.

How they were run:
- No model and no GPU.
- Interpreter: `/usr/local/bin/python3`, which has numpy and tokenizers. The system `python3` has
  neither.
- Every script runs from the repo root, and a second run gives a byte-identical `results.json`
  (checked for all four folders).
- Nothing in `../VADE` was edited. Each folder's `RESULTS.md` has the tables, the methods and the
  row counts.

| Item | Folder | Rerun |
|---|---|---|
| R1 labels + re-score | `R1_labels/` | `rescore.py` |
| R2 equivalence + ld asymmetry, R4 same items fail | `R2_R4_crossmodal/` | `reconstruct_rows.py`, then `analyze.py` |
| R3 P9 panel, R5 collapse depth | `R3_R5_movers/` | `r3_mover_subsets.py`, `r5_collapse_depth.py` |
| R6 re-scores, R7 token collisions | `R6_R7_rescores/` | `build_results.py` |
| R8 doc corrections | inline, dated "review C#" notes | — |

## What changed, in one place

### R1: labels

The overlay is `R1_labels/label_fixes.json`.

**Labels changed:**
- language: AR → Spanish, UZ → Uzbek, NA → English, BZ → English;
- currency: CU → CUP.

**Accepted as aliases:**
- legally official languages;
- spelling variants;
- on the "a language spoken" templates (v3/v6), the spoken languages the clean model gives. These
  are true facts about those countries, but the list was taken from the model's own answers, so it
  is mildly circular.

**Unchanged:** ZMK (accepting it would move P3 currency 72.2 → 76.2).

**Dropped:** 108 language cause rows where base and source share an answer set.

**Effects:**
- P3 language cause: 93.8 → **99.9** (3176/3180).
- P3 random arm and the no-intervention floor: 2.2 → **0.0**.
- Phase C: three of four SAE runs were exactly at the floor, so "SAE 2-19%" becomes 0 / 19.6.
  PCA flag_ring1: 51.1 → 63.4, still a whole-entity swap.
- P2: −50.6 → −49.7 pp.
- X11 mean ablation: −62.2 → −62.7 pp.
- X11 language under zeroing: 77.4 → 88.1. So part of language's backup route is back after the
  fix.
- Not re-scored:
  - crossmodal runs (they store no generated text);
  - X13 (no overlay for brands / celebrities);
  - STATS §4 and §6.

### R2: equivalence (TOST ±5 pp, entity-clustered)

**Pooled over the three common10 runs:**
- cross vs same is equivalent in both directions: −0.8 pp [−2.7, 1.0] into image, +0.6 pp
  [−1.8, 3.2] into text;
- entity facts only: also equivalent.

**Single runs:** most are inconclusive (small n). x2b celebrities, which used the entity's own
top-8, is NOT equivalent: the text donor is better by 14.5 pp on entity facts.

**ld asymmetry:** the text donor pushes harder in all 5 runs, and all 10 run × recipient tests are
significant. Pooled +0.38 ld [0.22, 0.58].

**Caveat:** off-flags row identities were RECONSTRUCTED. The rows carry no item names. 1092/1093
rows are uniquely identified, and the counts, rates and mean ld are asserted against each
summary.json.

**87.1 / 88.3** are head-set installs with the recipient's own values (confirmed). They are not
interchange.

### R3: P9 panel (`R3_R5_movers/figures/r3_mover_subsets_panel.png`)

- **Superadditive:** 3.32× [2.84, 3.98] (image), 3.94× [3.35, 4.70] (text).
- **No single head:** the best single head transfers 0.79%.
- **Pairs:** all 45 pairwise interactions ≥ 0.
- **Same ordering:** head importance image vs text, Spearman 0.98 (single gain) / 0.94
  (leave-one-out), p ≤ 3e-4.
- **Inert heads:** 22.13 and 23.17 are near-inert in both modalities and also have the weakest name
  projection. Across all 10 heads, name rank vs importance gives ρ ≈ 0.68, p ≈ 0.03.
- **Corrections to the review:**
  - leave-one-out sums to 0.90 / 0.80 of the joint effect, not ≈ 1;
  - the order "23.4, 22.19, 21.1" is the text order (image swaps 21.1 and 22.19, within noise).

### R4: same items fail in both modalities

Entity facts, pooled common10. P(text fails | image fails):
- same-modality donor: 66.7%;
- cross-modality donor: 92.0%.

P(text fails | image ok): 2.0-2.5%.

On flags, the 15 rows that fail in all four arms are all currency.

### R5: collapse depth vs mover transfer

- 16 attributes, 4 entities.
- ρ = 0.82 (permutation p ≤ 0.001); permuting within entity, p ≈ 0.02.
- The threshold rule (collapse ≥ L21) holds on 15-16 / 16.
- **But:** the points form two clusters and coincide with the entity-fact / category split. Call it
  a measured correlate, not a validated predictor.

### R6: re-scores of existing logs

**a. Coarse-to-fine** (only language and calling_code have per-row n=384 logs):
- Language L23: wrong answers are in the source's language branch 81% of the time (null 47%,
  p = 1e-4). But 20 of 31 are a second official language of the source. The clean residue is 11
  rows: same branch 82%, p = .001. Partly supported, on a thin base.
- Calling code: nothing regional beyond the first digit.

**b. X2r gating split, paired rows:**
- category donor: 52-68 pp below the same-question donor (CIs exclude 0);
- year donor: −17 to −32 pp;
- sister-fact donor: within ±9 pp.

The gating claim survives pairing.

**c. Cape Verde / Paraguay:**
- Cape Verde is the worst of 25 sources on capital, currency and calling code.
- The heads beat the full image on CV capital (55.6 vs 38.9), but the full image wins on CV calling
  code (91.7 vs 29.2).
- CV currency is uninformative: the clean model never says CVE.

### R7: first-token collisions

- Celebrities and brands: 0% of stored-label candidates equal the model's actual first token
  (" united" vs " the United States").
- " united" collides on 34 nationality items.
- Own answers read at the divergence point have zero collisions by construction. That is the X14
  refit design (R11).
- Flags calling code is fully collided: 7 tokens for 84 codes.

### R8: doc corrections

Dated inline notes:
- PAPER_TODO.md: C1, C4, C5, C6, C17;
- PAPER_FLOWS.md: C1, C2;
- PAPER_CLAIM_AUDIT.md: C2, C4, C5, C11;
- RUN_REPORT_PAPER.md: C1;
- RUN_REPORT_TIER3.md: C1, C4;
- RUN_REPORT_PAPER_BATCH2.md: C5;
- CLAUDE.md: C8.
