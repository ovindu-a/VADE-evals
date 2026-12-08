# R3 (P9 mover subsets) and R5 (collapse-depth predictor)

CPU only, numpy only (matplotlib 3.10.9 for the figures). Everything was recomputed from saved rows. No model was run.
Run both scripts from the repo root in either order. Each one updates its own section of `results.json`, and a re-run gives a byte-identical file (checked):

```
/usr/local/bin/python3 analysis/cpu_followups_2026_12/R3_R5_movers/r3_mover_subsets.py
/usr/local/bin/python3 analysis/cpu_followups_2026_12/R3_R5_movers/r5_collapse_depth.py
```

| File | Contents |
|---|---|
| `results.json` | every number below, under the keys `R3` and `R5` |
| `r3_heads.csv` | per-head single gain, LOO cost and transfer %, for image and text (252 rows) |
| `r3_pair_interactions.csv` | the 45 pair interactions and pair transfers, for image and text |
| `figures/r3_mover_subsets_panel.png` | proposed main-text panel: (a) single gain vs LOO cost per head, (b, c) pair-interaction matrices, (d) image vs text LOO cost |
| `r5_collapse_table.csv`, `r5_curves.csv` | the R5 table and the raw stage-1 curves |
| `figures/r5_collapse_vs_common10.png` | R5 scatter (both collapse definitions) and the curves |

Bootstrap settings: 2000 resamples, seed 0, percentile intervals. Permutation tests use 100,000 draws (20,000 for the threshold-accuracy tests). Permutation p = (#{|stat_perm| ≥ |stat_obs|} + 1) / (N + 1), two-sided.

---

## R3. P9 mover subsets: a main-text panel

### Data and methods

**Source data.** The data is `results/tier3/mover_subsets/heads_rows.jsonl`: 37,296 records, 148 (cond, arm) cells, 252 rows each. The sibling `rows.jsonl` is empty (0 bytes), as stated. The run config has 64 pairs × 4 attributes, seed 0, L_e = 21 for both modalities, and movers = common10. The `image_movers` set in `summary.json` is exactly the 10 common10 heads in both conditions (asserted), so `install:image_movers` is the all-10 arm.

**Country reconstruction.** The rows carry no country codes. I used the same rule `results/paper_stats/compute_stats.py` uses for `flags_crossmodal`: `sample_pairs(sorted countries, 64, seed=0)` + `pair_rows`, with "golds never diverge" approximated by equal labels. **That pairing does apply here.**
- The run config matches: `text_entity_contrast.py` calls `sample_pairs(items, args.n_pairs, args.seed)` and then `pair_rows`.
- It reconstructs 252 rows with 4 drops (PT/AO, QA/DZ, LB/QA, ES/PE, all `language`).
- The attribute sequence matches every `row_index`.
- The ground-truth sha256 equals the run's `ground_truth_sha256` (d0275933…).
- The rows cover 44 base and 45 source countries.

**Definitions.** `ld` = logit(source token) − logit(base token) at the divergence column. All "gains" are means over rows.

| Quantity | Formula |
|---|---|
| single gain(h) | ld[single:h] − ld[clean] |
| joint gain | ld[all10] − ld[clean] |
| LOO cost(h) | ld[all10] − ld[loo:−h] |
| interaction(a, b) | ld[pair:a+b] − ld[single:a] − ld[single:b] + ld[clean] |
| superadditivity | joint gain / Σ single gains |

**Transfer** = `src_hit` rate.

**Populations.**
- **all**: 252 rows.
- **eligible**: clean `base_hit` AND source_clean `src_hit`. That gives 230 rows (image) and 232 (text), which reproduces `summary.json`/the log exactly: n, all10 transfer 90.9% / 87.5%, and all10 mean ld 6.963 / 7.241.

**CIs** use the entity-clustered bootstrap:
- **crossed** (primary): base and source countries resampled independently, as in Owen's pigeonhole bootstrap.
- **base**-only and **source**-only one-way bootstraps are also reported for the ratio.

### Headline numbers

| | image (all 252) | image (eligible 230) | text (all 252) | text (eligible 232) |
|---|---|---|---|---|
| clean → source ld gap | 21.07 | 21.57 | 21.99 | 22.34 |
| joint gain (all 10) | 17.14 | 17.56 | 17.98 | 18.34 |
| Σ single gains | 5.16 | 5.32 | 4.57 | 4.69 |
| **superadditivity ratio** | **3.32** [2.84, 3.98] | 3.30 [2.84, 3.88] | **3.94** [3.35, 4.70] | 3.91 [3.31, 4.67] |
| ratio CI, base-only / source-only | [3.03, 3.65] / [3.04, 3.72] | [3.01, 3.62] / [3.03, 3.65] | [3.56, 4.37] / [3.61, 4.37] | [3.52, 4.34] / [3.58, 4.34] |
| Σ LOO costs | 15.45 | 15.79 | 14.37 | 14.77 |
| Σ LOO / joint | 0.90 [0.79, 1.03] | 0.90 [0.78, 1.03] | 0.80 [0.72, 0.91] | 0.81 [0.72, 0.92] |
| all10 transfer | 88.1% | 90.9% | 85.3% | 87.5% |
| max single-head transfer | 0.79% (2/252, 23.4) | 0.43% (1/230, 23.4) | 0.40% (1/252) | 0.0% |
| clean / random10 transfer | 0.4% / 0.4% | 0 / 0 | 0.4% / 0.4% | 0 / 0 |
| pair interactions ≥ 0 | 45/45 (min +0.003) | 45/45 | 45/45 (min +0.002) | 45/45 |
| pairs with crossed CI > 0 / < 0 | 36 / 0 | 35 / 0 | 30 / 0 | 30 / 0 |

### Per-head results (all 252 rows; crossed 95% CI)

| head | img single gain | img LOO cost | img single tr. | img LOO tr. | txt single gain | txt LOO cost | txt single tr. | txt LOO tr. | name rank (top-1) |
|---|---|---|---|---|---|---|---|---|---|
| 23.4 | 1.79 [1.43, 2.17] | 4.57 [3.84, 5.40] | 0.8 | 65.1 | 1.53 [1.21, 1.90] | 4.14 [3.51, 4.81] | 0.4 | 67.9 | 1.4 (0.94) |
| 21.1 | 0.90 [0.70, 1.11] | 3.00 [2.63, 3.38] | 0.4 | 75.4 | 0.64 [0.50, 0.80] | 2.47 [2.15, 2.83] | 0.4 | 77.0 | 4.8 (0.75) |
| 22.19 | 0.84 [0.67, 1.06] | 2.90 [2.32, 3.60] | 0.4 | 74.6 | 1.08 [0.85, 1.37] | 3.85 [3.22, 4.59] | 0.4 | 68.3 | 5.4 (0.56) |
| 23.6 | 0.50 [0.41, 0.60] | 1.34 [1.09, 1.67] | 0.4 | 83.3 | 0.51 [0.41, 0.61] | 1.34 [1.13, 1.60] | 0.4 | 82.9 | 2.8 (0.81) |
| 23.3 | 0.46 [0.30, 0.63] | 1.43 [1.04, 1.86] | 0.4 | 82.1 | 0.36 [0.23, 0.50] | 1.22 [0.89, 1.57] | 0.4 | 80.6 | 4.7 (0.74) |
| 21.5 | 0.29 [0.19, 0.40] | 0.82 [0.69, 0.96] | 0.4 | 86.5 | 0.14 [0.10, 0.20] | 0.40 [0.33, 0.48] | 0.4 | 83.7 | 10.4 (0.51) |
| 22.15 | 0.17 [0.13, 0.23] | 0.56 [0.42, 0.74] | 0.4 | 84.9 | 0.19 [0.13, 0.26] | 0.54 [0.42, 0.71] | 0.4 | 83.7 | 7.5 (0.33) |
| 22.17 | 0.12 [0.09, 0.17] | 0.58 [0.40, 0.84] | 0.4 | 84.1 | 0.05 [0.02, 0.08] | 0.20 [0.14, 0.26] | 0.4 | 84.9 | 4.7 (0.65) |
| 23.17 | 0.06 [0.01, 0.11] | 0.20 [0.12, 0.30] | 0.4 | 87.7 | 0.05 [0.00, 0.10] | 0.17 [0.10, 0.26] | 0.4 | 84.1 | 25.5 (0.10) |
| 22.13 | 0.02 [0.00, 0.04] | 0.05 [0.02, 0.08] | 0.4 | 88.1 | 0.01 [−0.01, 0.03] | 0.04 [0.02, 0.06] | 0.4 | 84.9 | 23.1 (0.08) |

Notes on the table:
- **Transfer columns** are in %. For reference, all10 transfer is 88.1% (image) and 85.3% (text).
- **The 0.4% single-head transfers** are the same 1/252 row that the clean run already transfers.
- **Name rank** = mean entity-name rank of the head's direct write among 156 country-name candidates. It comes from `results/head_vocab_projection/flags/rows.jsonl`, head_set common10, with the 21 entity-collision items excluded (252 rows per head = 63 items × 4 questions). The values match `analysis/paper_review_2026_12_02/detail/B_movers.md` §7.1 to the printed digit for all 10 heads.

**Top pairs by pair transfer.**
- Image: 22.19+23.4 8.7%, 21.1+23.4 7.1%, 21.1+22.19 2.4%.
- Text: 22.19+23.4 11.1%, 21.1+22.19 4.4%, 21.1+23.4 2.8%.
- The largest interactions are image 21.1+23.4 +2.02 [1.66, 2.38] and text 22.19+23.4 +3.11 [2.47, 3.81].

**Per-row LOO survival.**
- Image: of 222 rows hit by all10, 151 survive every LOO and 0 fail every LOO.
- Text: of 215 rows hit by all10, 150 survive every LOO and 1 fails every LOO.

**Rank correlations across the 10 heads** (Spearman with a permutation p, n = 10 heads):

| comparison | all rows | eligible rows |
|---|---|---|
| image vs text, single gain | ρ = 0.976, p < 1e-4 | 0.964, p < 1e-4 |
| image vs text, LOO cost | ρ = 0.939, p = 3e-4 | 0.939, p = 3e-4 |
| −name rank vs image single / LOO | 0.67 (p = 0.040) / 0.70 (p = 0.032) | same |
| −name rank vs text single / LOO | 0.67 (p = 0.040) / 0.67 (p = 0.040) | 0.59 (p = 0.081) / 0.67 (p = 0.040) |

### Verdict per review claim

1. **Superadditive, 3.32× (image) / 3.94× (text): VERIFIED.**
   - The exact values on all 252 rows are 3.32 and 3.94.
   - The entity-clustered crossed CIs are [2.84, 3.98] and [3.35, 4.70], so both are far from 1.
   - The eligible-row variant (230/232) gives 3.30 and 3.91, which is essentially unchanged.
2. **No single head transfers more than 0.8%: VERIFIED.**
   - The maximum is 0.79% (2/252, 23.4, image). Every other single-head arm is 0.4%, the same as clean and random10.
   - On eligible rows the maximum is 0.43%.
3. **All 45 pairwise interactions ≥ 0: VERIFIED** in both modalities and both populations.
   - The smallest are +0.003 (image) and +0.002 (text), which are effectively 0.
   - 36/45 (image) and 30/45 (text) have crossed CIs strictly above 0. None is negative.
4. **Best pairs 22.19+23.4 and 21.1+23.4: VERIFIED for image, PARTLY for text.**
   - Image: the two best are as claimed (8.7% and 7.1%).
   - Text: 22.19+23.4 is best (11.1%), but second is 21.1+22.19 (4.4%) and 21.1+23.4 is third (2.8%).
5. **LOO drops sum ≈ joint effect: QUALIFIED.**
   - Image: Σ LOO / joint = 0.90, CI [0.79, 1.03], which is consistent with 1.
   - Text: 0.80, CI [0.72, 0.91], which excludes 1.
   - The right wording is "the LOO drops sum to 80–90% of the joint effect, while the singles sum to only 25–30% of it."
6. **22.13 and 23.17 inert in both modalities: VERIFIED for transfer and practically true for logits, with one caveat.**
   - Removing either head leaves all10 transfer unchanged or within one row: 88.1 / 87.7 vs 88.1 (image) and 84.9 / 84.1 vs 85.3 (text).
   - Their LOO costs are 0.3% (22.13) and about 1% (23.17) of the joint logit effect. Those costs are small but not exactly zero (crossed CIs exclude 0), so say "negligible", not "zero".
   - Caveat: in TEXT, 22.17 is as weak as 23.17 (LOO 0.20 vs 0.17; single 0.049 vs 0.049). In text, 23.17 is one of three weak heads rather than uniquely inert.
7. **Same head ordering, image vs text (23.4, then 22.19, 21.1): VERIFIED in rank correlation, PARTLY in the literal order.**
   - Spearman over the 10 heads is 0.98 (single gain) and 0.94 (LOO cost), with permutation p ≤ 3e-4.
   - 23.4 is first in both modalities, and the bottom two (23.17, 22.13) match.
   - The stated order "23.4, 22.19, 21.1" is the TEXT order. In IMAGE, 21.1 edges 22.19 on both measures: single 0.90 vs 0.84 and LOO 3.00 vs 2.90, with heavily overlapping CIs. Report "23.4 first, then 21.1 and 22.19 (order within noise)".
8. **Name projection cross-check: AGREES.**
   - 22.13 and 23.17 are the two weakest name writers: mean rank 23.1 and 25.5 of 156, top-1 rates 0.08 and 0.10, against 1.4–10.4 for the other eight.
   - They are also the two smallest causal contributors in image. In text they are among the three smallest.
   - 23.4 is both the strongest name writer (1.4, top-1 0.94) and the largest causal contributor.
   - Across all 10 heads, name rank predicts causal importance only moderately: ρ = 0.67–0.70, p ≈ 0.03–0.04. 22.17 is a strong name writer (4.7) but a weak causal contributor, especially in text.

**Plain-language summary.** No mover does anything on its own. Pairs do a little, and all 10 together do roughly 3–4× what the singles add up to. Removing any one head from the full set costs about as much as that head's share near the top. The same heads matter in the same order whether the country is shown as a flag or named in text. Two heads (22.13, 23.17) are passengers, and they are also the two that barely write the country name.

---

## R5. Collapse depth as a predictor of common10 transfer

### Data and methods

**Curves.** All curves are Qwen2.5-VL-7B, `positions=full_image`, `by_site_layer['residual/L'].cause_ceiling`, L = 0..28, with **n = 32 cause rows per layer** (one row = 3.1 pp).
- Non-flags: `results/image_head_pipeline/<entity>/<attr>/ceiling_full_image_text.json`. These use text-match scoring. The pipeline's file is named `..._text.json`; there is no `ceiling_full_image.json` for Qwen-7B.
- Flags: there is no `image_head_pipeline/flags` directory for Qwen-7B. The full-layer curves are the stage-1 sweeps in `logs/Qwen2.5-VL-7B-Instruct/flags/ndm/<attr>/L1_..._full_image_mlp_hidden_pruned/ceiling_sweep_layers0-…-28.json`. These use **token scoring**, the flags default, so flags and non-flags curves are not scored identically.

**Collapse block.** Block L maps residual L to L+1.
- **half**: first L* with cause < 50% of the early plateau (median of layers 0–5); collapse block = L* − 1.
- **maxdrop**: argmax over L of cause[L] − cause[L+1], taking the earliest on ties (ties recorded).
- I also recorded 30% and 70% variants.

**Outcome.** VADE `score.py` `cause_accuracy` for the common10 install, test split:
- flags: `results/tier3/head_swap_vade_heldout/scores/heads_heldout`. `heldout_consensus.txt` == common10, and the numbers match STATS.md §1.
- brands: `results/paper/x2_swap_brands/scores/heads_common10`.
- celebrities: `results/paper/x2_swap_celebrities_b/scores/heads_common10`.
- animals: `results/tier3/head_swap_animals/scores/heads_common10`.

The full_image arm and clean (no-intervention) cause are listed where they exist. They do not exist for flags.

### Table (16 points, 4 entities)

| entity / attribute | plateau % | collapse (half) | collapse (maxdrop) | common10 cause % (n cause rows) | full_image arm % | clean % |
|---|---|---|---|---|---|---|
| flags / capital | 100 | 22 | 21 (tie 21, 22) | 98.0 (3600) | – | – |
| flags / currency | 100 | 22 | 22 | 72.2 (3564) | – | – |
| flags / language | 100 | 22 | 22 | 93.8 (3288) | – | – |
| flags / calling_code | 100 | 22 | 21 | 95.4 (3600) | – | – |
| brands / hq_country | 100 | 21 | 22 | 96.0 (322) | 99.4 | 0.0 |
| celebs / nationality | 100 | 22 | 22 | 89.1 (494) | 96.4 | 1.8 |
| celebs / native_language | 100 | 22 | 22 | 91.3 (459) | 99.8 | 0.0 |
| animals / native_continent | 100 | **19** | **21** | 49.6 (1734) | 90.9 | 2.4 |
| brands / industry | 84 | 15 | 14 (tie 14, 15, 21) | 13.6 (265) | 38.9 | 5.7 |
| brands / founded_year | 94 | 14 | 14 | 11.7 (171) | 43.9 | 0.0 |
| celebs / birth_year | 84 | 13 | 13 | 8.3 (531) | 31.8 | 0.0 |
| celebs / occupation | 100 | 14 | 13 | 0.4 (455) | 5.5 | 0.0 |
| animals / primary_habitat | 100 | 14 | 15 | 6.1 (1714) | 90.2 | 2.0 |
| animals / taxonomic_class | 100 | 14 | 14 | 1.4 (1776) | 96.0 | 0.0 |
| animals / body_covering | 100 | 12 | 9 | 4.3 (1554) | 61.7 | 0.3 |
| animals / reproduction | 97 | 9 | 9 | 6.9 (1152) | 27.4 | 0.7 |

**Agreement between the two definitions.**
- Exact on 8/16 points, within ±1 block on 14/16, Spearman 0.91.
- The two disagreements of more than 1 block are native_continent (19 vs 21; it is the two-wave curve) and body_covering (12 vs 9; it falls 97 → 62 at L10, then declines slowly).

### Statistics

| | half | maxdrop |
|---|---|---|
| Spearman ρ (collapse, common10 cause), n = 16 | 0.82, perm p = 0.0002 | 0.78, perm p = 0.0008 |
| same, permuting only within entity | p = 0.018 | p = 0.023 |
| same, without flags (n = 12) | 0.75, p = 0.006 | 0.77, p = 0.006 |
| pre-specified rule "moves iff collapse ≥ 21" (≥ 50% cause) | 16/16 | 15/16 (native_continent, 49.6%) |
| same rule, "moves" = ≥ 30% cause | 15/16 (native_continent) | 16/16 |
| best-threshold accuracy, ≥ 50% / ≥ 30% (threshold chosen on the data) | 1.00 (T = 20) / 1.00 (T = 16) | 0.94 / 1.00 (T = 16) |
| perm p of best-threshold accuracy, including threshold selection: free / within-entity | ≥50: 1e-4 / 0.059; ≥30: 2e-4 / 0.013 | ≥50: 8e-4 / 0.059; ≥30: 2e-4 / 0.013 |
| curve-noise bootstrap: ρ 95% range; T21 accuracy (≥ 50%) range | [0.76, 0.89]; [0.94, 1.00] | [0.69, 0.87]; [0.88, 1.00] |

How the tests were run:
- **Threshold rule.** The pre-specified threshold 21 is the first mover block: the information must still be at the image positions when blocks 21–23 read.
- **Curve-noise bootstrap.** Each layer was redrawn as Binomial(32, p)/32 independently. This overstates the jitter, because the real curves reuse the same 32 rows at every layer, so treat it as a rough robustness check only.

### Verdict (stated honestly)

- **The association is real and large, but it rests on few, clustered points.**
  - There are 16 attribute points from 4 entities.
  - The x-axis is bimodal: 7 points collapse at blocks 21–22, 8 at blocks 9–15, and one (native_continent) sits in between at 19 or 21 depending on the definition.
  - So the Spearman ρ is effectively a two-group comparison. With 7 high and 8 low points cleanly separated, a free permutation p of about 1e-4 is expected.
- **The free permutation test overstates the evidence.** It treats attributes as exchangeable, but they are not:
  - Attributes of one entity share images.
  - All 4 flags points come from the entity the common10 heads were derived on.
  - Flags curves are token-scored while the others are text-scored.
- **The more honest tests still pass but are weaker.**
  - Permuting within entity gives p = 0.018–0.023 for ρ. For the threshold rule it gives p = 0.013 at the 30% cut and **p = 0.059 at the 50% cut**. At 50% animals contributes no "moves" point, so only brands (1/3) and celebrities (2/4) carry within-entity information.
  - Dropping flags gives ρ = 0.75–0.77, p = 0.006.
- **The cut point is fragile.** native_continent's 49.6% sits exactly on the 50% outcome cut, and its collapse block depends on the definition. Whether the pre-specified rule scores 16/16 or 15/16 is decided by that one point.
- **It does not separate the predictor from the "entity fact vs category" taxonomy.** On these 16 attributes the two coincide: every late-collapse attribute is a country/language-type entity fact, and every early-collapse one is a category or a year. Its advantage is that it is measured from a stage-1 curve before any head install, not assigned after the fact. But this data set cannot show that it predicts anything the taxonomy would not.
- **Recommendation.** Present R5 as a measured, pre-registrable correlate: "image-swap collapse at or after the first mover block predicts ≥ 50% common10 transfer on 15–16 of 16 attributes; within-entity permutation p ≈ 0.02". Do not present it as an independently validated predictor. A held-out test would need new entities or attributes whose stage-1 curve is measured before the install is run.

### Discrepancy with the review (flagged, not resolved)

- **Flags blocks.** `F_cross_model.md` §5 gives "exit 22 for all four" flags attributes. Here maxdrop gives 21 for capital (tied 21/22) and calling_code, and 22 for currency and language. The half rule gives 22 for all four.
- **Source.** The review's table says it used `pipeline.json` image curves, which do not exist for Qwen-7B flags. Its flags values cannot be reproduced from a named file; the ones here come from the logs sweeps listed above.
- **Other entities.** The review's maxdrop blocks for the 12 non-flags attributes all match this table.
