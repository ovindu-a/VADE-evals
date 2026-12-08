# R1: fix the flags benchmark labels and re-score (PAPER_TODO.md §10a)

CPU only. Nothing in `../VADE` or elsewhere in this repo was edited. Everything here is reproduced by

```bash
/usr/local/bin/python3 analysis/cpu_followups_2026_12/R1_labels/rescore.py      # ~15 s, from the repo root
```

The script writes `outputs/rescore.json` (every number below), `outputs/tables.md` (full tables, all arms), `outputs/alias_usage.json` (every hit each alias adds, per run) and `outputs/overlay_evidence.json` (the clean model's answer per template for each overlay entry). Two runs give byte-identical `rescore.json`.

## What "current" and "fixed" mean

- **old**: the committed summary JSON for that run (P3: `results/tier3/head_swap_vade_heldout/scores/*/*/…_summary.json`; Phase C: `methods/interventions/scores/*.json` and `methods/interventions/sae_kagglepool_*_summary.json`; X11/P2: their `summary.json`). There is no `docs/summary.json` in this repo, so these per-run summaries are the reported values.
- **current**: `../VADE/eval/score.py` unchanged (imported by path), on the same unpruned `data/flags/tuples` test split the committed scores used.
- **fixed**: `label_fixes.json` applied, and every cause row whose accepted base and source answers overlap is dropped. Matching is still `score.contains_label`, now tried against every accepted string.
- **fixed_primary**: the same overlay, but only rows whose corrected primary labels are equal are dropped. This is a sensitivity check.
- **no-intervention floor**: for each tuples row, the clean model's own answer for (base country, queried attribute, template), from `../VADE/models/Qwen2.5-VL-7B-Instruct/stats/flags_predictions.jsonl`, scored as if it were the intervention's output. For X11 and P2 the floor is their own `clean` arm.

### The overlay (`label_fixes.json`)

- **Primary labels changed.**
  - Language: AR Guaraní → Spanish; UZ Russian → Uzbek; NA Afrikaans → English; BZ Belizean Creole → English.
  - Currency: CU CUC → CUP, with CUC kept as an alias.
  - Where an old label is still a true answer to "a language spoken there", it stays as a v3/v6 alias.
- **Aliases on every template.**
  - Spellings: Bengali (BD), Kiev (UA capital).
  - De jure co-official languages: BE, KE, UG, MU (English), SG, BY, PY, CM, IN, FI, MA, DZ, AF, CY, HT, IE, IQ, LU, MK, NZ, PE, PK, RW.
  - Templates v1/v4 ask for "an official language" / "one of the official languages", so any co-official language answers the question as written.
- **v3/v6 only** ("a language spoken / used there"):
  - A widely spoken language is accepted only when it is a demoted original label, or when the clean model actually gives it.
  - The accepted languages are Twi/Akan (GH), Chichewa/Nyanja/Bemba (ZM), Mauritian Creole/Creole (MU), Fijian/Fiji Hindi (FJ), Afrikaans/German/Oshiwambo (NA), Belizean Creole/Kriol (BZ), Russian (UZ) and Guaraní (AR).
- **Checked and left unchanged** (each is listed with its reason in the JSON):
  - **ZM currency.** The label is ZMW and the model says ZMK. ZMK was retired in 2013, so this is a model error.
  - **Other currency answers that stay wrong:** CYP, IRL, EGP for Sudan, and the country codes FIN, BEL, CPV, HND, PER.
  - **Currency labels confirmed correct:** NA, UZ, BZ, BD, PA, LR. The model gives the label 6/6 for each.
  - **Belmopan** as BZ's capital: the model's v6 answer "Belize City" is wrong.
  - The two calling-code slips.
- **Clean-model evidence** (`outputs/overlay_evidence.json`, correct templates out of 6, original → fixed):
  - AR 0→6, UZ 0→6, NA 0→5 (v4 "German" stays wrong), BZ 1→6, BD 2→6, CU currency 0→6;
  - BE, KE 5→6; MU, GH, ZM, FJ 4→6;
  - SG stays 5/6 (its v2 answer is a refusal).

## Cause rows that cannot measure cause (flags test split, 25 countries)

| attribute | n cause | original labels equal | corrected primary labels equal | accepted sets overlap (dropped in `fixed`) |
|---|---|---|---|---|
| language | 3288 | 48 (PY with CL/GT/HN/MX, both directions, 6 templates) | 96 (+48 AR with CL/GT/HN/MX) | **108** (+12 FI–SE, "Swedish") |
| capital / currency / calling_code | 3600 / 3564 / 3600 | 0 | 0 | 0 |

`fixed_primary` keeps the 12 FI–SE rows. Its floor and random arms then score 6/3192 = 0.2%: the clean SE base says "Swedish", which is now a correct FI answer. That residual is why `fixed` uses the overlap rule.

Iso rows are never dropped. 324 language-queried iso rows (144 under the original labels) have overlapping base/source answers, so a source leak there would score as iso-correct. The effect on the iso means is small (P3 shows +18 such hits, from FI/Swedish).

## P3: held-out mover sufficiency (`results/tier3/head_swap_vade_heldout`, 14,052 rows per target, 25 test countries)

cause / iso / final. Old equals current for every P3 arm; the committed scores already used the current scorer.

| target | arm | old = current cause | **fixed cause** (k / n) | fixed_primary | current iso → fixed iso | current final → fixed final |
|---|---|---|---|---|---|---|
| capital | heldout | 98.0 | **98.2** (3534/3600) | 98.2 | 2.5 → 2.8 | 50.2 → 50.5 |
| capital | random | 0.0 | 0.0 | 0.0 | 91.7 → 94.0 | 45.8 → 47.0 |
| capital | floor | 0.0 | 0.0 | 0.0 | 93.1 → 95.6 | 46.5 → 47.8 |
| currency | heldout | 72.2 | **72.2** (2573/3564) | 72.2 | 0.9 → 1.2 | 36.6 → 36.7 |
| currency | random | 0.0 | 0.0 | 0.0 | 97.3 → 99.7 | 48.7 → 49.9 |
| currency | floor | 0.0 | 0.0 | 0.0 | 97.4 → 100.0 | 48.7 → 50.0 |
| language | heldout | 93.8 (3084/3288) | **99.9** (3176/3180) | 99.9 | 1.7 → 1.7 | 47.8 → 50.8 |
| language | random | 2.2 (72/3288) | **0.0** (0/3180) | 0.2 | 94.0 → 94.0 | 48.1 → 47.0 |
| language | floor | 2.2 (72/3288) | **0.0** (0/3180) | 0.2 | 95.6 → 95.6 | 48.9 → 47.8 |
| calling_code | heldout | 95.4 | **95.4** (3433/3600) | 95.4 | 2.5 → 2.8 | 48.9 → 49.1 |
| calling_code | random | 0.0 | 0.0 | 0.0 | 92.0 → 94.3 | 46.0 → 47.2 |
| calling_code | floor | 0.0 | 0.0 | 0.0 | 93.1 → 95.6 | 46.5 → 47.8 |

The per-attribute arms move the same way:
- heads_heldout_per_attr: 97.8 / 74.4 / 93.9 / 95.6 → 98.1 / 74.4 / 99.8 / 95.6;
- random_per_attr language: 2.2 → 0.0.

**The random arm's and the floor's 2.2% language cause** is exactly 72/3288 rows: the 48 same-label PY rows plus 24 rows with an AR base and a Spanish-speaking source, where the base already says "Spanish". It is identical in the random arm, the floor, and all three null-like Phase C runs. Under `fixed` it is 0/3180.

**Where the +6.1 pp on language comes from** (`alias_usage.json`, heldout):
- AR→Spanish: 114 cause hits;
- Twi (GH, v3/v6): 34;
- Chichewa/Bemba (ZM): 12;
- "Creole" (MU): 10;
- Swahili (UG): 6;
- 108 rows dropped.

Capital +0.2 is 5 "Kiev" answers for a UA source. Accepting ZMK would put currency at 76.2 (2714/3564); per-attr 78.4. That is not part of `fixed`.

Crossed bootstrap (compute_stats' own `vade_block`, 2000 resamples, seed 0):
- language heldout 99.9 [99.6, 100.0], against a current 93.8 [84.3, 99.5];
- heldout − random = 99.9 [99.6, 100.0], against a current 91.6 [82.3, 98.2];
- capital 98.2 [93.4, 100.0], currency 72.2 [57.4, 86.1], calling code 95.4 [88.2, 99.2].

The current-variant CIs reproduce STATS.md §1 exactly.

## Phase C: PCA/SAE feature interventions (`methods/interventions/*_predictions.jsonl`, target language, 14,052 rows each)

| run | old cause | current cause | **fixed cause** (k/3180) | fixed_primary | iso (old = current = fixed ±0.1) | old → current → fixed final |
|---|---|---|---|---|---|---|
| no-intervention floor | — | 2.2 (72/3288) | **0.0** (0) | 0.2 | 95.6 | — → 48.9 → 47.8 |
| PCA flag_only (L2) | 29.8 | 35.0 | **38.5** (1224) | 38.5 | 47.0 | 38.4 → 41.0 → 42.8 |
| PCA flag_ring1 (L7) | 51.1 | 57.6 | **63.4** (2017) | 63.4 | 24.8 | 38.0 → 41.2 → 44.1 |
| SAE real-only flag_only | 1.5 | 2.2 | **0.0** (0) | 0.2 | 94.2 | 47.9 → 48.2 → 47.1 |
| SAE real-only flag_ring1 | 1.5 | 2.2 | **0.0** (0) | 0.2 | 94.2 | 47.9 → 48.2 → 47.1 |
| SAE kaggle flag_only (L23) | 2.2 | 2.2 | **0.0** (0) | 0.2 | 94.7 | 48.5 → 48.5 → 47.4 |
| SAE kaggle flag_ring1 (L4) | 19.2 | 19.2 | **19.6** (622) | 19.7 | 64.6 → 64.7 | 41.9 → 41.9 → 42.2 |

- The committed PCA and real-only SAE summaries came from an older score.py. The current scorer reproduces the review's re-score exactly (35.0 / 57.6 / 2.2 / 2.2).
- Three of the four SAE runs are at the floor under every scoring: 72/3288 current and 0/3180 fixed. Their reported "cause" is entirely label artefact.
- PCA cause rises with the fix: the AR rows now count, and so do UG→Swahili and GH→Twi. As the review notes, this cause is whole-entity substitution, not attribute transfer (iso 24.8–47.0, with source leak on iso rows).

## X11 (`results/x11_hold_checks/full/raw/x11_flags/rows.jsonl`) and P2 (`results/tier3/vrh_mover_random/rows.jsonl`)

These rows are accuracy rows: (arm, item, attribute, template ∈ {v1, v2}), 672 per arm, 84 countries.
- Recomputing `correct` with score.py's matcher against `ground_truth.json` reproduces the stored `correct` on all 16,128 + 5,376 rows (0 mismatches), so text_match.py's matcher agrees with score.py.
- The floor is the `clean` arm.
- Only v1/v2 templates were run, so no spoken alias fires here. Every change comes from primary fixes and co-official aliases.

| run | quantity | old = current | **fixed** |
|---|---|---|---|
| X11 | clean accuracy (all) | 89.0 | **90.9** |
| X11 | zero:common10 | 38.2 (drop 50.8; net of 10 random 51.0) | 40.9 (drop **50.0**; net **50.2**) |
| X11 | mean:common10 | 26.8 (drop 62.2; net 62.35) | 28.3 (drop **62.65**; net **62.8**) |
| X11 | zero random range / mean random range | 88.1–90.2 / 88.4–89.9 | 90.0–92.1 / 90.3–91.7 |
| X11 | language: clean / zero:c10 / mean:c10 | 93.5 / 77.4 / 48.8 (drops 16.1 / 44.6) | **100.0 / 88.1 / 53.6** (drops **11.9 / 46.4**) |
| X11 | currency: clean / zero:c10 / mean:c10 | 77.4 / 23.2 / 31.6 | 78.6 / 23.2 / 32.7 (CU only) |
| X11 | zero:park_vrh (all) | 81.2 (drop 7.7) | 82.9 (drop 8.0) |
| P2 | clean / zero:common10 (all) | 88.7 / 38.1 (drop 50.6; net 50.8) | **90.3 / 40.6** (drop **49.7**; net **49.9**) |
| P2 | 5 random arms | 87.4–89.6 | 89.0–91.1 |
| P2 | language: clean / zero:c10 | 93.5 / 75.6 (drop 17.9) | **98.8 / 85.7** (drop **13.1**) |
| P2 | currency: clean / zero:c10 | 82.7 / 26.8 | 83.9 / 26.8 |
| — | clean model, all 84 × 6 templates (VADE stats file) | language 92.5, currency 86.9 | language **99.6**, currency 88.1 |

Capital and calling code do not change in X11 or P2. Accepting ZMK as well would put clean currency at 79.8 (X11) / 85.1 (P2).

## Which headline numbers change

| Where | Claim | Reported | After R1 (`fixed`) |
|---|---|---|---|
| PAPER_FLOWS #1, STATS §1 | P3 full cause (capital / currency / language / calling code) | 98.0 / 72.2 / 93.8 / 95.4 | 98.2 / 72.2 / **99.9** / 95.4 |
| PAPER_FLOWS #1, STATS §1 | block-matched random | 0–2.2 | **0–0.0** (language 0/3180) |
| PAPER_FLOWS #1 | crossed CIs | 94–100 / 58–85 / **84–99.5** / 89–99 | 93–100 / 57–86 / **99.6–100** / 88–99 |
| PAPER_FLOWS #1 | rows | 14,052 per target | language cause n = 3180 (108 dropped); others unchanged |
| STATS §1 | heldout − random, language | 91.6 [82.3, 98.2] | 99.9 [99.6, 100.0] |
| PAPER_FLOWS #2, STATS §2 | P2: 88.7 → 38.1 vs random 87.4–89.6 | −50.6 pp | 90.3 → 40.6 vs 89.0–91.1, **−49.7 pp** (net of random 49.9) |
| STATS §2 | P2 language | clean 93.5, common10 75.6, drop 17.9 [10.7, 25.6] | 98.8, 85.7, drop **13.1** (no CI computed here) |
| X11 SUMMARY / X11_transcribed | mean-ablation movers: 89.0 → 26.8 (−62.2) | −62.2 (net 62.4) | 90.9 → 28.3, **−62.65** (net 62.8) |
| X11 SUMMARY | zero-ablation: 38.2 (−50.8) | −50.8 (net 51.0) | 40.9, **−50.0** (net 50.2) |
| X11 SUMMARY | language under mean ablation | 93.5 → 48.8 | **100.0 → 53.6** |
| X11 SUMMARY | language under zeroing | 77.4 | **88.1**: the "language has a mover-independent route" caveat comes back somewhat (drop 11.9, not 16.1) |
| PAPER_FLOWS #10(c), RESULTS.md | "SAE real cause 2–19%" | 1.5 / 2.2 / 19.2 | **0.0** for three SAE runs (at the floor); 19.6 for kaggle flag_ring1 |
| review C12 | no-op floor on flags/language | 2.37% (pruned, 72/3036) | 2.19% unpruned (72/3288) current; **0.0** fixed |

The mover-necessity effect barely moves (≤1 pp). The changes that matter are:
- P3 language becomes ~100% with a tight CI;
- the 2.2% random/SAE "cause" disappears;
- language's survival under mover zeroing rises by ~10 pp.

## Not reproduced / not done / caveats

- **`docs/summary.json` does not exist.** "old" is taken from each run's committed summary file (listed above). All old numbers match `current`, except the four Phase C runs scored with the older scorer.
- **Not re-scored.**
  - The crossmodal runs (`results/text_entity_contrast/flags_crossmodal`, STATS §3) store only `src_hit`/`base_hit`, with no generated text.
  - X13 is brands/celebrities, which this flags overlay does not cover.
  - STATS §4 (severed) and §6 (readout_jacobian) also score flags/language with the old labels and should get the same treatment.
  - All of these are listed in PAPER_TODO R1 or follow from it.
- **Tuples.** Everything uses the UNPRUNED test tuples, as the committed scores did. Pruning (`../VADE/models/.../tuples`) was itself done with the old labels: with AR=Guaraní, AR could never be a pruned source. A pruned re-score would need re-pruning, which means editing VADE's data, so it is out of scope here.
- **Bootstrap.** CIs were bootstrapped for P3 only. The X11/P2 fixed drops are point estimates.
- **Matcher quirk** (unchanged, score.py behaviour): MU v5 "Mauritian Creole, which is based on French" counts as "French". Substring matching over verbose answers can credit a language mentioned in passing, and aliases slightly widen this. Every alias hit is listed in `alias_usage.json` for audit.
- **Policy judgement calls** (all documented in the JSON):
  - FJ Fijian is accepted on v3/v6 only;
  - MU English is accepted on every template;
  - CUC is kept as a CU alias;
  - ZMK and other retired codes are not accepted.
