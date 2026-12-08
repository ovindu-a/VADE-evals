# G: Early pipeline + method baselines -- raw-output audit (2026-12-02)

Scope: methods/interventions/, methods/selections/, results/Qwen2.5-VL-7B-Instruct/ (dbm/ndm),
logs/dbm_*, logs/ndm_ceiling_sweep_manual.log, logs/score_*, logs/head_das_*, results/head_das/,
results/tier3/{dbm_identity,head_das_gate0.5,head_das_e3_scores}/, logs/scheduled/, ../VADE/results/, ../VADE/main (1).tex.
All numbers below recomputed from raw files unless marked [doc].

## 1. Phase A-C (PCA/SAE feature selection -> intervene.py), flags only

### 1a. Inventory
- 6 prediction files, each 14,052 rows (language cause 3,288; calling_code iso 3,600; capital iso 3,600; currency iso 3,564).
- Only `language` ever has a winner (all 4 selections). Selections sweep 29 layers x 7 C x 2 directions.
- methods/selections/flags/*_sae/winners.json are the KAGGLE-POOL winners (overwrote real-only, as RESULTS.md says).
  `scores/flags_flag_{only,ring1}_sae_summary.*` are the REAL-ONLY dictionaries' scores, whose winners exist only in git 49cf0b2.

### 1b. Scored summaries (score.py outputs, checked against files)
| run | cause | mean iso | final | iso matches_source (cc/cap/cur) |
|---|---|---|---|---|
| flag_only PCA (L2, 108/256 PCs) | 29.8 | 47.0 | 38.4 | 43.7/39.8/37.4 |
| flag_ring1 PCA (L7, 93/256 PCs) | 51.1 | 24.8 | 38.0 | 61.0/67.0/62.3 |
| flag_only SAE real-only | 1.5 | 94.2 | 47.9 | 0/0/0 |
| flag_ring1 SAE real-only | 1.5 | 94.2 | 47.9 | 0/0/0.2 |
| flag_only SAE kaggle (L23,170) | 2.2 | 94.7 | 48.5 | 0/0/0.1 |
| flag_ring1 SAE kaggle (L4,108) | 19.2 | 64.6 | 41.9 | 19.9/20.4/21.6 |

FINDING: PCA "cause" is entity substitution, not attribute transfer: on ISO rows (other attributes queried)
PCA flag_ring1 makes the model emit the SOURCE's capital/calling code/currency 61-67% of the time, MORE than
its language cause (51.1%). The PCA winners select the top-variance components (indices start 0,1,2,3,4,...;
108 of 256 at L2, 93 of 256 at L7) -- i.e. the entity code. Kaggle SAE flag_ring1 does the same at 1/3 strength
(cause 19.2 vs source-leak 19.9-21.6 on iso rows): its "cause" is also ~entirely entity transfer.
RESULTS.md presents 19.2% as attribute flipping; the iso split shows it is not.
PCA results are absent from RESULTS.md entirely.

FINDING: the two real-only SAE runs (flag_only vs flag_ring1) give byte-different files but identical
summaries (1.5 / 80.3-80.4 / 94.2) -- consistent with an intervention that does ~nothing (unhooked-like).

### 1c. Re-scoring with the CURRENT VADE/eval/score.py (scratch out_dir; repo untouched)
Committed summaries (methods/interventions/scores/*.md) were produced by an OLDER scorer. Current scorer, --attribute language, unpruned tuples:
| file | committed cause/final | current cause/final |
|---|---|---|
| flag_only PCA | 29.8 / 38.4 | 35.0 / 41.0 |
| flag_ring1 PCA | 51.1 / 38.0 | 57.6 / 41.2 |
| flag_only SAE real-only | 1.5 / 47.9 | 2.2 / 48.2 |
| flag_ring1 SAE real-only | 1.5 / 47.9 | 2.2 / 48.2 |
| SAE kaggle flag_only | 2.2 / 48.5 | 2.2 / 48.5 (unchanged) |
| SAE kaggle flag_ring1 | 19.2 / 41.9 | 19.2 / 41.9 (unchanged) |
So RESULTS.md's "real-only vs kaggle" contrast at flag_only (1.5 vs 2.2) is a scorer-version artefact: same scorer -> identical 2.2%.

### 1d. The "2.2%" SAE cause is essentially ZERO genuine flips (benchmark label artefact)
- flags/language test tuples contain 48 cause rows where source_label == base_label ("Spanish"/"Spanish": PY paired with CL, GT, HN, MX, both directions, 6 templates each). These count as cause hits for ANY output that says Spanish.
- Old scorer's 1.5% = 48/3288 = exactly these rows. Current scorer's 2.2% = 72/3288; 48 same-label + 24 genuine.
- Genuine cause (source != base label, official matcher), n=3240: real-only SAE flag_only 0.74%, flag_ring1 0.74%, kaggle flag_only 0.74%, kaggle flag_ring1 17.99%, PCA flag_only 34.04%, PCA flag_ring1 56.98%.
- Related gold-label bug: data/flags/ground_truth.json gives Argentina language = "Guaraní" (model says "Spanish" 6/6 templates; clean accuracy file stats/flags_predictions.jsonl). Pruning keeps AR as BASE (pruning checks only the source), so pruned language test has 24 AR-base/Spanish-source cause rows where the UNHOOKED model already "matches source". Together with the 48 same-label rows, an unhooked model scores cause 2.37% on pruned flags/language (72/3036).
- Other gold oddities visible as 6/6 clean failures: language NA, UZ (6/6), BZ "Belizean Creole" (5/6), BD "Bangla" (4/6); currency CU, CY, IE, SD, ZM (6/6), FI (5/6). Currency clean acc 86.9%, language 92.5%.

### 1e. Null-intervention floor across VADE (computed from VADE/models/Qwen2.5-VL-7B-Instruct/stats/*_predictions.jsonl x pruned test tuples)
"nullcause" = cause an identity (no-op) intervention scores; "base_ok" = clean base answer correct on cause rows (pruning does not check it).
| entity/attr | nullcause | base_ok on cause rows |
|---|---|---|
| flags calling_code / capital / currency / language | 0.00 / 0.00 / 0.00 / 2.37 | 100 / 100 / 86.8 / 92.1 |
| brands founded_year / hq_country / industry | 0.05 / 0.28 / 3.26 | 58.4 / 96.5 / 83.0 |
| animals body_cov / continent / habitat / reproduction / taxon | 0 / 2.42 / 1.87 / 0 / 0 | 92.3 / 94.8 / 94.4 / 100 / 100 |
| celebs birth_year / nationality / native_lang / occupation | 0.08 / 2.28 / 1.00 / 0 | 68.7 / 76.1 / 86.5 / 99.0 |
Null iso is 100% everywhere (iso rows are pruned on base). Paper/benchmark should report the null floor; it is <=3.3% so harmless for DAS's 40-90%, but it is the WHOLE of SAE's flags cause.

### 1f. Unpruned tuples deflate iso: Phase C was scored on data/flags/tuples (unpruned). On pruned rows, SAE currency iso is 94.3% (vs 82.7 unpruned) -- the iso "failures" were clean-model currency errors, not leakage.
Recomputed per queried attribute on pruned rows (my matcher ~= official): SAE real-only flag_only: language src 0.8/base 92.7, cc base 100, capital base 96.0, currency base 94.3.
PCA flag_ring1 pruned: language src 61.1; iso rows emit the SOURCE's value 59.5-63.1% (cc 61.0, capital 63.1, currency 59.5). Kaggle SAE flag_ring1: language src 19.5; iso source-leak 18.0-20.3.
=> PCA and kaggle-SAE ring1 "cause" ~= rate of whole-entity transfer: per-attribute selectivity ~1.0 (leak/cause). Neither method moved language selectively at any rate above ~1%.

### 1g. Selection sweeps (methods/selections/flags/*/sweep.jsonl)
- 352/304/406/406 configs (29 layers x 7 C x 2 dirs; PCA files have fewer rows = some C collapse). Only language scored; n_iso_attributes_scored = 0 on every row so iso_score == 1.0 by construction (RESULTS.md notes this).
- Proxy cause evaluated on only 49 (SAE) or 54 (PCA) held-out examples; chance 0.306 / 0.296. Winner = max over ~400 configs -> strong winner's curse (SE at p=0.7, n=49 ~= 6.5 pts).
- Proxy is FLAT in depth: SAE per-layer max cause at LAYER 0 is 0.57 (flag_only) / 0.63 (ring1); range across layers 0.55-0.76. PCA per-layer max 0.26-0.52 (only), ring1 0.39-0.57. Language is decodable from layer-0 image tokens (visual similarity of same-language flags: 15 Arabic, 12 Spanish of 84), so the proxy measures pixel-level decodability, not a causal variable. Nothing in it tracks the real causal profile (DAS peaks L12-20; facts not decodable at image tokens until ~L24 per D7).
- Ties: flag_ring1_sae winner (L4, C=0.3) ties at 0.735 with (L25,C=0.1, both dirs) and (L28 inverse,C=1.0); the reported winner layer is an arbitrary tie-break. flag_only_pca: forward/inverse tie.
- forward and inverse give near-identical numbers at every layer (e.g. SAE flag_only L23 0.735 vs 0.755): the 1-example-per-class entity-ID filter step does little.
- PCA winners select top-variance PCs (indices 0,1,2,3,4,... up to 149 of 256 at L2; up to 127 at L7): selecting "language features" by L1 probe on PCA = selecting the dominant (entity) subspace, which explains 1f.

## 2. DBM / NDM at image positions (results/Qwen2.5-VL-7B-Instruct/flags/{dbm,ndm}/language/, logs/dbm_*)

All flags/language, flag_ring1, residual (NDM: mlp_hidden), pruned test n=13,332 (3,036 cause rows). "src-leak" = mean % of ISO rows (cc/capital/currency queried) that emit the SOURCE entity's value.
| run (dir tag) | layer | opt steps | ce first10%->last10% | T_end | n_sel (>eps) | cause | iso | final | iso src-leak |
|---|---|---|---|---|---|---|---|---|---|
| L1_0.001_flag_ring1 (oldest) | 8 | 479 | 2.57->1.30 | 1e-7 | n/a | 55.0 | 39.2 | 47.1 | 46.6 |
| " | 14 | 479 | 2.54->1.10 | 1e-7 | n/a | 60.8 | 50.8 | 55.8 | 32.7 |
| T0.01-1e-07 | 10 | 480 | 2.51->1.36 | 1e-7 | 2095 | 52.4 | 44.9 | 48.6 | 41.3 |
| " | 16 | 480 | 2.23->1.15 | 1e-7 | 1916 | 60.4 | 56.9 | 58.6 | 25.6 |
| " | 20 | 480 | 2.36->1.24 | 1e-7 | 1934 | 51.9 | 56.8 | 54.3 | 25.7 |
| " | 22 | 480 | 2.34->1.18 | 1e-7 | 2008 | 58.5 | 57.1 | 57.8 | 23.3 |
| T0.01-1e-07_LR0.001 | 6 | 480 | 2.63->1.63 | 1e-7 | 2226 | 50.6 | 39.1 | 44.9 | 48.6 |
| " | 12 | 480 | 2.70->1.38 | 1e-7 | 2029 | 62.3 | 43.6 | 53.0 | 40.9 |
| " | 16 | 472 | 2.65->1.52 | 1e-7 | 1926 | 53.0 | 59.3 | 56.1 | 24.2 |
| " | 24 | 472 | 3.74->3.38 | 1e-7 | 1970 | 2.4 | 94.8 | 48.6 | 1.0 |
| " | 26 | -- | EMPTY train log, no eval | | | | | | |
| T0.01-0.01_LR0.001 (const T) | 16 | 480 | 2.98->1.27 | 0.01 | 407 | 62.1 | 59.3 | 60.7 | 24.1 |
| T0.01-0.01 MLR0 CLIP0 | 16 | 427 | 2.80->1.22 | 0.01 | 177 | 61.0 | 59.3 | 60.2 | 23.8 |
| T0.01-0.01 MLR0.2 CLIP1 | 16 | 427 | 2.82->1.20 | 0.01 | 371 | 60.8 | 60.5 | 60.6 | 22.9 |
| NDM mlp_hidden | 14 | 480 | 4.02->3.84 | 1e-7 | 9439/18944 | 2.4 | 98.4 | 50.4 | 0.0 |

FINDINGS
- DBM L24 and NDM L14 cause = 2.4% = EXACTLY the null-intervention floor on pruned flags/language (72/3036 = 2.37%, sec 1d). Both are zero-effect interventions; DBM L24's ce also barely moves (3.74->3.38). NDM L14 mask sigmoid_mean = 0.498 (a coin flip). Consistent with the 0% mlp_hidden/mlp_output ceilings at every layer in logs/ndm_ceiling_sweep_manual.log.
- MASKS DID NOT BECOME SPARSE. Mask logits are tiny: |m| <= 0.023 (annealed runs), <= 0.065 (const-T), NDM <= 0.015. With T -> 1e-7 the eval mask is sign(m): n_selected ~ 1916-2226 of 3584 (53-62%) at EVERY layer, including L24 where the intervention is null. "n_selected" in the annealed runs is the count of positive logits, not a sparse feature set. The l1_term at the last step (8-23) is not small either.
- But the sign pattern is not pure noise: masks of different L16 runs overlap well above chance -- the two annealed L16 runs share 1513 dims vs 1030 expected (1.47x); the three const-T L16 masks are NESTED (177 subset of 371 subset of ~407, 363/371 shared) and all fall entirely inside the annealed L16 mask (371/371, 177/177, 407/407). Cross-layer overlaps ~1.0-1.2x (chance). So there is a reproducible L16 "core" of ~177-400 dims; the rest of the annealed mask is near-random.
- Seed/config variance at matched settings is large: two nominally identical L16 annealed runs (T0.01-1e-07 vs T0.01-1e-07_LR0.001; differences: micro_batch 4x16 vs 5x13, 480 vs 472 steps) give cause 60.4 vs 53.0 (final 58.6 vs 56.1). The v2 log reported L16 cause 50.3% before logs/dbm_flags_language_layer16_eval_fix_manual.log re-evaluated the same mask to 53.0%. Report DBM with >=2 seeds or not at all.
- DBM "cause" is partly entity transfer: iso failures are dominated by the source's value (src-leak 23-26% at L16-22, 41-49% at L6-12). E.g. L16: iso 56.9 = 100 - 25.6 leak - 17.5 other.
- Z1 / P1 (results/tier3/dbm_identity/): all-ones mask through dbm/eval.py at L16 -> cause 37.5% (37.4 nocache); all-0.5 ("half") -> 4.6% (4.5). So the eval path reproduces the full swap and the source cache is not the issue; the trained mask (53-62%) genuinely exceeds the full swap (37.5%) and the 32-row ceiling (31.2% at L16 in logs/scheduled/ceiling_sweep_flags_language_flag_ring1_layers2-23.log). The const-T masks are SOFT (sigmoid in ~[0.002,0.998], mean 0.54): a soft partial blend beats both the full swap and a uniform 0.5 blend. "Full swap is an upper bound" is false for blends at image positions; plausible mechanism (untested): background tokens after the flag carry base identity by L16 (seq:after leak), so a full ring1 swap creates a base/source conflict the model resolves toward base (all-ones base-kept 57.5%), while a trained blend can suppress the base-identity directions.
- The ORIGINAL ceiling log (logs/ndm_ceiling_sweep_manual.log, 32 rows) reads residual flag_ring1 = 0.0% at layers 14-28 with iso_floor 100% at 16-28 (a perfect no-op), while the later scheduled sweep reads 50.0/43.8/31.2/.../15.6/0.0 at L14/15/16-21/22/23 and P1 reads 37.5% at L16 on 3,036 rows. The manual log is wrong (stale/buggy). It is the source of CLAUDE.md's NDM narrative ("at layer 14 ... residual flipped the answer outright"): that log shows residual L14 = 0.0%. Already flagged as Z11 in CLAIM_CANDIDATES.md; the CLAUDE.md text is still unedited.

## 3. VADE's own DBM runs (../VADE/results/Qwen2.5-VL-7B-Instruct/*/dbm/, const T=0.01, LR 1e-3, entity_ring1/flag_ring1/logo_ring1)
Local raw: flags capital/currency/calling_code (L0-26 step 2), animals body_covering/native_continent/primary_habitat (L0-26), brands founded_year (L0-6 only). They MATCH the manuscript's DBM rows exactly where checked (flags capital cause L0..L22 = 53.9,55.7,59.5,61.6,60.6,63.8,69.1,71.8,69.9,73.4,73.3,63.2; currency, calling code idem; brands founded_year L0-6 = 18.9/15.9/20.0/20.8).
Recomputed iso SOURCE-LEAK (mean % of iso rows emitting the source entity's value) -- not reported in the manuscript, though its own Metrics section promises an isolated/leaked/disrupted split "(not done yet)":
| attr | L0 cause / leak | best-cause layer: cause / leak | L24 cause |
|---|---|---|---|
| flags capital | 53.9 / 47.4 | L18 73.4 / 33.3 | 0.0 |
| flags currency | 44.5 / 35.4 | L20 71.9 / 15.7 | 5.7 |
| flags calling_code | 46.4 / 36.1 | L14 61.2 / 31.2 | 0.0 |
| animals native_continent | 59.7 / 32.5 | L12 62.3 / 12.3 (L14 60.4 / 7.5) | 2.4 |
| animals primary_habitat | 55.6 / 38.3 | L8 65.2 / 32.0 | 2.8 |
| animals body_covering | 53.8 / 29.5 | L8 57.5 / 30.2 | 1.5 |
| brands founded_year | 18.9 / 21.5 | (L6 20.8 / 21.4) | n/a |
- The leaked-vs-disrupted split is computable today from every existing predictions file (pct_matches_source on iso rows is already in the summaries). It directly shows early-layer DBM = entity substitution (leak 30-50% at L0-8), complementing the manuscript's Identity metric. Suggest adding "cause minus iso-leak" or the 3-way split as the benchmark's selectivity column.
- brands founded_year: DBM cause (18.9-23.0) ~= its iso leak (~21): pure entity transfer, zero attribute-specific control.
- DBM masks never become sparse: n_selected (sigmoid > 1-eps at T=0.01, i.e. logit > ~0.046) is 0-10 at L0-8 for most attributes (flags currency 0-5 at EVERY layer up to L22 while cause reaches 71.9%); |mask logit| <= 0.05-0.09; sigmoid_mean 0.50-0.70. So VADE's DBM is effectively a learned SOFT BLEND of ~0.5-0.7 across all 3584 dims, not a binary mask. This matters for the paper's description of DBM as "axis-aligned mask" and for the "DBM beats the full-swap ceiling" observation (sec 2).
- Every layer-24/26 DBM run is at the null floor (cause 0.0-5.7, iso 95-100): the image-position site is dead by L24 for every method -- the same handoff the mechanism paper localizes (image residual swap -> 0 from L23).

## 4. A training-target artefact explains DAS's year failure (benchmark-side, high importance)
- VADE/methods/common/targets.py: MAX_ANSWER_TOKENS = 3; DAS and DBM (das/train.py:195, dbm/train.py:258) are trained with teacher-forced CE on at most the first 3 gold tokens.
- Qwen2.5 pre-tokenizer (tokenizer.json, regex `\p{N}`) splits digits one per token; no multi-digit tokens exist in the vocab. " 1995" -> [' ', '1', '9', '9', '5']. The 3-token training target is therefore [' ', '1', '9'] = the CENTURY.
- Pruned test tuples: base and source share the century on 45.6% of brands/founded_year cause rows and 52.2% of celebrities/birth_year cause rows -- on those rows the cause target is IDENTICAL to the base answer (zero training signal); on the rest the only learnable signal is the century digit.
- Manuscript (Observations, line ~499) attributes DAS Cause <= 1.5 on both year attributes to the representation ("two exceptions are the year-valued attributes"). This is at least partly a supervision artefact: DAS was never trained to move the year. DBM still reaches 18.9-23.0 on founded_year because its blend transfers the whole entity (leak ~21%). Recommend: retrain DAS on years with MAX_ANSWER_TOKENS >= 5 (or score/train on the decade+year digits), or drop the year claim. The mechanism paper's CLAUDE.md already documents the same 3-token century trap for token scoring.
- calling_code is safe (prefill ends in '+', codes are 1-3 digits; 0.0% of pairs share the first 3 digits).

## 5. DAS / DBM at the mechanism sites (results/head_das/flags/, results/tier3/head_das_gate0.5/, head_das_e3_scores)
Re-scored myself with VADE's contains_label against the PRUNED test tuples. head_das sampled its eval rows from the UNPRUNED tuples: 5.1% of every predictions file (88-206 rows) are rows pruning removes (clean-model errors), which deflates iso. The committed head_das_e3_scores used the unpruned set (e.g. language: e3 69.3/49.3 -> pruned 72.5/49.6; calling_code 94.0/82.5 -> 94.0/85.6).
| run | train rows | cause | iso(base) | iso src-leak | final (pruned) |
|---|---|---|---|---|---|
| common10 heads, das_fixed kfull (no training = full head swap), capital / cc / currency | 0 | 97.9 / 95.1 / 82.8 | 2.3 / 2.5 / 1.0 | 87.6 / 88.2 / 95.3 | 50.1 / 48.8 / 41.9 |
| language das_fixed k8 / 16 / 32 / 64 / 128 / 256 | 10000 | 14.8 / 21.6 / 35.4 / 34.7 / 48.5 / 76.3 | 89.4 / 82.4 / 74.3 / 77.8 / 70.2 / 41.0 | 0.8 / 1.6 / 3.4 / 3.2 / 6.8 / 27.3 | 52.1 / 52.0 / 54.9 / 56.3 / 59.4 / 58.6 |
| language das_fixed k512 (= full; loss 1.94->2.12) | 6000 | 99.8 | 1.8 | 89.5 | 50.8 |
| language das_rotated m1e-3 / m3e-3 / m3e-4 (default mask lr) | 6000 | 99.8 | 1.8 | 89.5 | 50.8 |
| language das_rotated mlr4, m1e-4 / 3e-4 / 1e-3 / 3e-3 / 1e-2 | 6000 | 76.7 / 68.6 / 55.4 / 42.8 / 32.3 | 44.5 / 52.1 / 64.3 / 74.5 / 80.4 | 22.2 / 16.1 / 8.6 / 4.3 / 2.2 | 60.6 / 60.4 / 59.9 / 58.6 / 56.4 |
| DBM mlp_hidden blocks 23-26, language / capital / currency / calling_code | 4000 | 72.5 / 68.0 / 52.4 / 94.0 | 49.6 / 52.2 / 68.9 / 85.6 | 12.3 / 9.0 / 5.0 / 1.7 | 61.0 / 60.1 / 60.7 / 89.8 |
| gate=0.5 control (untrained) same site, language / capital / currency / cc | 0 | 12.6 / 41.2 / 36.9 / 93.0 | 20.7 / 32.8 / 39.1 / 49.2 | 57.1 / 49.3 / 52.5 / 30.2 | 16.7 / 37.0 / 38.0 / 71.1 |
FINDINGS
- Three das_rotated runs (m1e-3, m3e-3, m3e-4 at default mask lr) NEVER LEARNED: loss rises (3.15->3.40, 5.66->5.96, 2.28->2.50), mask_sum = full dim (256/512/512, all n_above_0.5), and their predictions.jsonl are BYTE-IDENTICAL (md5 43371e15...) and score identically to the full swap / k512. Also language_das_rotated_m3e-4_b20 and language_das_fixed_k128_full are train-only orphans (no eval).
- Every head-level config of the movers sits on one frontier: cause + iso ~= 117-121 for k>=64 and all mlr4 runs (final 56-61); no subspace of the 10 mover heads escapes it. Consistent with "movers carry the entity": the subspace dial trades cause against iso; small-k iso failures are mostly DISRUPTION ("other" = 100 - iso - leak: k128 23%), large-k failures LEAKAGE (k256 27.3 leak).
- The late-MLP DBM masks again have n_selected = 0 in all four blocks and sigmoid_mean 0.47-0.49 (|logit| <= 0.042): the trained edit is a soft per-neuron blend around 0.5, not a sparse neuron set. The gate=0.5 control shows the learned deviations matter a lot (+44 final on language, +23 capital, +23 currency, +19 cc), so PAPER_TODO's "+18-43" holds on pruned rows too (18.7-44.3).
- In the MLP edit, iso failures are concentrated on calling_code as the NON-target (language-trained mask: cc iso 23.9 base / 11.8 source, ~64% neither; capital mask: cc 13.3 base) -- the multi-digit answer is the fragile one, matching block 25's calling_code role.

## 6. Does any existing run give PAPER_TODO 6 P0's "matched-budget method comparison"? No -- but a partial, honest comparison exists.
Best (cause+iso)/2 over layers, flags, from the manuscript's own tables (parsed from ../VADE/main (1).tex; image positions, full pruned test) vs the readout edit (results/head_das, my pruned re-score, 4000-row sample):
| flags attr | DAS img (layer) | DBM img | RLAP | SAE | readout edit MLP23-26 | mover heads best (lang only) |
|---|---|---|---|---|---|---|
| language | 89.7 (L16) | 61.0 | 50.4 | 50.2 | 61.0 | 60.6 |
| capital | 89.0 (L14) | 64.0 | 49.2 | 49.6 | 60.1 | -- |
| currency | 70.5 (L12) | 73.7 | 50.2 | 50.0 | 60.7 | -- |
| calling_code | 81.9 (L16) | 59.9 | 49.2 | 49.5 | 89.8 | -- |
- On the benchmark's own metric the planned "mechanism -> better edit" payoff currently LOSES to image-position DAS on 3/4 flags attributes (by 29, 29, 10 points) and wins only on calling_code (+7.9). This must be known before writing sec 6 of the paper.
- Not matched: (i) training rows (head_das 4000-10000, 1 epoch; VADE DAS budget is a TODO in the tex), (ii) eval rows (4000-row sample incl. 5% unpruned vs full pruned set), (iii) patch timing (head_das patches every answer token; VADE prefill-only), (iv) Identity is not measured for head_das at all.
- Many method "peaks" are the do-nothing point: RLAP/SAE flags best finals (49.2-50.4) sit at L22-26 with cause 0.0-2.4 and iso ~98-100. Manuscript SAE flags language cause 1.7 at L2-26 and RLAP/DBM language 2.3-2.4 at L22-26 are AT the null floor (2.37%, sec 1e). Add an explicit "no intervention" row (cause = floor, iso = 100, final ~= 51.2 for flags/language).

## 7. Reconciling the VADE manuscript's cross-modal transplant ("24% mean retention") with the 91.7% head interchange
- The 24% figure is not in the local .tex; the local cross-modal section has no results table; the transplant table (FYP-DATA/Cross-Modal-K512/transplant/final_transplant_table.json, referenced by ../VADE/cross_modality_experiments/analysis/*.py) is NOT in either checkout, so I could not recompute it. make_tables.py computes the mean over 46 values (23 attribute x layer cells x 2 directions, occupation L20 excluded).
- What is transplanted, concretely (../VADE/cross_modality_experiments/das/cross_modal_transplant.py + tex): a rank-512 DAS rotation trained on the residual stream at the entity's 24-36 IMAGE tokens is applied at the single LAST token of the entity NAME in text (and vice versa), at layers 10-20, for brands hq_country/industry and celebrities nationality/occupation. Metric: (C_transfer - C_random)/(C_native - C_random) on cause.
- The 91.7% (results/text_entity_contrast/flags_crossmodal) is: raw activations of the 10 mover heads at the ANSWER column (blocks 21-23, after the handoff), from a text-named run installed into an image run, FLAGS; same-modality donor also 91.7%, so on a retention-like scale it is ~100%. On brands/celebrities the same install gives 30-47% with cross ~= same (PAPER_CLAIM_AUDIT 2c), i.e. retention again ~1.
- They differ on five axes, each enough to explain the gap: (1) entity set: flags vs brands/celebs -- no overlap in attributes; (2) depth: L10-20 vs blocks 21-23 -- the transplant layers are all BEFORE the handoff, where by the mechanism paper's own data the image-side entity code is still at image tokens and the name-side code at the name token, i.e. the two pathways have not yet converged on a shared site; (3) position: 24-36 image tokens vs 1 name token (the manuscript itself notes text DAS overfits on one position) -- a rotation fitted to the joint statistics of 24-36 image positions has no reason to align with a single text position's geometry; (4) object: a TRAINED ATTRIBUTE subspace vs RAW ENTITY activations -- the mechanism paper's own claim is that what is shared is the entity identity at the movers, not an attribute-specific subspace (head_das: no 10-head subspace separates language from the entity, sec 5); (5) metric: floor-corrected retention vs raw transfer.
- Suggested one-line reconciliation for both papers: "Before the handoff (L10-20) the image and text pathways hold attribute-aligned subspaces that are only partly shared (24% retention); after the handoff the same mover heads carry a modality-interchangeable ENTITY code (cross = same-modality donor)." Testable cheaply: run the existing transplant at L22-24 with last-token sites in both pathways, and run the head install with das_fixed k-subspaces (sec 5) trained in text and applied in image.

## 8. What of the early phase is worth putting in the paper
1. Benchmark-side methodology (strongest): (a) the null-intervention floor per attribute (sec 1e) and the 48 same-label + 24 AR-gold rows in flags/language; (b) iso failure split leaked/disrupted, computable now from every summary (secs 1f, 3); (c) the year-attribute supervision artefact (sec 4); (d) unpruned-vs-pruned tuples change iso by up to 12 points (currency 82.7 -> 94.3).
2. A bounded negative baseline: dictionary feature selection (PCA/SAE + L1 probe) -- proxy is layer-flat (layer 0 already 0.57-0.63) and the real effect is either null (SAE: 0.74% genuine cause) or whole-entity transfer (PCA ring1 57% cause with 59-63% source leak on other attributes; kaggle SAE ring1 18% with 18-20% leak). Do NOT quote 2.2%/19.2% as attribute flips.
3. Methodological lesson for the mechanism paper: trained soft blends exceed the full-swap "ceiling" at image positions (P1: all-ones 37.5% vs trained 53-62%), so ceilings bound subsets only for binary masks evaluated in the same setting; and DBM/NDM masks in this codebase are soft ~0.5 blends, never sparse -- describe them as "learned per-dimension interpolation".
4. Not worth including: the oldest ceiling log (manual), NDM L14 (null), DBM L24 (null), the three never-learned das_rotated runs, real-only vs kaggle SAE contrast (scorer-version artefact).

## 9. Follow-up experiment ideas (cheap first)
- CPU, now: re-score every VADE method with the 3-way iso split and a null row; recompute DAS/DBM finals on pruned rows only for head_das.
- Fix flags gold (AR language -> Spanish; check NA, UZ, BZ, BD and the currency 6/6 failures CU, CY, IE, SD, ZM) and drop same-label cause pairs; rebuild tuples.
- Retrain DAS on founded_year/birth_year with MAX_ANSWER_TOKENS >= 5 (or year-only targets) at 2-3 layers; if cause rises, the manuscript's year exception is an artefact.
- Matched-budget P0: same train rows/epochs/eval rows/pruned set/prefill-vs-continuous patch for DAS@image L14-16, DBM@image L16, DBM@MLP23-26, DAS@movers k128; report Identity for all.
- DBM: >=2 seeds at L16 (60.4 vs 53.0 seen); force sparsity (higher l1 or hard-concrete) to see whether the ~177-400-dim nested core alone reproduces the 60%.
- Mechanism of "blend beats swap": combine the ring1 swap with seq:after (or full_image) swap at L16 -- if the full swap rises toward DBM's 60%, the base-identity leak into later background tokens is the cause.
