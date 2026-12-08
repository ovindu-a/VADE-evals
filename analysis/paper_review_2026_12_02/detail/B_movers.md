# B. Mover heads (sufficiency / necessity / content) -- raw-output audit

Scripts used: /private/tmp/claude-503/-Users-ovindu--claude-spares-spare-5CI2Vq/616614e6-dd9d-4204-9990-96b094323c49/scratchpad/bscripts/*.py
(VADE matcher copied from VADE/eval/score.py: casefold + NFKD + whole word; tuples from VADE/data/flags/tuples/*/test.jsonl).

## 1. results/head_swap_vade/flags (the R10 continuous install, common5/common10/top8)

### 1.1 The run was killed, not filtered (language never ran)
- Every arm file has 39,552 rows = 9,888 unique generations; log header says 14,052 generations / 56,208 rows planned.
- logs/head_swap_vade_full_common5_common10_top8_b64.log ends at `9888/14052 generations (currency)` followed by a
  `KeyboardInterrupt` traceback (inside PIL image decode). Generations were ordered calling_code -> capital -> currency -> language,
  so ALL language-queried rows (4,164 gens) are absent. PAPER_CLAIM_AUDIT 1b already notes "language is not scored"; it does not
  say why. The reason is an interrupted run, so the scores/*.md "mean across 3 target attributes 45.0%" and the per-target tables
  are computed on a truncated file (the `language` target table has no cause row at all).
- The traceback's source lines do not match the line numbers (line 339 shows `load_jobs` code inside `build_batch`, line 671 shows an
  argument list) -> head_swap_vade.py was edited on the pod while this process ran. Harmless for the outputs, but the code that
  produced these files is not exactly the committed file.
- Read-back checks: `worst |installed - read| = 0.00e+00 over 12 steps` for all three sets (exact). 

### 1.2 Recomputed per queried attribute (unique generations; s = source label only, b = base only, o = neither)
| arm | capital s/b/o | currency s/b/o | calling_code s/b/o |
|---|---|---|---|
| clean | 0/100/0 | 0/82.6/17.4 | 0/100/0 |
| full_image | 97.3/0.2/2.4 | 84.4/0.2/15.3 | 97.1/0.0/2.9 |
| common5 | 92.0/2.4/5.6 | 49.1/16.0/34.9 | 69.4/5.3/25.3 |
| common10 | 98.0/0.1/1.8 | 72.1/4.2/23.7 | 95.5/0.2/4.3 |
| top8 | 96.5/0.3/3.2 | 70.7/5.4/23.9 | 87.4/1.2/11.4 |
| random (all 3) | 0/100/0 | 0/82.6-83.0/~17 | 0/98.6-100/0-1.4 |
Matches scores/*.md exactly (95.5/98.0/72.1). Template spread is tiny for capital (96.7-98.8) and calling_code (95.2-96.0);
currency template v1 is the worst (65.6 vs 75.9 for v5).

### 1.3 Currency's clean ceiling is a LABEL problem, not a mover problem
- Clean (no patch) base accuracy on currency is 82.6%, not ~100%. Per base country: CV 0% (model says ' COP.' for Cape Verde),
  FI 17%, MU 17%, HN 50%, GR 83%; every other country 100%. Capital and calling_code clean are 100% for all 25 bases.
- The most frequent "other" outputs under common10 are currency codes that are plausible-but-wrong (ZMK 104 gens = Zambia's
  pre-2013 code where the label is presumably ZMW; COP 69; HND/HNE 45 for Honduras' HNL). So a good share of currency's
  72.1 vs 84.4 gap and its 23.7% "other" are the same label/knowledge failures the clean model has, i.e. currency's number is
  bounded by the model's own knowledge. Worst currency SOURCES under common10: CV 0%, ZM 2%, MU 5%, AO 6%, GT 35%, HN 47%, PY 54%.

### 1.4 Cape Verde is the one systematic mover failure (missed)
Per-source cause under common10: capital CV 56% (all other 24 sources >=96%), calling_code CV 29% (next worst PT 91%).
What the model says instead for a CV donor: '239' (Sao Tome) 43+ gens, 'Bissau' (Guinea-Bissau), 'Sao Tome', '230' (Mauritius),
and capital text like "Bissau, which is the capital of Cabo Verde" -> the installed head values carry "small Lusophone
African island state" but not WHICH one. The clean model reads CV correctly (Praia 100%, 238 100%).
BUT full_image also fails CV capital (56/144 = 39% vs common10 80/144 = 56%; calling_code full_image 132/144 = 92%).
So for CV capital the 10 heads beat the full image swap -- the image-position swap at layer 0..L is itself lossy for this flag,
and the "heads carry ~95% of the full image's effect" ratio is not uniform per item. Per-country ratio is worth a footnote.
Base-side effects are flat (worst base country 96% capital, 91% calling_code): failures are a property of the donor flag.

## 2. results/tier3/head_swap_vade_heldout (P3) -- the only full 4-attribute install

### 2.1 "Held-out heads" are byte-identical to common10
results/tier3/heldout_heads/heldout_consensus.txt = `21.1,21.5,22.13,22.15,22.17,22.19,23.3,23.4,23.6,23.17` = COMMON10
(methods/head_swap_vade.py:128). Re-ranking on the TRAIN split reproduced the same 10 heads, which is a good stability result,
but it means P3 is not a different head set: it is common10 re-run on test with all 4 attributes. Docs should call it
"common10 re-derived on train reproduces itself" rather than "held-out heads reach X". Per-attribute train top-10s differ from the
test-derived top8 only at the tail (calling_code adds 23.7, capital 23.2, currency/language 23.11).
The random null drawn for `heldout` (21.7, 22.7, 22.12, 22.23, 22.27, 23.1, 23.5, 23.14, 23.15, 23.19) is the same draw as the
sub7 run's null (same seed, same set size), so the two "random" controls are not independent draws.

### 2.2 Recomputed cause / iso (VADE matcher, all rows)
| arm | calling_code | capital | currency | language |
|---|---|---|---|---|
| heads_heldout (=common10) | 95.4 / 2.4 | 98.0 / 2.5 | 72.2 / 0.9 | 93.8 / 1.7 |
| heads_heldout_per_attr | 95.6 / 2.3 | 97.8 / 2.3 | 74.4 / 0.8 | 93.9 / 1.6 |
| random_heldout | 0.0 / 92.0 | 0.0 / 91.7 | 0.0 / 97.5 | 2.2 / 94.1 |
| random_per_attr | 0.0 / 92.2 | 0.0 / 92.2 | 0.0 / 97.8 | 2.2 / 94.6 |
(cause / iso, %). Per-attribute top-10 buys nothing over the shared set (+/-0.2 except currency +2.2): the shared set is the mechanism.
Run-to-run reproducibility: common10 at batch 64 (R10) vs batch 16 (P3) -> 36,904/39,552 = 93.3% byte-identical texts; cause
flips between runs: calling_code 15/3600, capital 4/3600, currency 22/2688. Treat differences < ~0.6 pt as noise.
Log: "3411 hook calls ran past the donor's recorded steps (donor hit EOS first); the last donor step was held" -- when the base
generates longer than the donor, the last donor step is replayed for every extra step. Never discussed; it only affects tails of
long answers, but it means the install is not a clean "replay the donor" beyond the donor's own length.

### 2.3 Language's 93.8% is depressed by a benchmark label, not by the movers
- Source AR: 0/138 cause. VADE ground truth gives Argentina language = "Guaraní" (VADE/data/flags/ground_truth.json); the
  installed model answers "Spanish." (113 gens). Excluding AR sources, language cause = 97.9% (n=3150).
- The same label creates the random null's 2.2% "cause": all 72 random-arm hits are a Spanish-speaking base saying "Spanish"
  with a PY/MX/CL/GT/HN source whose label is Spanish. Base PY (label Spanish) is the worst base (78%).
- GH/ZM/MU source misses (English/English/French labels) are "Twi", "Chichewa", "Creole": 57/59 of them fall in templates
  language_prefill_v3 (35) and v6 (22), whose question is "a language SPOKEN/USED in the country" -- these are CORRECT
  answers penalised by a single-label scorer. Under the install the model picks the source's non-official language more often
  than clean does (no clean language arm exists to quantify this; R10 never reached language). So the true language transfer is
  ~98-99%.
- Same Cape Verde signature as R10: capital 55%, calling_code 27%, currency 0% (CV, ZM, MU, AO currency all <=4%: label/knowledge).

## 3. P9 mover_subsets (results/tier3/mover_subsets/heads_rows.jsonl) -- the unwritten conjunction verdict

Setup (summary.json config): text_entity_contrast `heads` phase, 64 pairs x 4 attrs -> 252 rows/arm (4 dropped: golds never
diverge), max_new_tokens 8, L_e = 21 for both image and text, seed 0. Log eligible n = 230 (image) / 232 (text). My numbers below use
all 252 rows (so transfer is ~2-3 pt lower than the log's eligible-only table; e.g. image_movers 88.1 vs log 90.9). `ld` = per-row
logit difference (source - base) at the divergence token; clean -10.30, source_clean +10.77 (image).
summary.json is 136K but rows.jsonl is EMPTY (0 bytes); only heads_rows.jsonl holds the data.

### 3.1 Verdict: strongly SUPERADDITIVE (PAPER_TODO "[P1] Write up P9's verdict" is still open -- here it is)
| | image | text |
|---|---|---|
| clean -> source ld gap | 21.07 | 21.99 |
| all 10 movers, delta ld | 17.14 | 17.98 |
| SUM of 10 single-head deltas | 5.16 | 4.57 |
| all10 / sum(singles) | **3.32x** | **3.94x** |
| mean pairwise interaction (pair - a - b), 45 pairs | +0.31 | +0.34 |
| SUM of leave-one-out drops | 15.44 | 14.37 |
- No single head transfers anything: every single arm is 0.0-0.8% transfer (image) and 0.4% (text) -- identical to random10.
- Best pairs: 22.19+23.4 (8.7% image / 11.1% text), 21.1+23.4 (7.1 / 2.8); every other pair <= 2.4%. ALL 45 pair interactions are >= 0
  (none negative), largest +2.02 (21.1+23.4, image) and +3.11 (22.19+23.4, text).
- Leave-one-out from 10: worst is -23.4 (65.1% image / 67.9% text), then -22.19 (74.6/68.3), -21.1 (75.4/77.0); removing 22.13 or
  23.17 costs nothing (88.1/87.7 vs 88.1 all10).
- Interpretation: singles sum to ~1/3 of the joint effect, yet the LOO drops sum to ~the joint effect. That is the signature of a
  saturating/threshold readout downstream (each head is marginal near zero, roughly additive near the top), i.e. a conjunction
  in the low-dose regime. It is the logit-level version of "no head is necessary, the set is sufficient". Strong, clean, unreported.
- Head importance ordering (single, pair-interaction and LOO all agree): 23.4 >> 21.1 ~ 22.19 > 23.3 ~ 23.6 > 21.5/22.15/22.17 >
  22.13 ~ 23.17 ~ 0. **22.13 and 23.17 are dead weight in common10 by every measure** (single +0.02/+0.06, LOO 0.05/0.2).
  common10 could be reported as an 8-head set with no loss; the 5 strongest are exactly common5 (21.1,22.19,23.3,23.4,23.6), yet
  common5 alone only reaches 69-92% (R10), so the three weak heads 21.5/22.15/22.17 matter jointly but not individually.
- Image and text agree head-for-head (rank order of singles and LOO identical at the top: 23.4, 22.19, 21.1) -> strong support for
  "the same movers serve named-in-text entities". text image_movers 85.3% vs image 88.1% (all rows).
- Per-row: of 222 image rows hit by all10, 151 survive every single LOO; 71 rows fail at least one LOO; one text row hit by all10
  fails under ALL 10 LOO arms (a pure-threshold row). Residual all10 failures are currency (18 of 22 image, 25 of 31 text).
- The script's own `top5/top10` (ranked by this phase on L_e=21: 24.25, 23.4, 26.24, 21.1, 23.3, 26.22, ...) include post-handoff
  blocks 24-27; its top10 (77.0%) is WORSE than the hand-picked movers (88.1%), and top5 is 32.1%. The ranking criterion picks
  late heads that look important but transfer less -- worth a sentence, since it says ranking by a single-head score misses the
  conjunction (consistent with superadditivity).

## 4. X11 mean vs zero ablation of common10 (results/x11_hold_checks/full/raw/x11_flags/rows.jsonl)

Config (run.log): vrh_ablation.py, 84 items x 4 attrs x **2 templates** (v1,v2 only) = 672 gens/arm, 24 arms, batch 48,
10 block-matched random sets used for BOTH zero and mean (same draws -> paired). `mover_name_rank` is None for every
common10 row (672/672), so the name-rank readout is not available for the ablated movers themselves (only for random arms).
Log line: "[vade_matcher] /tmp/x11/VADE/eval/score.py not found; using methods/common/text_match.py" (same matcher, copied).

Accuracy (clean 89.0): zero:common10 38.2, mean:common10 26.8; random sets 88.1-90.2 (zero) / 88.4-89.9 (mean). Per attribute
zero/mean: capital 39.9/23.2, currency 23.2/31.5, language 77.4/48.8, calling_code 12.5/3.6. Note currency is the ONE attribute
where mean ablation hurts LESS than zero.

Conditional on clean-correct (my recompute): language kept 82.2% (zero) vs 52.2% (mean); capital 43.8 vs 25.5; currency 30.0 vs 40.8;
calling_code 13.3 vs 3.8.

### 4.1 What the model says instead -- the two ablations are not "more vs less damage", they inject different things
- ZERO -> default/prior answers: currency 'USD.' (39 of 91 errors), calling_code '234.' (Nigeria, 60 of 137), capital 'Santiago.' 23,
  'Madrid.' 13, 'Buenos Aires.' 10; language 'English.' 11. A high-frequency "generic country" prior.
- MEAN -> a specific injected entity: language 'Arabic.' 66 of 75 errors (56 distinct items answer Arabic), calling_code
  African codes 243/237/254/234/230; capital mostly REFUSALS ("not directly visible in the image..." ~80 of 114 errors) plus
  'Abuja', 'Tunis'. The across-flag mean of the mover outputs decodes as an Arab/African country (15/84 labels are Arabic, and
  pan-Arab red/white/green/black is the modal flag palette -- hypothesis, untested). Mean-ablation is therefore NOT a neutral
  baseline here; it is a patch toward the "average flag" entity.

### 4.2 Language's "backup route" is mostly a shared-value effect
Language kept under ZERO, split by how many of the 84 countries share the label:
| label shared by | zero kept | mean kept | n (clean-correct) |
|---|---|---|---|
| 1 country (unique) | 66.7% | 33.3% | 60 |
| 2-4 | 72.0% | 12.0% | 25 |
| >=5 (Arabic 15, Spanish 12, English 9) | **98.6%** | 81.9% | 72 |
So most of language's resilience is that a coarse cue (region/colour) suffices to name Arabic/Spanish/English. There is still a
real residual route (two-thirds of UNIQUE-language items survive zero ablation, e.g. vs capital 43.8 overall). Languages lost entirely
under zero: Dari, Bangla, Dutch, Greek(CY), Amharic, Swahili(KE,TZ), Khmer, Lao, Luxembourgish, Kinyarwanda. Currency's reverse:
shared EUR items under zero keep 5.9% (n=17; collapse to USD) vs unique 33.6%.
Any claim "language has a mover-independent route" should be stated on unique-label items (66.7%), not the pooled 77.4/82.2%.

## 5. Zero-ablation runs: E9 (results/vrh_ablation/flags), P2 (results/tier3/vrh_mover_random), X11

### 5.1 The vrh_ablation CLEAN baseline is corrupted by a batched-generation glitch (affects E9, P2, X11)
Clean accuracy is 88.7-89.0% in all three runs, while head_swap_vade's clean arm is 100% on capital/calling_code for its 25
countries. Reading the clean rows: of ~75 clean errors per run, **37 (E9) / 38 (P2) / 28 (X11) are corrupted spellings of the
right answer**: ' Tashkan.' (UZ), ' Kigoradi.' (RW), ' Reykkjavik' (IS), ' Windhouk.' (NA), ' Vienteiane.' (LA), ' Monroaco.' (LR),
'37.' for 374/375 (AM, BY), '67.' for 679 (FJ), and outright garbage `' As\n addCriterion\n\n addCriterion...'` (PY capital),
`' UGX\n addCriterion\nThe flag in the image'`. 'addCriterion' appears in 7/7/9 clean rows and 46/49/260 rows over all arms.
The corruption is batch-composition dependent: E9 and P2 (same batch profile, 128) produce 649/672 identical clean texts and the SAME
corruptions; X11 (molab, batch 48, uv venv) corrupts DIFFERENT rows (P2 vs X11 identical clean texts 586/672; e.g. X11 gets
Tashkent/Kigali/Asuncion right but writes ' Belmop.', ' Xf.' (XAF), ' FFJ.'). vrh_ablation batches mix currency's long few-shot
prompts with short ones (job order AF/cap, AF/cap, AF/cur, AF/cur, ...), so short prompts carry heavy LEFT padding under EAGER
attention (vrh_ablation.py:426 `attn_implementation="eager"`, generate at :494). Likely cause: left-pad + eager/bf16 numerics
in Qwen2.5-VL generation. Consequences: (i) clean accuracies differ by up to 5.3 pt between "identical" runs (currency 82.7 P2 vs
77.4 X11; capital 87.5 vs 91.1), so X11 and P2 numbers should not be mixed in one table; (ii) the paired comparisons (ablated vs
clean in the same run) are still valid in direction, but absolute levels carry ~5% noise. Fix: sort jobs by prompt length or
batch per template; rerun clean once at batch 1 to get the true ceiling.

### 5.2 Numbers (recomputed from rows; match the logs)
| arm | acc | cap | cur | lang | cc |
|---|---|---|---|---|---|
| E9 clean | 88.8 | 87.5 | 82.7 | 93.5 | 91.7 |
| E9 zero:park_vrh | 81.7 | 81.5 | 61.9 | 91.1 | 92.3 |
| E9 park random0-2 | 86.3-87.8 | 86.9-87.5 | 73.2-79.8 | 91.7-93.5 | 91.1-92.9 |
| E9 zero:common10 | 37.9 | 37.5 | 27.4 | 75.6 | 11.3 |
| P2 zero:common10 | 38.1 | 37.5 | 26.8 | 75.6 | 12.5 |
| P2 random0-4 | 87.4-89.6 | | | | |
- PAPER_TODO "-51 points vs <=1.3 for random": P2 clean 88.7 -> common10 38.1 = -50.6; random arms 87.4-89.6 = -1.3..+0.9. Confirmed.
- Park VRHs: damage is almost all currency (-20.8 vs random -2.9..-9.5); the VRH random null for currency itself spans 73-80, so
  VRH currency effect over its null is ~-11..-18 pt. language/calling_code unaffected. INDEX CHECK passes (park 98.1 percentile,
  @1based 74.2). Note the index-check box generations are themselves malformed JSON (`"flag": "{"bbox_2d": [140, 1`), same glitch.
- mover name rank (156 names, chance 78.5): clean 1.61 mean, 93.8% rank-1; zero:park_vrh 2.49 / 91.4% -- VRH zeroing barely
  dents the movers' entity write, consistent with VRHs (blocks 14-19) not being the entity's path to the movers.

## 6. head_cross (results/head_cross/flags/*, results/tier3/head_cross_seed1/)

### 6.1 Integrity
- `self` cell is 91.8-93.4% base_q1, not ~100%; EVERY non-base self row has generated == clean (18/18 n64, 21/21 seed1, 17/17
  hold0): the patch is an exact identity and the misses are the clean model failing the stored label (currency 13-15, language 3-4,
  calling_code 1-3). So the "self must be ~100%" line in the log is satisfied once label failures are removed.
- cross_n256.jsonl has 1,082 rows of a planned 8,192 (log ends after the read-back check; 135 pairs/cell). It is a truncated run;
  CLAIM_CANDIDATES Z4 already says "n256 adds no new pairs"; it should not be cited as n=256.
- cross_n16 is (per Z4) a subset of n64; cross_n16_sub7 is flat (flag == self == question == both ~92% base) -- the 7-dim
  subspace install transfers NOTHING across entities (flag cell base_q1 92.2%, source_q1 0%). Consistent with sub7's score files.

### 6.2 The "-16pp different-question shift" is a calling_code alignment artefact -- and it is ALREADY settled by existing files
Per-attribute source_q1 (flag cell = donor asked same question; others = donor asked q2):
| q1 | matched n64 same / diff | seed1 same / diff | hold0 same / diff | step0 same / diff |
|---|---|---|---|---|
| capital | 98 / 92-97 | 98 / 95-97 | 98 / 97 | 86 / 84 |
| currency | 47 / 44-55 | 44 / 39-53 | 47 / 44-56 | 36 / 34-45 |
| language | 86 / 84-86 | 88 / 86-88 | 86 / 84-86 | 83 / 80-83 |
| calling_code | 94 / **25-39** | 95 / **28-42** | 95 / **86-91** | 2 / 2 |
Whole-design: matched flag 81.2 vs both 65.1 (seed0) / 81.2 vs 65.2 (seed1); hold0 81.6 vs 80.5 (-1.1); step0 51.6 vs 52.0 (+0.4).
The entire matched shift comes from calling_code (and noise in currency): a donor that answered a non-numeric question has
non-digit states at steps >=1, which the step-matched replay installs into a digit sequence. Holding the donor's step-0 value
removes it. ATTRIBUTE_HEAD_EXPERIMENTS.md (lines ~1192-1241) already reports -16.1 -> -1.2 -> +0.4, but PAPER_TODO still lists
"[P1] Settle the P5 caveat: under --align matched, the -16pp shift is not yet attributable to content" as OPEN -> stale item;
verdict from raw data: the movers' content is question-independent (entity data), shift ~0 once alignment is controlled.
- The QUESTION-only cell (same flag, donor asked q2) keeps base_q1 only 50-70% for calling_code (vs 92-100 capital/language): same
  artefact -- replaying another question's later-step states destroys a multi-token numeric answer ('243.', '506.', '230.').
- head_cross's currency transfer (44-47%) is far below R10/P3's 72%: head_cross scores against 84 countries' stored labels
  including the clean-failing ones (CV, FI, MU, HN...) -- not comparable to the 25-country test split numbers.

## 7. head_vocab_projection (results/head_vocab_projection/{flags,brands,celebrities}/rows.jsonl)

Rows: flags 6,048 = 84 items x 4 questions x (common10 + router8; 21.5 is in BOTH sets), brands 6,894, celebrities 8,736.
21/84 flags items have an entity-token collision (summary.json `collisions.entity`); I report ranks with those excluded.
Chance: summary says 78.5 (flags) / 111.5 / 73.0, but PAPER_CLAIM_AUDIT Z3 says the best-of-two null is ~52 / ~74 / ~49 --
summary.json still carries the old chance numbers; any table built from summary.json must swap them.

### 7.1 Per-head (flags, collision-excluded entity rank mean | top-1 rate)
21.1 4.8|0.75, 21.5 10.4|0.51, 22.13 **23.1|0.08**, 22.15 7.5|0.33, 22.17 4.7|0.65, 22.19 5.4|0.56, 23.3 4.7|0.74, 23.4 **1.4|0.94**,
23.6 2.8|0.81, 23.17 **25.5|0.10**. Routers 19.21/19.27/20.17/20.18/21.0/21.25: 54-59 (= null), 21.4: 43.4.
- Cross-validation with P9 (section 3): the two heads with the weakest name write (22.13, 23.17) are exactly the two with zero
  single-head effect and zero LOO cost. 23.4 is both the best name writer and the head whose removal hurts most. The name-rank
  projection predicts causal importance head-for-head on flags -- a nice convergent result nobody put side by side.
- Question invariance (top-1 token identical across the 4 questions): 23.4 0.90, 23.3 0.73, 21.1 0.61, 23.6 0.57, 22.17 0.54, 22.19
  0.48, but 21.5 0.01, 23.17 0.06, 22.15 0.13. 21.5's entity rank depends strongly on the question (capital 15.9 vs calling_code 3.5):
  21.5 is a mixed mover/router (it is in router8 too). queried-value z == other-value z for every mover (e.g. 23.4 1.55 vs 1.54) ->
  question-blind writes, confirming CLAUDE.md's "entity movers".
- Where the movers read: attention mass on image_BACKGROUND tokens exceeds that on object tokens for every mover (21.1 0.60 vs 0.19,
  23.4 0.59 vs 0.25, 23.3 0.46 vs 0.26), and the background group's write norm is larger than the object group's (e.g. 23.4 0.65 vs
  0.29 of the total write norm; group norms are not additive, so read as relative). By block 21 the entity is read largely from
  non-object image tokens (the `seq:after` leakage CLAUDE.md describes). This is consistent with route_ko_groups (section 8): object-key
  knockout alone leaves 94.4% transfer.
- Items the movers do NOT name (mean rank over the 6 strong movers x 4 q): PY 48.5, JP 35.8, NZ 16.4, KR 11.0, IN 9.8 (non-colliding).
  Paraguay is also the worst BASE for the language install and a weak currency source (49%) -- a candidate "weakly represented entity".
- Brands/celebrities: the best flags mover is NOT the best elsewhere. brands: 22.17 18.2, 23.6 20.4, 23.3 22.0 best; 23.4 32.8 (top1
  0.27); celebrities: 23.6 19.5, 22.17 19.8; 23.4 36.1 (top1 0.06, ~null 49). 22.13/23.17 are worst on every entity (41-52 brands,
  31-43 celebrities). The "mover" identity is partly entity-specific; 22.17 and 23.6 are the most general.

## 8. Route / key knockouts (E5 results/route_knockout/flags, P27 results/tier3/route_ko_groups)

### 8.1 Naming trap: "movers" in these arms means BLOCKS 21-23, ALL 28 heads, not the 10 mover heads
scripts/run_tier3.sh:322-324 defines `obj_movers=readout:21-23@object`, `movers_noq=readout:21-23+question:0-27`;
methods/route_knockout.py:160 `EdgeKnockout` removes edges "in `blocks`, all heads". So P27's "every mover key knocked out" (PAPER_CLAIM_AUDIT
1e(iii), PAPER_TODO "all mover keys 45.1%") is really: every head of blocks 21-23 at the readout query loses the image (84 heads), PLUS
question->image cut in all 28 blocks. The 45.1% residual therefore cannot be attributed to "routes other than the 10 movers"; it is a
residual after a much larger cut. The audit's wording must change.

### 8.2 Two redundant routes, and their cut is superadditive (missed)
Eligible-row transfer under +img_patch (E5 n=472 from 128 pairs; P27 n=233 from 64 pairs, different pair sample):
| cut | transfer |
|---|---|
| none (img_patch @16) | 98.5 (E5) / 99.6 (P27) |
| readout->image, blocks 21-23 only | 93.2 (E5) |
| readout->image, ALL blocks 0-27 | **86.4** (E5) |
| question->image, all blocks | 95.3 (E5) |
| readout->object 21-23 (8 of 144 image tokens) | 99.1 (P27) |
| readout->background 21-23 (136 tokens) | 97.4 (P27) |
| readout->object 21-23 + question->image all | 94.4 (P27) |
| readout->background 21-23 + question->image all | 90.6 (P27) |
| readout->image 21-23 + question->image all | **45.1** (P27) |
Each route alone costs 1-7 pt (and the DIRECT readout->image route at every block costs only 12 pt), but cutting both costs ~54 pt:
the image->question-tokens->readout (text-mediated) route and the direct readout->image route are mutually redundant. Neither
object nor background keys alone are necessary (99.1 / 97.4). This sharpens "movers are the dominant conduit": the answer position
does not even need direct image access if question tokens have it. Missing arm: P27 should have run `readout:21-23` alone and
`question:0-27` alone on the SAME 64 pairs (they exist only in E5 on 128 other pairs) -- the superadditivity is cross-run.
- E5 qpatch@L + ko:readout_all (question-token residuals set to source at layer L, readout blind to the image): 0.4 (L4), 1.5 (8),
  3.6 (12), 4.0 (16), 4.4 (18), **17.8 (20), 83.9 (22)**, 1.5 (24). The text-mediated route loads the entity into question tokens in
  blocks 20-21 (patching earlier is overwritten by re-reading the base image) and is read off them by the readout in blocks 22-23
  (patching at 24 is too late). The text route uses the same 21-23 window as the movers: a hypothesis to test is that the SAME mover
  heads also act at question positions (install common10 at question columns only).
- ko:text_all (text -> image everywhere): 1.3% transfer, 1.7% base, 97% other -- the model is blinded; good sanity arm.
- Self-checks: knockout with no keys == clean exactly (0.00e+00); A@V reconstructs o_proj input to 1.67e-03..1.72e-03 relative
  in every arm (tolerance not printed; the bf16 floor ~1e-3, so fine).
- Without the image patch, the cuts alone already push 6-9% of rows to "other" (question_all 6.6%, readout_all 7.2%,
  movers_noq 56.7% other / 41.2% base kept): the 45.1% transfer arm sits on a base that is itself broken half the time; normLD
  0.59 is the fairer number.

## 9. P11 decode_calling_code_k10 (results/tier3/decode_calling_code_k10/summary.json, rows.jsonl)
n = 64 rows only (config: patch_layer 21, positions full_image, blocks 21-23, max_new_tokens 12). Full-match to source:
| arm | first tok | full | base full |
|---|---|---|---|
| clean | 26.6 (digit collisions; distinct-gold first 0.0) | 0.0 | 92.2 |
| image_patch @21 | 100 | 90.6 | 0.0 |
| all_downstream_continuous | 100 | 90.6 | 0 |
| sufficiency top10 prefill / continuous | 100 / 100 | **6.2 / 95.3** | 23.4 / 0 |
| sufficiency common10 ("custom10") prefill / continuous | 100 / 100 | 6.2 / **96.9** | 25.0 / 0 |
| necessity top10 prefill / continuous | 26.6 / 26.6 | 26.6 / 0.0 | 7.8 / **90.6** |
| random10 sufficiency cont. | 28.1 | 1.6 | 85.9 |
| random10 necessity cont. | 92.2 | 81.2 | 3.1 |
- PAPER_TODO "Prefill 6.2% -> continuous 95.3%" confirmed (top10); common10 gives 96.9%.
- Both head installs EXCEED the image patch they are meant to be a subset of (95.3/96.9 vs 90.6) -- same as the CV-capital case in
  R10. The image patch at layer 21 is not a ceiling for a continuous every-step head replay (the replay carries the donor's own
  decode-time states, which the image patch must regenerate). Do not call full_image "the ceiling" in the paper.
- NECESSITY is complete here: restoring the 10 heads at every step under the layer-21 image patch returns 90.6% of rows to the
  base answer (random10 restore: 3.1%). Contrast E5/P27 (image patch at layer 16): there, cutting blocks 21-23's image access
  leaves 93% transfer because question tokens re-read the patched image in blocks 20-21 (section 8.2). Reconciliation the docs do not
  state: **necessity of the movers depends on where the entity is injected** -- inject at 21 (after the text route has loaded the
  base entity into question tokens) and the movers are necessary and sufficient; inject at 16 and a parallel text-mediated route
  exists. This is a cheap, publishable clarification (one ceiling-sweep-style curve: necessity vs patch layer 14..22).
- The `necessity_*_prefill` full_match 26.6% equals the first-token collision rate exactly: restoring at prefill only reverts the
  first token, and on rows whose base and source share the first digit the image route then completes the SOURCE code.

## 10. Other mover-related outputs (brief)
- results/cpu_followups/REPORT.md G1 entity-swap index: head_install median 0.96 (range 0.64-1.64). The >1 values are all CURRENCY
  (1.30-1.64): non-target answers move to the source MORE than the currency cause row does -- direct numeric evidence that currency's
  cause is depressed by the label/knowledge problem (section 1.3), not by a weaker install. A8 error geography: head_install
  "neither" answers land in the source's subregion 13.2% (null 5.6%, z=6.6) AND the base's subregion 18.0% (null 6.0%, z=10.2) --
  the errors are blends; CV->Sao Tome/Guinea-Bissau (section 1.4) is the largest single cluster.
- A7 head_cross CIs: seed0 vs seed1 flag 81.2 vs 81.2, both 65.1 vs 65.2, question 83.2 vs 78.8 (diff 4.4 pt ~ 1 CI), self 93.0 vs
  91.8. Replication holds.
- results/head_followups/flags/*/token_knockout: config `limit: 4` -> n = 4 rows per arm. Per-head top-k key-token knockout: full
  match unchanged in every arm, logprob drop <= 0.025 single, 0.22 for joint top-8 (language). CLAIM_CANDIDATES Z12 already flags
  n=4; nothing here supports any claim either way.
- results/head_swap_vade/flags_sub7 (7-dim language-centroid subspace of common10): read-back exact; "45 hook calls ran past the
  donor's recorded steps". head_cross_n16_sub7 shows zero transfer in every cell.

## 11. Verdicts on doc claims touching movers
| claim (where) | verdict from raw rows |
|---|---|
| common10 carries ~95% of full-image effect, 95.5/98.0/72.1 vs 97.1/97.3/84.4 (AUDIT 1b, AHE R10) | Numbers exact. Language absent because the run was KILLED (KeyboardInterrupt at 9888/14052), not by design. Currency gap is mostly label/knowledge (clean currency 82.6%; CV/FI/MU/HN fail clean). Per item non-uniform: CV source 29-56%; for CV capital heads > full_image. Use P3 for 4 attributes. |
| Held-out selection reproduces common10; transfer 72-98%, random 0-2% (PAPER_TODO P3) | Confirmed: consensus file == COMMON10 byte for byte. Language 93.8% is 97.9% excluding AR (label Guarani vs model Spanish); remaining misses are Twi/Chichewa/Creole on "a language spoken" templates v3/v6. Random 2.2% on language is the AR/PY Spanish label artefact. |
| Zeroing movers -51 vs <=1.3 random (AUDIT 1e, PAPER_TODO P2) | Confirmed (88.7 -> 38.1; random -1.3..+0.9). But vrh_ablation's clean baseline is corrupted (~half of clean errors are garbled spellings / 'addCriterion'), batch-dependent; absolute numbers carry ~5 pt env noise (P2 vs X11 clean currency 82.7 vs 77.4). |
| Mean-ablation arm needed (AUDIT 1e(i)) -> X11 | Done: mean is worse overall (26.8) but it injects a specific "average flag" entity (Arabic 66/75 language errors; African calling codes; capital refusals). Neither zero nor mean is neutral; a resample (other-country) ablation is the missing arm. |
| Language keeps 75.6% after zeroing -> backup route (AUDIT 1e(ii)) | Mostly a shared-label effect: 98.6% kept for labels shared by >=5 countries, 66.7% for unique labels. State it on unique-label items. |
| 45.1% transfer with every mover key knocked out + question route cut (AUDIT 1e(iii), PAPER_TODO P27) | Mislabelled: the knockout is ALL heads of blocks 21-23 (route_knockout.py:160), not the 10 movers. Also the two cuts are superadditive (each alone 93-95%). |
| Movers are question-blind entity movers (CLAUDE.md, AHE) | Confirmed: queried-value z == other-value z per head; head_cross shift -16pp -> -1.1 (hold0) / +0.4 (step0), entirely calling_code alignment. PAPER_TODO's open "settle P5 caveat" is already answered by existing files. |
| P9: is it superadditive? (PAPER_TODO open) | YES: all10 = 3.3x (image) / 3.9x (text) the sum of singles; every pair interaction >= 0; no single head transfers (<=0.8%). 22.13 and 23.17 contribute nothing. |
| Text-named entities use the same movers (story) | Strong support: same head ranking in image and text conditions (23.4 > 22.19 ~ 21.1), image_movers 88.1 vs 85.3. |
| Each mover writes the name, rank 1.4-9.6 of 156 (AUDIT 3b) | Collision-excluded: 1.4-10.4 for 8 heads; 22.13 23.1, 23.17 25.5. summary.json still states chance 78.5 (should be ~52). |
| Prefill 6.2% -> continuous 95.3% calling_code (PAPER_TODO P11) | Confirmed (n=64); common10 96.9%; both exceed image_patch 90.6%; continuous restore of the 10 heads gives full NECESSITY (90.6% back to base) for an image patch at layer 21. |

## 12. Follow-up ideas (ranked)
1. Necessity-vs-injection-layer curve: restore common10 under image patches at layers 14,16,18,20,21,22 (head_trace phase-2 / decode
   necessity, continuous). Predicts the movers go from redundant (L16, text route alive) to necessary (L21). Reconciles P11 with E5/P27.
2. Same-pairs route factorial for P27: readout:21-23 alone, question:0-27 alone, both, plus a version restricted to the 10 mover heads
   only (needs a head-restricted EdgeKnockout) -- turns "dominant conduit" into a clean 2x2 with an interaction term.
3. Install common10 at QUESTION columns only (E5 qpatch shows the text route loads at blocks 20-22): do the same heads carry the
   entity into the question tokens?
4. Resample ablation (replace mover outputs with a random OTHER country's values) as the necessity baseline; report language on
   unique-label items.
5. Rerun vrh_ablation clean at batch 1 or length-sorted batches; fix the left-pad/eager corruption before quoting absolute recall.
6. Report common8 (drop 22.13, 23.17) and a P9-style dose curve (k=2..10 by LOO order) for the paper's conjunction figure.
7. Cape Verde / Paraguay case study: why do the movers carry "Lusophone island" but not "Cape Verde"? Compare donor name-rank, attention
   to flag tokens, and whether full_image also fails (it does for capital).
8. Fix VADE label artefacts flagged here (AR language Guarani; ZMK/ZMW; language templates v3/v6 "spoken" vs single official label)
   or use own-answer golds for flags language/currency as for brands.
