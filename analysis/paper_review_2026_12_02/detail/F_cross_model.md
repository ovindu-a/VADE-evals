# F: Cross-model and other-entity audit (raw outputs)

All numbers recomputed from raw JSON/JSONL with python3 (scripts in scratchpad: curves.py, rules.py).
Stage-1 ceilings = 32 rows (1 row = 3.1 pts); stage-2/3 = 64 rows (1 row = 1.6 pts).

## 1. Idefics3: the read is TWO-STAGE (blocks 16-19 and block 24), not "distributed over 16-24"

Source: results/image_head_pipeline_Idefics3-8B-Llama3/flags/*/ceiling_{full_image,last_token}.json (n_cause=32).
Layer L = residual entering block L. Image-swap cause (%) and last-token 1-base_kept (%):

| attr | img L16 | L17 | L18 | L19 | L20..L24 | L25 | last-tok L16 | L17..19 | L20..L24 | L25 |
|---|---|---|---|---|---|---|---|---|---|---|
| language | 88 | 41 | 34 | 31 | 19,19,19,19,19 | 3 | 16 | 28,28,34 | 47,47,47,50,50 | 94 |
| capital | 88 | 56 | 28 | 31 | 9,9,9,9,9 | 3 | 28 | 28,34,38 | 59,56,59,59,66 | 100 |
| currency | 94 | 59 | 34 | 25 | 16,16,12,12,12 | 0 | 12 | 25,28,34 | 50,50,47,47,50 | 88 |
| calling_code | 97 | 69 | 47 | 28 | 3,3,3,0,0 | 0 | 31 | 47,78,84 | 100 x5 | 100 |
| brands/hq_country (text) | 78 | 50 | 41 | 31 | 28,25,19,19,19 | 9 | 16 | 25,38,41 | 44,47,50,53,56 | 88 |

- Both curves are FLAT across L20-L24 (identical row counts on the same 32 rows) and then step at block 24.
  Blocks 20-23 do essentially nothing at either position; the transfer happens in blocks 16-19 (first wave)
  and block 24 (second wave). calling_code finishes in wave 1 (last-token 100% at L20); language/capital/
  currency split ~50/50 between the waves.
- This is visible head-wise: phase-3 top-8 heads come only from blocks 16, 24, 22 (22.20), 19 (and 17 once):
  language {16:4,24:3,22:1}; capital {24:3,16:3,22:1,19:1}; currency {24:3,16:3,17:1,22:1}; calling {16:3,24:2,19:2,22:1}.
- Per-block DLA mass (windows_patch16.json per_block_mass.delta_dla) inside the window: block 24 = 3.54 (lang),
  3.24 (cap), 2.11 (cur), 0.61 (cc), 2.13 (brands) vs block 16 = 0.92/0.89/0.37/0.24/0.30 and blocks 20-23 <= 0.25.
- So "distributed" is wrong in a specific way: it is SPARSE IN HEADS, BIMODAL IN DEPTH.
  Phase-3 sufficiency (head_trace_patch16_blocks16-24.json): top-16 heads reach 76.6/78.1 (lang, 98% of window ceiling),
  73.4/79.7 (cap, 92%), 64.1/64.1 (cur, 100%), 85.9/90.6 (cc, 95%). Random-8: 4.7/1.6/0.0/0.0.
  16 of 288 heads (5.6%) carry ~all of what the window carries. Qwen's top-8 reaches ~90%; Idefics3 needs ~16.
  k=8 -> 16 jump is large (lang 31->77, cap 28->73): k between 8 and 16 never measured.
- Shuffled-donor (phase4) at top-16: donor 79.7 (lang), 65.6 (cap), 59.4 (cur), 89.1 (cc) vs own <=11%
  -> the top-16 carries the specific source entity, not generic disruption.

### Why no <=3-block window works on Idefics3 (stage-2 artefact, not diffuseness)
Stage 2 (head_window_sweep) only tries contiguous windows of <=3 blocks plus one extra window. A two-site
mechanism {16-19} + {24} cannot be found by any contiguous <=3-block window. Single-block 24 install = 1.6-4.7%
first-token, block 16 alone = 3-6.5%, 16-18 = 4.7-20%. The tested big windows: 16-19 for calling_code = 81.2%
(= 16-21, = the 16-24 head_trace ceiling 90.6 minus little). For language/capital/currency the 16-19 window and the
union {16-19,24} or {16,24} were NEVER run. That is the decisive missing arm.

Doc error: PAPER_TODO.md §0 says "no window of <=3 blocks exceeds 4.7%". Raw: calling_code 16-18 = 20.3% first
(16-17 = 18.8%), language 16-17 = 11.3%, currency 16-18 = 9.4%, brands 23-25 = 12.3%. Only capital stays <=4.7%.

## 2. Were the hand-picked Idefics3 windows defensible? What would a rule pick?

Logs: logs/paper/x3_pipeline_flags_20261019_094831.log, x3_stage1_flags_20261019_105952.log, x3_pipeline_flags_override_*.log.
- The original automatic runs picked patch_layer = 4 (capital), 9 (language), 14 (calling_code). All three misfires come
  from ONE- to THREE-row dips in the 32-row image plateau, e.g. capital image curve L4 93.8 -> L5 87.5 -> L6 90.6 -> L7 93.8:
  the 0.95*max threshold (0.92) is crossed at L5 by 2 rows. The patch-4 run (results/..._patchfrac095/flags/capital) spent a
  69-window stage-2 sweep over blocks 4-26 with every single window <= 3.1% first-token.
- The override fixed only patch_layer=16. Given patch 16, the stage-1 rule's OWN handoff is 16-24 for language/capital/brands
  (read_end 25), 16-19 for calling_code (read_end 20), 16-29 for currency (read_end 30, because the last-token curve creeps
  88->100 over L25-L31). So "16-24" is rule-derived for 3/5 and imposed on calling_code (rule says 16-19) and currency (rule 16-29).
- Robust alternatives, recomputed on every pipeline.json in results/image_head_pipeline*/ (rules.py):
  * argmax single-layer drop of the image curve -> block 16 for ALL five Idefics3 curves (drops 0.28-0.47), with the second
    drop at block 24 for currency/language (0.12/0.16) and 17/19 for the rest. Same rule gives 27 for Qwen-3B flags
    language/calling/brands/celebs and 31 for 3B capital/currency (= the known 3B two-step), 22 for InternVL (window 21-23/22-23).
  * median-of-3 smoothed plateau at 0.9*max -> 16 for capital/currency/calling_code, 15 for language, 13 for brands.
  * argmax last-token rise -> block 24 for language/capital/currency/brands, 17 for calling_code.
  A "largest drop" rule plus "second-largest last-token rise" recovers the two-wave structure {16, 24} without hand-picking.
- Is it 32-row noise? The plateau L20-L24 (5 identical values on the same 32 rows) and the step at L24->L25 recur in all
  four flags attributes AND brands, so the two-wave shape is not noise. What IS noise-sensitive is only the
  "last layer of the top plateau" rule. n=128 stage-1 is still worth running but it will not change the shape.
- Context: Qwen-7B flags (logs/Qwen2.5-VL-7B-Instruct/flags/ndm/*/..._full_image_mlp_hidden_pruned/ceiling_sweep_layers0-...-28.json)
  is clean: image 100% through L21 (capital L20 97), then 50-88 at L22, 16-31 at L23, 0 at L24; base accuracy on cause rows
  0.91-1.00. Idefics3's image plateau is only 88-100 and base accuracy on cause rows is 0.75 (capital), 0.78 (cc), 0.84
  (lang, cur), 0.81 (brands) -> 16-25% of rows are wrong before any intervention ("other" 12-22% at L0 in the last-token curve).
  That is a recognition-quality difference, and it inflates noise on every Idefics3 rate.

## 3. Tokenizer check that corroborates the multi-token story
Idefics3 (Llama-3 tokenizer, digits in <=3-digit chunks) calling_code last-token residual swap: cause 94% at L20-24 and
100% from L25 (other 0-6%). Qwen-7B (one token per digit): cause 6% at every layer while 1-base_kept is 78%.
Same intervention, same attribute; only the tokenization differs. This is a free cross-model confirmation of CLAUDE.md's
"last_token cannot steer past the first answer token" artefact and worth one sentence in the paper.

## 4. Qwen-7B other entities: why years and category attributes do not "move with the movers"

Source: results/image_head_pipeline/{brands,animals,celebrities}/*/ceiling_*_text.json (n=32), windows_*_text.json (n=64).
Three distinct regimes, visible only in the raw curves:

(a) DIRECT late handoff (like flags): brands/hq_country, celebrities/nationality, celebrities/native_language.
    Image plateau to L19-21, image drop and last-token rise both at blocks 21-22 (argmax drop = 22; argmax rise = 22).
    Best <=3-block windows 21-23: 86/87/92% first-token. These are the attributes the paper's story fits.

(b) EARLY EXIT from the image, LATE read at the last token: animals (all 5) and celebrities/occupation.
    Image-swap cause collapses at blocks 9-15 while the last-token swap does not move until 20-24:
    - body_covering: image L9 97 -> L10 62 -> L15 25 -> L16 6; last-token 0-3% through L20, 50 at L22, 94 at L24.
    - taxonomic_class: image L12 97 -> L13 72 -> L15 31 -> L16 12; last-token 3 at L20, 97 at L24.
    - occupation: image L13 84 -> L14 50 -> L15 19 -> L16 12; last-token 1-bk only 34% at L24-27 (cause 12-16%).
    Over blocks ~16-20 NEITHER the image positions nor the last token carries the source attribute (both <=16%).
    The information must sit at intermediate TEXT positions (question/prompt tokens after the image block) — a
    two-hop image -> text-span -> answer route. Consistent with: top-8 head install is tiny for these
    (body_covering 3.1%, taxonomic 7.8%, occupation 4.7%, primary_habitat 12.5%) while whole-block windows 22-24 still
    reach 44-91% (the last token reads the intermediate span in 21-24, through many heads).
    The pipeline's automatic patch_layer for these (8, 9, 12) is NOT noise: it is where the image stops mattering.
    This is unreported and is the cleanest explanation of "category attributes don't move with the movers":
    the movers read the image, but for visually-categorical attributes the answer-relevant info has already left the image.
    Cheapest test: ceiling_sweep --positions_list with seq:after / tok:-K windows covering the question span, animals
    + occupation, layers 10-24, residual only (forwards, no training).

(c) YEARS are not measurable by the last-token pipeline at all: brands/founded_year, celebrities/birth_year.
    Last-token swap cause = 0% at every layer, 1-base_kept constant (44% / 25%) = exactly the unhooked wrong-base rate,
    other = 44% / 25% at every layer. founded_year windows json: n_first = 0 (golds share their first tokens:
    'Ġ','1','9' etc.), so every stage-2/3 first-token number is 0/0 and the summary's "0.0%" rows are undefined, not zero.
    Image swap: founded_year 94% at L0 but other rises to 72-88% at L15-L21 (the swap destroys rather than transfers);
    birth_year other 75-81% at L15-L21. Unhooked base accuracy on cause rows: founded_year 56%, birth_year 75%,
    industry 72% (vs 91-100% for the direct-handoff attributes). Years are a tokenization + recognition problem,
    not evidence against the movers. Report them as "not measurable at the last token" rather than as failures.
    brands/industry: never reached stage 2 (patch 9, read_end 27, handoff 9-26): image curve declines L12-L16
    (78 -> 28) like regime (b), last-token rises 22-24 (28 -> 75).

## 5. A measured predictor of which attributes the movers carry (replaces the post-hoc 3-group taxonomy)

PAPER_CLAIM_AUDIT 4b correctly says the "entity fact vs category" split was written after the fact. The stage-1 image curve
gives a pre-registered predictor: the block where the full-image residual swap collapses (argmax single-layer drop,
results/image_head_pipeline/*/*/pipeline.json, n=32) vs the common10 install cause (results/paper/x2_swap_*/scores,
results/tier3/head_swap_animals/scores; VADE score.py, n = 171-1776 cause rows):

| attribute | image-exit block | common10 cause | full_image arm cause (patch L) |
|---|---|---|---|
| brands/hq_country | 22 | 96.0 | 99.4 (L21) |
| celebs/native_language | 22 | 91.3 | 99.8 (L21) |
| celebs/nationality | 22 | 89.1 | 96.4 (L21) |
| animals/native_continent | 21 (2nd drop 15) | 49.6 | 90.9 (L10) |
| brands/industry | 14 (drops 14,15,21 equal) | 13.6 (clean 5.7) | 38.9 (L21) |
| brands/founded_year | 14 | 11.7 | 43.9 (L21) |
| celebs/birth_year | 13 | 8.3 | 31.8 (L21) |
| animals/reproduction | 9 | 6.9 | 27.4 (L10) |
| animals/primary_habitat | 15 | 6.1 | 90.2 (L10) |
| animals/body_covering | 9 | 4.3 | 61.7 (L10) |
| animals/taxonomic_class | 14 | 1.4 | 96.0 (L10) |
| celebs/occupation | 13 | 0.4 | 5.5 (L21) |
(flags on Qwen-7B: exit 22 for all four; common10 ~90%.)

Every attribute whose image curve collapses at block 21-22 moves 50-96%; every attribute collapsing at <=15 moves <=14%,
INCLUDING the years. native_continent, the only two-wave curve, sits in between. This is a cleaner claim than
"name-like / numeric / appearance-readable": the movers carry what is still at the image positions when they read
(blocks 21-23); attributes resolved earlier have already left the image (regime 4b). Caveat: for years the
post-L15 image swap mostly produces "other" (72-88%), i.e. partial exit rather than clean exit.
Also: the full_image reference arm at L21 is itself below 45% for industry/years/occupation, and P14's L10 reference is 27.4%
(reproduction) / 61.7% (body_covering) because those curves exit at block 9 (run_tier3.sh p14 sets --patch_layer 10 and uses
UNPRUNED tuples: --tuples_dir .../animals/tuples).

## 6. X2r: the per-donor-question gating split (computed from results/paper/x2r_cross_*/*.jsonl)

Cells: flag = donor image, same question; both = donor image AND donor asked a different question q2.
common10, matched, own golds, rows labelled "excluded" removed. source_q1 rate by donor question q2:

| entity | q1 | q2 (donor asked) | n incl | source_q1 | base_q1 |
|---|---|---|---|---|---|
| brands | hq_country | hq_country (flag) | 224 | 62% | 34% |
| brands | hq_country | founded_year | 111 | 41% | 54% |
| brands | hq_country | industry | 144 | 25% | 70% |
| celebs | nationality | nationality (flag) | 86 | 67% | 21% |
| celebs | nationality | native_language | 70 | 56% | 31% |
| celebs | nationality | birth_year | 43 | 40% | 56% |
| celebs | nationality | occupation | 80 | 15% | 76% |
| celebs | native_language | native_language (flag) | 92 | 47% | 45% |
| celebs | native_language | nationality | 70 | 47% | 49% |
| celebs | native_language | birth_year | 52 | 38% | 60% |
| celebs | native_language | occupation | 86 | 14% | 81% |

top8 instead of common10: same ordering, lower (brands industry-donor 4%, celebs occupation-donor 6-12%).
- The movers' payload is GATED by the donor's question: a donor asked the category question (occupation/industry) yields
  14-25% transfer vs 47-67% same-question and 47-56% for the sister geographic question. Years in between (38-41%).
- This contradicts "question-blind entity movers" (flags R8/R9: queried-value z == other-value z) outside flags, and lines up
  with section 5: when asked a category question the model routes through the early (image-exit) path and the late movers
  carry less identity. Never reported per donor question.
- Exclusion is heavy and q2-dependent: brands both-cell 253/508 excluded, celebs 367/768; year-donor rows lose 57-66%
  (85/128, 76/128, 145/256). Different q2 arms therefore score different row subsets; restricting to rows valid for ALL q2
  would make the comparison paired.
- step0 vs matched: nearly identical (e.g. brands flag 55% vs 62%, celebs both 32% vs 33%) -> donors re-run on the
  generated prefix add little beyond step 0, as expected for first-token-dominated answers.
- x2 (label golds) vs x2r (own golds): self cell 81% -> 97-99% base, confirming RUN_REPORT_PAPER §4's 81% was a scoring artefact
  (19% "other" in the self cell under label golds: lowercase labels / articles).

## 7. Severed tests (MLP lookup) on Idefics3 and on Qwen brands/celebrities

Source: results/x3_idefics3/severed/*/summary.json + rows.jsonl (n=128 per arm, own golds, divergence-point scoring);
results/paper/x2_severed_*/summary.json. Self-checks: read-back 0.0, identity bit-exact everywhere; liveness max logit
delta on Idefics3 is small for currency (1.87) and capital (3.5) vs 14.4 brands, 11.4 Qwen celebs.

Idefics3 (heads = each attribute's own top-8; spans MLP 23-31, attn 25-31), own_src_div / third_div:
| attr | heads | +mlp[23-31]@base | @mean | @other -> third | +attn[25-31]@base | attn@mean | attn@other |
|---|---|---|---|---|---|---|---|
| calling_code | 0.74 | 0.00 | 0.01 | 0.79 | 0.71 | 0.72 | 0.72 |
| currency | 0.47 | 0.00 | 0.02 | 0.63 | 0.75 | 0.78 | 0.75 |
| capital | 0.33 | 0.01 | 0.02 | 0.14 | 0.47 | 0.64 | 0.59 |
| language | 0.41 | 0.04 | 0.14 | 0.27 | 0.46 | 0.78 | 0.66 |
| brands/hq_country | 0.17 | 0.08 | 0.36 | 0.18 | 0.21 | 0.44 | 0.37 |

- MLP necessity replicates (freeze@base -> 0-8%). Third-country OVERWRITE replicates only for calling_code (79%) and currency (63%);
  capital 14%, language 27%, brands 18%. PAPER_TODO §0 ("@other writes that other country's value (63-79%)") overstates;
  PAPER_FLOWS's "only for currency and calling code" is the correct reading.
- NEW: freezing LATE ATTENTION (25-31) at mean/other INCREASES transfer on Idefics3: language 0.41 -> 0.78, capital 0.33 -> 0.64,
  currency 0.47 -> 0.78, brands 0.17 -> 0.44. On Qwen flags "freezing attention 24-27 barely matters". So on Idefics3, late
  attention at the answer column actively re-reads base-entity evidence and fights the install (consistent with the wave-2 read
  at block 24 and with base info persisting in text positions). This is the most direct evidence of a qualitatively different
  (multi-hop / redundant) read on Llama, and it means the 8-head install number (17-74%) understates what the heads carry.
  Qwen brands/celebs show only a small version (industry 0.04 -> 0.18, founded_year 0.23 -> 0.30, birth_year 0.08 -> 0.16 at attn@mean).
- Qwen category/year severed (x2_severed): occupation heads 0.01 (nothing to sever), birth_year heads 0.08 but MLP22-27@other ->
  third 0.98 and founded_year third 0.97: the late MLPs WRITE years when given a third entity's state even though the movers
  barely transfer years. So years ARE looked up in late MLPs from entity state; the bottleneck for years is transport, not lookup.
  (industry third 0.42, occupation third 0.34: weaker lookup for categories.)

### Item-level failures on Idefics3 (rows.jsonl, clean arm)
Only 22-25 distinct base countries per 128 rows. Bases wrong in EVERY clean row: AO (Angola -> Kinshasa / ZMK / French: read as DRC or
Zambia), BY (Belarus -> Kiev / UAH / Ukrainian / 380: read as Ukraine), CV (Cape Verde -> Dili, ANG, Dutch, 599), HN (Honduras ->
Mexico City / MXN / 503, plus refusals "not visible in the image, as it only shows a flag"), MU, PY (calling), ZM, CM.
These are systematic flag-confusions, not noise: 3-5 of ~24 bases account for most of the 16-28% wrong-base rate. Sources never
transferred by the top-8 (>=3 rows): capital TH, GT, ZM, PY; currency SE, CV, MA, ZM, PY; language MU, MA.
Brands on Idefics3: clean answers are 40% "the United States" (51/128), including for YANDEX, TOGG, DEUTSCHE_WELLE, SONY_GROUP
(a US prior); 13 of 34 sources are never transferred. Alias misses ("the USA", "the UK", "Round Rock, Texas") are only 5/128, so
brands' weakness is recognition + prior, not mainly scoring.

## 8. Idefics3 routers (results/x3_idefics3/switch_*, attr_heads/flags_trace_owngolds_patch12_blocks12-17.json)

- Label golds are unusable on Idefics3's controlled prompts: switch_baselines has only 8/96 rows where both clean answers are
  correct (ROUTER GATE FAILED in logs/paper/x3_switch_gate_*). Own golds raise this to 68/96. The whole router result rests on
  8 countries x 12 (base, donor) attribute pairs = 68 eligible rows.
- Residual switch curves (own golds, donor_first, n=68): earlier_text 92-100% through L12, 68 at L13, 50 at L14-15, 12 at L16, 6 by L18.
  last_token: 3 through L12, 13 (L13), 25 (L14-15), 66 (L16), 71 flat L18-L26, then 81-100 over L27-L32.
  Same two-wave signature as the movers (blocks 12 and 15, then a late top-up at 26-31). The hand-picked 12-17 window is
  supported by the curve.
- Phase 2 (necessity) is NOT redundant: knocking out the top-4 routers (14.13, 15.27, 16.25, 17.5) drops first-token switch from
  91.8% to 42.6% (top-8: 46.7%, top-16: 50.8% -- non-monotone, noise at n=122); random-8 only to 82.8%.
  Phase 3 (sufficiency) is weak: top-4/8/16 install 15.6/23.0/23.8%, all 192 = 77.0%. So "routers are redundant (all 192 needed)"
  (RUN_REPORT_PAPER_BATCH2.md l.249) describes sufficiency only; necessity is concentrated in 4 heads. Worth stating both.

## 9. Head-overlap statistics are partly circular (results/x3_idefics3/head_overlap/OVERLAP.md)
The consensus "6 heads, p = 0.0005" is dominated by the four FLAGS traces, which share the same window, rows' images and phase-1
image patch; phase-1 ranks heads by ||dz W_O|| at the last token under the same image swap, so cross-attribute agreement on one
entity is expected by construction (random-head null is the wrong null). The only independent comparison is brands vs flags:
overlap 2/8 (16.9, 24.3), pool p = 0.017, block p = 0.011-0.017. Report that number, not 0.0005.

## 10. Sample sizes and item diversity
- Stage-1 curves: 32 rows (3.1-pt steps); stage 2-3: 64 rows; severed: 128; Idefics3 severed covers only 22-25 distinct base flags.
- VADE identity baselines (../VADE/models/Qwen2.5-VL-7B-Instruct/*/identity_baseline_summary.json): animals n=20 items, pass 80%;
  brands 38 / 100%; celebrities 25 / 100%; flags 25 / 100%. "Generality across entities" rests on 20-38 test items per entity.
- P14 (animals) used UNPRUNED tuples (run_tier3.sh p14: --tuples_dir .../animals/tuples) with 4/20 animals failing identity.
- No Idefics3 per-model accuracy sweep / pruned tuples exist locally under ../VADE/models/ (only Qwen2.5-VL-7B-Instruct); the pod's
  pruned tuples are not reproducible from this checkout.
- LLaVA X8-X10: no raw outputs anywhere locally (results/ has no x8/x9/x10; notebooks/x8_llava_window.py, x9, x10 contain code only).
  Every LLaVA number in PAPER_TODO is unverifiable from the repo.

## 11. Doc cross-checks (discrepancies)
1. PAPER_TODO §0, RUN_REPORT_PAPER_BATCH2 l.204, PAPER_CLAIM_AUDIT l.110: "no window of <=3 blocks exceeds 4.7%" -- true only for
   capital. calling_code 16-18 = 20.3% (16-17 18.8%), language 16-17 = 11.3%, currency 16-18 = 9.4%, brands 23-25 = 12.3%.
2. "Read distributed over blocks 16-24": two-wave (16-19 + 24) and sparse in heads (top-16 = 92-100% of the window ceiling).
3. PAPER_TODO §0 "@other writes that other country's value (63-79%)": only calling_code/currency; capital 14%, language 27%.
4. "Routers redundant": sufficiency yes, necessity no (top-4 knockout halves the switch).
5. "16-24 hand-picked": patch_layer 16 was hand-set; with it, the window rule itself returns 16-24 for language/capital/brands,
   16-19 for calling_code, 16-29 for currency. The uniform 16-24 override is what is hand-picked.
6. Head overlap p = 0.0005 is the circular within-flags number (section 9).
7. RUN_REPORT_PAPER §4 "self cell 81%" under label golds is a scoring artefact (97-99% with own golds, x2r).

## 12. Cheapest runs to make generality defensible (ordered by value/cost)
1. Idefics3 non-contiguous window installs (head_window_sweep --extra_windows; forwards only, one model load, n=64-128):
   {16-19}, {24}, {16-19,24}, {16,24}, {16-17,24} for all four flags attrs + brands. Prediction: {16-19,24} ~= 16-24 ceiling.
   Turns "distributed" into "two-stage, located" -- a positive cross-model claim. Already supported: head_window_sweep.parse_window takes '16.17.18.19.24' (dot-separated, non-contiguous),
   e.g. --extra_windows 16-19 24 16.17.18.19.24 16.24 16.17.24. No code change needed.
2. Idefics3 phase-3 at k = 10, 12, 14 (head_trace --ks) to get k90 (the 8 -> 16 jump hides it). Minutes.
3. Re-derive patch_layer by the argmax-drop rule (CPU only, already computable from the existing pipeline.json files; rules.py in
   scratchpad) and state it as the pre-registered rule: it reproduces 16 (Idefics3), 22/21 (InternVL), 27/31 (3B) without overrides.
   n=128 stage-1 on Idefics3 (2 attributes) to show the plateau-rule misfire was the 32-row dip, not the curve.
4. Text-position ceiling for regime (b) (P17): ceiling_sweep --positions_list 'seq:after' 'tok:-K' spans covering the question,
   animals body_covering/taxonomic + celebs occupation, residual, layers 8-24. Forwards only. Also answers 4c's
   redundant-visual-evidence alternative; note the existing full-image swap at L16 already keeps the base answer (body_covering
   base_kept 91%), which the "visual evidence at image positions" alternative cannot explain.
5. X2r paired re-score (CPU): restrict to rows valid under every q2 so the per-donor-question gating split is paired.
6. Idefics3 severed with attn[25-31]@mean ADDED to the install as a standard arm, and attn[24]/@mean alone: tests whether wave-2
   (block 24) re-reads base evidence from text positions.
7. Brands routers on Idefics3 (PAPER_TODO P1) need own golds; brands clean answers are 40% "the United States" so expect a US prior.

## 13. Ideas
- Two-wave handoffs appear in Idefics3 (16-19 / 24), Qwen-3B (27 / 31, already noted as "two-step") and in Idefics3 routers
  (12 / 15, then 26-31). Qwen-7B is the single-wave outlier. A cross-model claim of "a primary read plus a late top-up whose size
  varies by attribute" is better supported than "3-block window".
- Attribute-dependent wave split on Idefics3: calling_code completes in wave 1; language/capital/currency need wave 2. With the
  Llama tokenizer calling codes are single tokens; test whether wave-2 dependence tracks answer-token frequency/length.
- The image-exit block as a per-attribute scalar could be predicted from a linear probe at image positions (E1 style) at layer 9-15:
  if category attributes are linearly decodable from image tokens early and country-facts are not, that is the mechanism for
  regime (b).
- Years: the MLP @other arm writes a third entity's year at 97-98% (Qwen brands/celebs) while transport is ~10%: frame years as
  "lookup intact, transport early", not as a mover failure.
