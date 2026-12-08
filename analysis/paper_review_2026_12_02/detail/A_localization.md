# Audit A: image->text handoff localization (Qwen2.5-VL-7B + per-model pipeline)

Written incrementally. All numbers recomputed from raw JSON/log files with small python scripts (no model).
Note: ceiling_sweep JSONs store per-(site,layer) RATES only (n_cause=32 or 96), no per-row records; per-row info
only exists in the logs' printed lines and in swap_trace / head_trace outputs.

## 1. Ceiling curves, flags (logs/Qwen2.5-VL-7B-Instruct/flags/ndm/*)

Files: logs/Qwen2.5-VL-7B-Instruct/flags/ndm/<attr>/L1_0.0_..._{full_image,last_token,flag_ring1,ring_2,...}_mlp_hidden_pruned/ceiling_sweep_*.json
(n_cause=32 unless noted; full layer sweeps dated Sep 11 2026 18:49, i.e. BEFORE commit 1073f8c "Fix double-normalized source at layer == n_layers", Sep 13 18:42).

### 1a. Handoff crossover per attribute (residual, n=32)
| attr | full_image cause L21/L22/L23/L24 | last_token cause L22/L23/L24..27 | last_token base_kept L24 |
|---|---|---|---|
| language | 100 / 87.5 / 15.6 / 0 | 9.4 / 68.8 / 100 | 0.0 |
| capital | 96.9 / 56.2 / 15.6 / 0 | 6.2 / 28.1 / 68.8 (71.9 in the Sep-13 rerun) | 0.0 |
| currency | 100 / 87.5 / 31.2 / 0 | 0 / 18.8 / 75-78 | 3.1 |
| calling_code | 100 / 50.0 / 15.6 / 0 | 0 / 6.2 / 6.2 | 21.9 |
Verdict: the image curve collapses between L22 and L24 (i.e. blocks 21-23) for ALL four attributes, and the last-token curve
rises at L23-L24 -> "handoff in blocks ~21-23" HOLDS for flags on every attribute. Capital/calling_code full-image starts
dropping one layer earlier (L22 = 56%/50%) than language/currency (87.5%) -- attribute-dependent timing inside the window
that is never discussed. Calling_code last_token caps at 6.2% cause but base_kept falls 100->21.9% (L22->L24): it is the
documented multi-token "destroyed" pattern, not absence of information.

### 1b. Layer-28 residual values in the stored JSONs are from the PRE-FIX (double-norm) code
- currency last_token residual: L24-27 = 75.0/75.0/75.0/78.1, L28 = 46.9 (Sep-11 all-layer JSON) and again 46.9 in the
  Sep-13 21:43 rerun (ceiling_sweep_layers20-...-28.json) even though that run post-dates the fix commit by 3 h.
  In the same rerun blocks:4@28 = 78.1 and blocks:5@28 = 75.0, so a full residual swap at L28 reading 31pp LESS than a
  5-block sublayer span is impossible for correct code -> the pod evidently ran unfixed code (or the fix is incomplete).
- capital L28 65.6/68.8 vs L27 68.8/71.9; language L28 96.9 (Sep 11) and 90.6 (9-28 run) vs 100 at L24-27.
- Action: any table/figure that shows the last_token L28 point from these JSONs is stale; drop L28 or rerun.

### 1c. Run-to-run non-determinism of ~1 row (3.1pp) at n=32
Same 32 rows (seed 0), same cell, two runs: capital last_token residual L24-27 68.8 (Sep 11) vs 71.9 (Sep 13);
capital joint attn+mlp@L24 40.6 vs blocks:1@L24 43.8 (documented alias, should be identical); capital @L28 joint 0.0 vs
blocks:1 3.1; currency residual L25 75.0 vs 78.1. So single-row differences are within run noise; n=32 cells cannot
separate effects smaller than ~2 rows. (Likely batch-composition / bf16 SDPA nondeterminism.)

### 1d. Within-block attn x MLP SUPER-additivity at the last token (block 23 = layer 24) -- not reported
Last-token, single block 23 (site layer 24):
| attr | attn_output | mlp_output | attn+mlp joint (=blocks:1) | residual@24 |
|---|---|---|---|---|
| language | 9.4 | 0.0 | 75.0 | 100 |
| capital | 9.4 | 6.2 | 40.6 / 43.8 | 68.8-71.9 |
| currency | 3.1 | 0.0 | 31.2 / 28.1 | 75.0 |
| calling_code | 0.0 | 0.0 | 6.2 | 6.2 |
Swapping block 23's attention OR its MLP alone at the answer position does almost nothing; swapping both does 31-75%.
That is a conjunction INSIDE one block (MLP23 needs attention23's input, or each alone is overwritten by the other's
base-consistent write). It directly supports "movers (attn 21-23) feed MLP lookup (23-26)" and is a cheap, clean figure.
Also: language blocks:2 (blocks 22-23)@24 = 100%, blocks:2@25 (23-24) 96.9%, but blocks:2@26 (24-25) = 37.5%,
@27 = 28.1, @28 = 9.4 -- late blocks 24-25 alone still transfer 37.5% (answer written by late MLPs too). Capital
blocks:2@26 = 40.6, @27 = 37.5. Non-monotone in N: capital blocks:2@28 = 18.8 < blocks:3@28 = 59.4 < blocks:4@28 = 71.9.

### 1e. Image positions: sublayer/joint/blocks:N all ~0 at every layer; blocks:10/20 recover (tier3 ceiling_blockspan)
results/tier3/ceiling_blockspan/*.json: at full_image, blocks:1-5 at L10 read 0-21.9%, blocks:10@L10 = 78-97%,
blocks:20@L20 = 90.6-100%; blocks:10@L20 = 0-6.2%. Capital blocks:5@L10 = 21.9 / currency 12.5 / language 15.6 /
calling 15.6. CLAIM_CANDIDATES D1 predicted (b) "~0% cause" for swapping every LM write (blocks:L) -- the data say the
OPPOSITE: blocks:20@L20 = 90.6-100% and blocks:10@L10 = 78-97%. I.e. swapping all LM sublayer writes at image positions
(keeping the base layer-0 embedding) DOES transfer the entity. So the entity at image tokens is NOT just the encoder
output carried unchanged; the LM's own writes at image positions jointly carry it (redundantly over ~10 blocks, since
blocks:5 gives <=22%). Check that the paper text uses the measured result, not D1's "Expect".

### 1f. seq:before is NOT a null (known as P8) -- but three oddities
- results/tier3/seqbefore/{flags_capital,brands_hq_country,celebrities_nationality}_L0-1.json: cause = 15.6% (5/32) at
  L0 AND L1 in ALL THREE entities (base_kept 78.1 / 84.4 / 81.2). Identical 5/32 across three entities and two layers
  is a suspicious equality; plausible by chance but worth one rerun with n=128 / another seed.
- The CLAUDE.md text still states seq:before "MUST score 0%" and is "the only guaranteed NULL"; the 64-token seq:before
  set at L0 scores 15.6% on Qwen-7B flags. The canonical sanity check in CLAUDE.md is therefore wrong as written.
- Ring geometry (capital, ceiling_sweep_layers2-6-10-14-18-22_tier3.json): ring:0 40.6/40.6/31.2/28.1/21.9/9.4,
  ring:1 12.5->0, ring:2 9.4-12.5, ring:3 = 0.0 and ring:4 = 0.0 at EVERY layer, yet seq:before (64 tokens, mostly far
  from the object) = 15.6-18.8% at L10-21 (n=96). Rings 3-4 being exactly 0 while the distant raster prefix is 16%
  means the leak is not a smooth spatial falloff from the object: it favours tokens early in raster order. Candidate
  explanations (not tested): the ViT's window attention / 2x2 merger puts object info into specific windows; or
  attention-sink-like tokens at the start of the image carry a global summary. Follow-up: per-token single-position
  ceilings (idx:i) over the 64 seq:before tokens at L0 -- XS cost, would show whether 1-2 tokens carry all of it.
- seq:after (capital, n=96) = 8.3/6.2/8.3/8.3/6.2/6.2/1.0/0.0 at L10..23: LOWER than seq:before at every layer
  (15.6-18.8). Tokens that can attend to the object carry less than tokens that cannot -- an anomaly for any causal
  "background reads the object" story. Consistent with the encoder-side (bidirectional ViT) explanation only.

## 2. head_trace on flags (blocks 21-23, patch 21, n=64, test split)
Files: logs/Qwen2.5-VL-7B-Instruct/flags/ndm/<attr>/L1_0.0_..._full_image_attn_head_output_pruned/head_trace_patch21_blocks*.{json,log}

| attr | image patch cause | 1c final_vs_patched (coverage: missing 24-27) | KO top-4 / top-8 (restore-to-base) | SUF top-4 / top-8 / all-84 | SUF random-8 | shuffled-donor (ALL84) own/donor |
|---|---|---|---|---|---|---|
| language | 98.4 | 0.128 | 4.7 / 0.0 | 60.9 / 100.0 / 98.4 | 0.0 | 15.6 / 98.4 |
| capital | 96.9 | 0.137 | 7.8 / 0.0 | 35.9 / 70.3 / 76.6 | 1.6 | 6.2 / 79.7 |
| currency | 95.3 | 0.187 | 45.3 / 4.7 | 20.3 / 60.9 / 67.2 | 0.0 | 0.0 / 70.3 |
| calling_code | 92.2 | 0.079 | 57.8 / 28.1 | 1.6 / 6.2 / 6.2 | 0.0 | 3.1 / 14.1 |
Read-back (1c readback_worst_rel) = 0.0 and entry_residual_rel = 0.0 for all four: the patch/capture identity is exact.
Top-8 heads by delta_resid differ slightly by attribute but {23.4, 23.3, 21.1, 23.6, 22.19, 22.17, 21.5} appear in all four
top-10s; 22.13/22.15/23.17/23.11/23.2/23.7 rotate. Calling_code ranks 23.17 FIRST (others rank it 6th-11th).
Verdict on "~10 mover heads are sufficient": holds for language (top-8 = 100%), capital (70% abs, 92% of the 77% ceiling),
currency (61%, 91% of ceiling); FAILS for calling_code (6.2% even with all 84 heads) -- a last-token install cannot steer
a multi-token code, so calling_code says nothing either way about sufficiency. NB phase-3 'all 84' is a PARTIAL ceiling
here (blocks 24-27 untraced) yet language reaches 98.4 = image cause, so for language blocks 24-27 add nothing beyond
21-23, while for capital/currency 20-28pp of the image effect needs blocks outside 21-23 (or their downstream reads).

### 2a. Phase 1b "block-everything" was never reported and qualifies NECESSITY
Image patch at L21 + ALL heads of the window ZEROED at the last token (the code's own comment says this SHOULD fall to the
unhooked floor, "If it does not ... that would be the finding"):
| zeroed blocks | language | capital | currency | calling_code |
|---|---|---|---|---|
| 21 | 96.9 | 96.9 | 75.0 | 92.2 |
| 22 | 98.4 | 93.8 | 82.8 | 92.2 |
| 23 | 96.9 | 82.8 | 89.1 | 89.1 |
| 21-22 | 95.3 | 84.4 | 65.6 | 92.2 |
| 22-23 | 81.2 | 64.1 | 67.2 | 73.4 |
| **21-23** | **39.1** (bk 21.9) | **21.9** | **28.1** | **39.1** |
| 21-23 (train split) | 34.4 | 50.0 (n=64; an earlier 8-row smoke read 32.8) | 50.0 | 25.0 |
| 22-24 | 76.6 | 53.1 | 51.6 | 67.2 |
| 25-27 / 26-27 / 27 | 75.0 / 78.1 / 81.2 | - | - | - |
So with EVERY attention head in blocks 21-23 silenced at the answer position, 22-50% of the image swap still transfers.
Phase 2's "restore top-8 to base -> 0%" is therefore not clean necessity: restoring heads writes the BASE entity, which
out-competes the remaining source route; zeroing reveals a 22-50% bypass, which must run through blocks 24-27's
attention (patched image is still readable there) or through text tokens that read the image before L21. The language
base_kept of 21.9% under zeroing is the tell for the second route: with 21-23 silenced, something re-supplies the BASE
country -- the only base-carrying positions left are the post-image text tokens that attended the base image in blocks
<21. Follow-ups: (i) zero 21-27 (all downstream heads) -> must hit the floor if attention is the only route; (ii) zero
21-23 + EdgeKnockout of question->image edges in blocks <21 to kill the text-mediated base route; (iii) report 1b in
the paper next to phase 2. This is the most important unreported number in the family: it says the 21-23 window is
the DOMINANT but not the EXCLUSIVE read (~60-78% of the effect at test).
Language zeroing of late blocks 25-27 also costs 23pp (75.0%), unlike capital (24-26: 95.3%): another sign that the
"read" is not finished by block 23 for every attribute.

## 3. Position sets beyond the object (E11, n=96; logs/Qwen2.5-VL-7B-Instruct/<ent>/ndm/<attr>/*/ceiling_sweep_layers10-14-18-19-20-21-22-23*.json)
Residual cause by layer (10 14 18 19 20 21 22 23):
| set | flags/capital | brands/hq_country | celebrities/nationality |
|---|---|---|---|
| entity_only | 34.4 26.0 15.6 15.6 14.6 14.6 6.2 2.1 | 50.0 33.3 12.5 12.5 9.4 9.4 4.2 1.0 | 83.3 72.9 58.3 56.2 41.7 41.7 19.8 6.2 |
| ~entity_only | 34.4 39.6 67.7 **68.8 61.5** 59.4 15.6 1.0 | 34.4 53.1 61.5 **63.5 41.7** 45.8 12.5 2.1 | 18.8 26.0 43.8 **43.8 31.2** 35.4 20.8 7.3 |
| ~entity_ring1 | 13.5 16.7 24.0 22.9 20.8 19.8 4.2 1.0 | 25.0 38.5 50.0 **51.0 27.1** 33.3 7.3 2.1 | 11.5 14.6 21.9 20.8 11.5 11.5 12.5 6.2 |
| seq:before | 15.6 15.6 18.8 18.8 16.7 17.7 2.1 1.0 | 16.7 19.8 22.9 **24.0 6.2** 10.4 3.1 1.0 | 12.5 13.5 24.0 22.9 13.5 15.6 9.4 6.2 |
| seq:after | 8.3 6.2 8.3 8.3 6.2 6.2 1.0 0.0 | 12.5 9.4 4.2 5.2 4.2 4.2 2.1 1.0 | 6.2 8.3 9.4 9.4 8.3 8.3 6.2 4.2 |
| full_image | 100 100 100 100 100 97.9 65.6 18.8 | 100 100 99.0 99.0 87.5 88.5 40.6 2.1 | 97.9 97.9 99.0 97.9 92.7 92.7 53.1 10.4 |

NEW (not in README's E11 table, which shows only L10/18/21/23 and so hides it): a NOTCH at L20 (= after block 19) in
every partial-background set for all three entities: ~entity_only drops L19->L20 by 7.3 (flags), 21.8 (brands), 12.6pp
(celebs) and partly recovers at L21; brands ~entity_ring1 51.0->27.1 and seq:before 24.0->6.2. Full-image barely moves
(flags 100->100, brands 99->87.5). Block 19 is where routers start and where E-ATTRIBUTE_SWITCH places question
movement; something in block 19 rewrites background image positions (e.g. image tokens attending to each other / to the
object strongly at that block), so a background-only patch starts losing to the base object. Cheap follow-up:
blocks:1@20 and attn_output@20 at ~entity_only, and head_vocab/attention of block-19 heads at image queries.
Also brands full_image already falls to 87.5 at L20 (base_kept 10%), earlier than flags -- brands/hq_country is
read partly by block 19.

Superadditivity of partial patches (all n=32 unless noted): flags/capital ring:0 = 40.6 (L2), ring:1 = 12.5, sum 53 <
flag_ring1 (= ring:0|ring:1) 71.9; celebrities face halves left8 / right8 = 37.5 / 37.5 at L2 and 25.0 / 21.9 at L10,
vs whole face (entity_only, 16 tok, n=96) 83.3 at L10. Half a face carries 22-25%, the whole face 83%: strongly
superadditive, which is what the "partial patch = conflict, not share" caveat predicts. D3 verdict: per 8 tokens, faces
(22-25% at L10) are NOT more local than flags' 8-token entity_only (34.4% at L10) -- the 83% was token count + conflict.
(RUN_REPORT_TIER3 lists the halves but draws no D3 conclusion.)

## 4. Per-entity pipeline (results/image_head_pipeline/<ent>/<attr>/pipeline.json, windows_*.json, head_trace_*.json)
### 4a. Where the curves cross (first layer with image cause <50% of max / first layer with last-token >=50% of range)
| model/entity/attr | image<50% | last>=50% | chosen window | best <=3-block window (first-token suff.) |
|---|---|---|---|---|
| 7B flags (Sep-11 curves) | L22-23 | L23-24 | hand: 21-23 | (head_trace top-8: 6-100%) |
| 7B brands/hq_country | L22 | L23 | 19-23 | 21-23: 0.86 (img 0.96) |
| 7B celebrities/nationality | L23 | L23 | 19-24 | 21-23: 0.87 (img 0.94) |
| 7B celebrities/native_language | L23 | L23 | 19-23 | 21-23: 0.92 (img 1.00) |
| 7B celebrities/occupation | L15 | L22 | 22-24 | 22-24: 0.91 |
| 7B animals/body_covering | L13 | L23 | 9-25 (17 blk) | 22-24: 0.59 (img 0.95) |
| 7B animals/native_continent | L20 | L23 | 12-25 (14 blk) | 21-23: 0.78 (img 0.92) |
| 7B animals/primary_habitat | L15 | L23 | 9-23 (15 blk) | 22-24: 0.81 |
| 7B animals/reproduction | L10 | L21 | 8-23 (16 blk) | 22-24: 0.81 |
| 7B animals/taxonomic_class | L15 | L23 | 12-25 (14 blk) | 22-24: 0.44 (img 0.91) |
| 7B brands/founded_year | L15 | n/a | 9 (fallback) | 0 rows differ at first token: unmeasurable |
| InternVL flags (4 attrs) | L23 | L23 | 21-23 / 22-23 | 0.97-1.00 |
| InternVL brands/hq, celeb nat/lang | L22-23 | L23 | 19-24 / 19-23 / 12-25 | 21-23: 0.82 / 0.84 / 0.79 |
| 3B flags language/capital/currency/calling | L28 / L32 / L32 / L28 | same | 27-33 / 27-33 / 18-33 / 27 | 27-28 0.38 / 31-33 0.66 / 31-33 0.45 / 27-29 0.75 |
Verdicts:
- "Handoff at blocks 21-23" HOLDS on Qwen-7B for every entity/attribute in the sense that (i) the last-token curve
  crosses 50% at L21-24 in ALL 11 measured attributes (incl. animals & occupation) and (ii) the best <=3-block window is
  21-23 or 22-24 in all 10 rankable ones. It is NOT sufficient by itself for animals (best 3-block 0.44-0.81 vs image
  0.91-1.00): the pipeline then falls back to 14-17-block windows, so the animal "head traces" (blocks 8/9/12-25) are
  not localizations; their top-8s (e.g. body_covering 25.23 25.25 23.11 24.26 24.27 ...) include late consequence heads.
- Category attributes (body_covering, habitat, reproduction, taxonomic_class, occupation) leave the IMAGE at L10-15 but
  do not reach the LAST TOKEN until L21-23 (table above). For 7-12 layers neither a full image swap nor a last-token
  swap moves >50%: the information must sit in intermediate TEXT positions (question/prefill tokens) in between. D5 reports
  only the image side. Follow-up (cheap, ceiling_sweep): tok:-K / phrase:attribute / seq positions after the image at
  L12-22 for occupation & body_covering -- this would show a genuine two-hop route (image -> question tokens -> answer)
  for categories vs the direct mover route for entity facts.
- celebrities/occupation: last-token curve tops out at 38% (L28) while image swap = 100% and the chosen 22-24 window
  reaches 0.91 first-token: occupation answers share first tokens (' actor', ' singer' ...), so last-token cause is
  bounded; fine, but the 38% ceiling should not be read as "not handed off".
- Two attributes were SKIPPED by a 1-row margin: brands/industry and celebrities/birth_year have source_read = 84.375%
  (27/32) vs threshold 85% (27.2/32). Raising n or setting 0.84 would admit them. results/image_head_pipeline_n128/
  (the planned n=128 rerun, D5's "Gap -> run") exists but every attribute dir is EMPTY.

### 4b. patch_layer selection is driven by 1-2-row noise at n=32
select_handoff walks the plateau while img >= 0.95*max; at n=32 a 2-row dip (0.9375) ends it. Recomputed:
InternVL flags capital/language/calling_code get patch 7/9/9 (rule at 0.90 would give 21/21/21); Qwen-3B currency 18
(0.90 -> 21, 0.80 -> 27); Idefics3 capital 4 (patchfrac095 dir) vs 16. Consequences: (i) window search ranges become
huge (InternVL capital 7-25, 3B currency 18-33 = 256 heads traced, 3B celeb nat 21-31); (ii) in InternVL capital the trace
patches at L7 but traces blocks 21-23, so phase 1c entry_residual_rel = 0.232 (not 0): the last-token state entering
block 21 already differs, i.e. phase 3 there is not the clean "install" experiment the other runs are. Suggest
patch_frac 0.90 or require the plateau-break to persist for 2 layers.

### 4c. The phase-1c "closed identity" was never exercised in any committed run
Every stage-3 log reports "the image-patched run: X% <-- the identity; must be ~0" with X = 2.8-49.6% and the verdict
"diverges, and --blocks is missing downstream block(s) ... which explains it". Not one trace (flags 7B, pipeline 7B,
InternVL, 3B, Idefics3) covers patch_layer..last block, so the exact-identity branch that would catch a real bug has
never run. One trace with --blocks 21..27 (7B flags/language) would close this; cost = one head_trace run.
Qwen-7B values: animals 6.1-11.2, brands/hq 11.5, celeb nat 10.2 / lang 9.3, occupation 30.2, founded_year 33.3;
InternVL 13.3-43.8 (language 43.8 with blocks 22-23 only); 3B flags 2.8-3.6 (blocks to 33 of 35), calling_code 44.7.

### 4d. Phase-3 sufficiency on other entities (top-8 install, test, n=64)
Qwen-7B (pipeline traces): see results/image_head_pipeline/*/head_trace_*.json (not all re-tabulated here).
InternVL: brands/hq top-8 7.8% vs top-16 82.8% (KO top-8 70.3% vs top-16 7.8%) -- a sharp 8->16 jump: brands needs
heads ranked 9-16 (incl. 24.25 at rank 5, 21.4 rank 3); celeb nat 56.2 / 79.7; celeb lang 71.9 / 75.0; flags capital
84.4, currency 84.4, calling_code 1.6 (all-56 heads 1.6%).
Top-8 overlap recomputed: InternVL heads in >=3 of its 7 top-8s == common10 EXACTLY (verified); at >=4 of 7 only 7
(22.15 22.17 22.19 23.3 23.4 23.6 23.17; 21.1 21.5 22.13 drop out). InternVL vs Qwen-7B same attribute: brands 6/8,
celeb nat 7/8, celeb lang 7/8 (verified, matches CLAIM_CANDIDATES E8). Qwen-7B flags top-8 vs common10: capital 8,
language 8, currency 7, calling_code 7. Head 21.4 is in the 7B top-8 of brands, celeb nat and 4/5 animals and in
InternVL brands/celeb-nat top-8s but in NO flags top-10 (7B or InternVL): an entity-type-dependent mover not in common10.
23.11 dominates category attributes (animals x5, occupation) -> category reads partly use different heads.
3B: consensus (>=3/7) = 27.10 27.11 27.12 31.1 31.3 31.7 32.13 33.3 (verified); 27.11 in all 4 flags top-8s (verified).

### 4e. Phase-3 / phase-1b summary across ALL traces (recomputed from head_trace_*.json)
| trace | blocks | image | ceiling(all heads) | top-4 | top-8 | top-16 | rand-8 | KO top-8 | ZERO all heads (1b) |
|---|---|---|---|---|---|---|---|---|---|
| 7B flags language | 21-23 | 98 | 98 | 61 | 100 | 98 | 0 | 0 | 39 |
| 7B flags capital | 21-23 | 97 | 77 | 36 | 70 | 77 | 2 | 0 | 22 |
| 7B flags currency | 21-23 | 95 | 67 | 20 | 61 | 69 | 0 | 5 | 28 |
| 7B flags calling_code | 21-23 | 92 | 6 | 2 | 6 | 6 | 0 | 28 | 39 |
| 7B brands/hq | 19-23 | 98 | 77 | 2 | 47 | 80 | 2 | 20 | 55 |
| 7B celeb/nationality | 19-24 | 98 | 77 | 16 | 67 | 75 | 2 | 31 | 56 |
| 7B celeb/native_language | 19-23 | 100 | 98 | 34 | 89 | 97 | 3 | 11 | 36 |
| 7B celeb/occupation | 22-24 | 97 | **6** | 2 | 5 | 6 | 0 | 80 | **89** |
| 7B animals body_covering | 9-25 | 95 | 92 | 0 | 3 | 45 | 0 | 81 | **81** |
| 7B animals native_continent | 12-25 | 92 | 92 | 27 | 41 | 64 | 2 | 41 | 48 |
| 7B animals primary_habitat | 9-23 | 100 | 92 | 8 | 12 | 41 | 2 | 92 | 3 |
| 7B animals reproduction | 8-23 | 97 | 95 | 30 | 36 | 31 | 2 | 67 | **77** |
| 7B animals taxonomic_class | 12-25 | 91 | 78 | 5 | 8 | 25 | 0 | 48 | **70** |
| InternVL flags language | 22-23 | 100 | 94 | 61 | 92 | 94 | 8 | 25 | **88** |
| InternVL flags capital | 21-23 (patch 7) | 98 | 88 | 72 | 84 | 88 | 0 | 2 | 47 |
| InternVL flags currency | 22-23 | 97 | 84 | 77 | 84 | 84 | 0 | 8 | 50 |
| InternVL brands/hq | 19-24 | 94 | 83 | 2 | **8** | **83** | 0 | 70 | 27 |
| 3B flags language / capital / currency | 27-33 / 27-33 / 18-33 | 97/95/92 | 97/81/73 | 86/50/61 | 92/80/66 | 95/81/67 | 3/0/2 | 3/2/6 | 20/**3**/**2** |
| 3B flags calling_code | 27 | 98 | 0 | 2 | 2 | 0 | 0 | 44 | 91 |
Readings:
- Sufficiency of a small head set is a FLAGS + entity-fact phenomenon. It fails for every category attribute (animals
  top-8 3-41%, occupation 5%) and for multi-token answers (calling_code; occupation by full-answer match).
- celebrities/occupation: stage-2 window 22-24 reaches 0.91 FIRST-TOKEN transfer, but the same window's head_trace
  ceiling is 6% full-answer and zeroing all its heads leaves 89%: the pipeline's "window" for occupation is a first-token
  artefact and occupation's read is not in blocks 22-24 at the last token. SUMMARY should not list a window for it.
- Animals body_covering / reproduction / taxonomic_class: zeroing EVERY head at the last token over 14-17 blocks still
  leaves 70-81% cause. Under the documented logic (attention is the only cross-position op), this means the read for
  these attributes happens at the last token in blocks OUTSIDE the window (26-27) from TEXT positions already carrying
  the answer, or the text-scored cause is inflated by low answer cardinality under disruption (e.g. body_covering has a
  handful of values). Either way, it is the "would overturn the handoff picture" case the code flags, never discussed.
  primary_habitat (window 9-23) instead drops to 3% -- inconsistent across attributes; needs a per-row look.
- The phase-3 "top-8 install" numbers (prefill-only, exact) are well below PAPER_FLOWS claim 1's continuous-install
  numbers (capital 70 vs 98.0, currency 61 vs 72.2): the 95%-of-image claim (audit 1b) depends on the every-decode-step
  install; say which intervention is meant.
- 3B capital/currency are the ONLY traces where zeroing the window kills transfer (2-3%), i.e. the cleanest necessity
  in the whole family is on the 3B model with a 7-16-block window, not on Qwen-7B.

## 5. Per-row structure in swap_trace (logs/adhoc_probes/flags_language_last_token_residual_n384_layers19-28.log, n=384)
Recomputed from the per-row lines (counts match the JSON: L23 HIT 267/base 82/other 35; L28 HIT 367/other 17).
At the partial-handoff layer L23 (69.5% HIT):
- By SOURCE language: Belarusian 2/18, Ukrainian 3/12, Thai 4/19, Icelandic 9/23, Vietnamese 9/13, French 11/21 vs
  Hindi 16/16, Swedish 23/25, Greek 13/15, Spanish 71/89, Portuguese 43/51. By base: PT 2/16, AO 6/17, SE 7/16, CV 6/13
  resist; UA 18/18, UG 19/19, PY 11/11 are easy bases.
- The L23 `other` answers are SEMANTICALLY NEAR the source, not noise: source BY/UA -> ' Russian' (11 rows), source IS
  -> ' Danish' / ' Swedish', source UG (English) -> ' Swahili', source TH -> ' Indonesian'. The partial last-token state
  carries the source's REGION / language family before its exact identity -> a coarse-to-fine handoff. Follow-up:
  score L22-23 by region/family match (CPU, from these logs) and test with logit lens at L22-24.
- 26/384 rows have an unhooked answer that does not contain the base gold (e.g. AR gold 'Guarani', model ' Spanish'),
  which caps base_kept at ~93% and inflates `other` at L19-22 (20 rows `other` at L19). gold_collisions = 20.
- L28 `other` (17 rows) are bizarre strings (' Tatar.', ' Bokmal ...', ' Komi ...', ' D<CJK>.') = the double-norm L28
  bug signature, consistent with 1b: these logs pre-date the fix and L28 must not be used.

## 6. Claim verdicts (family A)
| claim (doc) | verdict from raw data |
|---|---|
| Image info read into the answer position in blocks 21-23 (PAPER_CLAIM_AUDIT 1a; FLOWS #8) | HOLDS for all 4 flags attrs (image curve collapses L22-24, last-token rises L23-24) and for entity facts of brands/celebs/InternVL. For category attrs the last-token arrival is also L21-23, but the image is left at L10-15 -> not the same mechanism. |
| ~10 heads carry the read (common10) | Sufficiency (prefill install, top-8): language 100, capital 70 (92% of ceiling), currency 61, calling 6; brands 47 (top-16 80), celeb nat 67, native_lang 89. Necessity overstated: zeroing ALL 84 heads of 21-23 leaves 22-39% (test). Calls for "dominant, not exclusive". |
| InternVL3 independently recovers exactly common10 (E8) | VERIFIED at >=3/7 traces; only 7/10 at >=4/7; and 3 of the 7 InternVL traces used a 1-2-row-noise patch layer (7/9/9). |
| 3B handoff at the same relative depth, blocks 27-33, 27.11 in every flags top-8 | VERIFIED. The two steps are blocks 27 and 31 only: curves are exactly flat over L28-31 (e.g. language image 28.1 x4, last 34-41) -- blocks 28-30 do nothing measurable at either position. |
| seq:before is a guaranteed null (CLAUDE.md) | FALSE (15.6% at L0 in 3 entities, known as P8); CLAUDE.md still says it. |
| blocks:N = 0 at image positions up to 5 (D1) / "expect blocks:L ~0" | blocks:1-5 0-22%; blocks:10@10 78-97%, blocks:20@20 91-100% (P7, reported in RUN_REPORT_TIER3) -- the D1 "Expect" line in CLAIM_CANDIDATES is contradicted and should be removed. |
| Category attributes leave the image 7-12 layers earlier (D5) | VERIFIED at n=32 (image<50% at L10-15 vs L20-23); n=128 rerun dir is empty. Add: they reach the last token at the SAME time (L21-23). |
| Pipeline auto stage-1 reproduces patch 21 / blocks 21-23 on flags | VERIFIED on the Sep-11 7B curves (all >=96.9% through L21), but the same rule picks 7/9/9 on InternVL flags because of 2-row dips. |
| Last-token L28 / residual ceilings | stored L28 values are pre-fix (currency 46.9 vs 75-78). |

## 7. Ranked follow-ups (cost in brackets)
1. [S] Report phase-1b "zero all heads" next to phase 2; run zero-blocks-21..27 (must hit floor) and zero-21-23 +
   question->image EdgeKnockout in blocks <21 to identify the 22-39% bypass and the base re-supply (language bk 21.9%).
2. [S] One complete-coverage head_trace (7B flags/language, --blocks 21..27) so phase-1c's exact identity is exercised once.
3. [XS, CPU] Coarse-to-fine: re-score the n=384 swap_trace at L22-23 by region/language family.
4. [S] Category attributes: ceilings at text positions (tok:-K, phrase:attribute, question span) at L12-22 for
   occupation/body_covering to locate where the info sits between leaving the image (L10-15) and reaching the answer (L21-23).
5. [XS] Block-19 notch: blocks:1@20 / attn_output@20 at ~entity_only for flags/brands/celebs.
6. [XS] seq:before per-token idx:i ceilings at L0 (which of the 64 tokens carry the 15.6%); rerun P8 at n=128.
7. [S] Re-run the n=32 stage-1 curves at n=128 (dirs exist but are empty) and change patch_frac to 0.90 / 2-layer break;
   re-score brands/industry and celebrities/birth_year (both missed the 85% gate by one row).
8. [XS] Drop or rerun every L28 last-token value (pre-fix double norm); check the pod ran 1073f8c.
9. [XS] Animal zero-all-heads 70-81%: inspect per-row generations to separate a real bypass from low-cardinality chance.
10. [S] Super-additive attn x MLP inside block 23 at the last token (9.4 + 0 -> 75% for language) is a ready-made figure
   for "movers feed the MLP lookup"; consider a 2x2 (attn23 x mlp23) with first-token scoring at n=128.
