# Audit C: IMAGE vs TEXT (raw outputs)

Repo: /Users/ovindu/Desktop/Repos/fyp/VADE-evals. All numbers recomputed from raw files with python3/json unless marked "(summary.json)".

## F1. The 87.1% / 88.3% "cross-installs" are NOT activation interchange — they are head-SET transfers with within-condition donors

Source: results/text_entity_contrast/flags/summary.json -> heads.{image,text}.arms; code methods/text_entity_contrast.py lines ~700-760 (heads phase).
- `install:image_movers` in the text condition = 87.07% (202/232, Wilson 82.1-90.8). The VALUES installed are `zp` = the TEXT run's own head outputs under a text entity patch at L_e=21. Only the head *list* comes from the image analysis.
- `install:text_top10` in the image condition = 88.26% (n=230), again with IMAGE-run values.
- So these test "the same head SET suffices in both modalities", not "the content is interchangeable". PAPER_FLOWS.md:178 row 3 calls 87.1% "Activation interchange: image movers into text runs" — that is a mislabel. PAPER_CLAIM_AUDIT.md:36 ("installing the image movers into the text run transfers 87.1%") is ambiguous in the same way.
- The real activation interchange is the separate run results/text_entity_contrast/flags_crossmodal (batch_size 64): text-donor mover values into IMAGE base 91.74% (= same-condition 91.74%), image-donor values into TEXT base 88.79% (vs same-condition 90.95%). Use these for the interchange claim.
- Run-to-run drift: the identical arm "image movers, text donor, text base" reads 87.07% in the E6 run (heads phase; donor = entity-patched run at L21) and 90.95% in the crossmodal run (donor = clean source run). These are different donors (patched vs clean source), not a reproducibility failure, but the paper must not quote both as the same quantity.

## F2. flags crossmodal install, row level (results/text_entity_contrast/flags_crossmodal/crossmodal_rows.jsonl, 4032 records)

Pairs reconstructed with circuit_common.sample_pairs(seed 0) + pair_rows (252 rows; attribute of every record matches, so the mapping row_index -> (base, source) is exact). Recomputed eligible rates match summary.json exactly (image 230 eligible, text 232).

| into | movers<-same | movers<-cross | normmatch | self | random10 same/cross |
|---|---|---|---|---|---|
| image (n=230) | 91.74 | 91.74 | 90.43 | 0.00 | 0 / 0 |
| text (n=232) | 90.95 | 88.79 | 86.64 | 0.00 | 0 / 0 |

- The image 91.74 = 91.74 equality is NOT row-identical: 2x2 same x cross = 209 both hit, 17 both miss, 2 same-only (rows 83 AR<-CU currency, 194 MX<-NA currency), 2 cross-only (63 IT<-SD capital, 232 UG<-IS calling_code). Coincidental tie.
- Direction asymmetry in logit difference: cross - same ld = +0.26 (sd 0.72) into image, -0.25 (sd 0.72) into text. TEXT donor values are slightly STRONGER than image donor values in both recipients. Consistent with per-head norm ratios (below) only partly; worth reporting as "text payload >= image payload", not "identical".
- Per attribute (same / cross / normmatch):
  - image: capital 98.4/100/100 (n62), calling_code 98.4/100/98.4 (n61), language 100/100/100 (n49), currency 70.7/67.2/63.8 (n58)
  - text: capital 100/98.4/98.4 (n64), calling_code 100/98.4/96.9 (n64), language 100/100/97.8 (n46), currency 63.8/58.6/53.4 (n58)
  - => Essentially ALL failures are currency. Off currency, cross = same within 1-2 rows (cross-installs 172/172 image, 172/174 text). The headline "88.8% into text" is dragged down by currency only.
- Failures are the SAME ITEMS across modality and donor. On the 224 rows eligible in both conditions: same-donor fails image 19 / text 21, shared 15; cross-donor 19 / 24, shared 18; all-four-arms failures = 15 rows, all currency (IT<-SD, KE<-LY, TH<-HT, AZ<-OM, UG<-SD, CL<-AF, RS<-UY, PK<-OM, UA<-CV, PY<-LR, KP<-MU, LB<-TZ, GR<-NI, GH<-PY, HT<-LA). This shared failure profile is good evidence FOR one mechanism (the movers' insufficiency for currency is item-driven, not modality-driven) and should be reported.
- Currency failure is not a divergence-position artefact: with my reimplementation of Qwen's BPE (merges.txt from the cached snapshot), every flags currency row diverges at token 0; success by source-code length: 1-token 86%, 2-token 60%, 3-token 67% (pooled over conditions x same/cross arms). Many failing rows have POSITIVE ld (e.g. row 162 RS<-UY ld 8.8/8.2, row 154 CL<-AF 6.9/7.8) with neither gold as argmax -> a third token wins ("other"); the movers carry the entity, but the 3-letter-code readout produces a different first piece (e.g. 'ĠSD'+'G' type splits). A swap_trace-style look at what is generated would settle it.
- Eligibility differs by modality (items, not chance): image-only ineligible include UA capital (Kyiv; rows 138, 185 — image clean run misses the base), LA calling_code 856 (rows 34, 109), SN XOF, PT<-AO AOA, CY EUR; text-only ineligible include BH<-ES and BR<-ES (source EUR not produced in text), IE Irish, MU French, KP Korean. Both: AR Guaraní (model says Spanish), BD Bangla, UZ Russian. A per-item image-vs-text accuracy table from phase `accuracy` per country is not on disk (only per-attribute rates) — rows.jsonl for flags holds curve records only.

## F3. Handoff curves (results/text_entity_contrast/flags/rows.jsonl, 29232 records; E6 run)

Recomputed eligible: image 230, text 232 (matches summary). Name token counts from my BPE reimplementation over the cached Qwen2.5-VL merges (12/84 names multi-token: Cape Verde, Guyana, Mauritius, Namibia, New Zealand, North Korea, North Macedonia, Paraguay, Saudi Arabia, Senegal, South Korea, Uzbekistan).

- **Text entity@0 = 88% is a site artefact.** Split by name length (b=base, s=source; 1 = single-token name): b1s1 162/162 = 100%, b1s>1 11/30, b>1s1 31/37, b>1s>1 0/3. All 28 text entity@0 failures involve a multi-token name (e.g. rows 59-62 AL<-New Zealand, 114-117 SE<-New Zealand, 205-208 SD<-Guyana, 225-228 North Korea<-Mauritius). Patching only the LAST name token at the embedding layer yields a hybrid name ("New Albania"). By L2 these recover (b1s>1 30/30). Single-token text is a flat 100% from L0 like the image curve. => the "text curve starts lower" is not a modality difference; say so or report the single-token subset.
- **Multi-token BASE names leak around the last-token patch late:** b>1s1 is 30/37 = 81% at L20-21 vs 160-162/162 for single-token names. The base's earlier name tokens (e.g. 'ĠUzbek' of Uzbekistan) still carry base identity that later layers can read, so the text "entity site" is not one token for multi-token names. The `--text_entity_site all` arm (exists in code) was never run on flags as far as I can find on disk.
- **The entity curve dies about half a block EARLIER for images than for text**, not later:
  - entity@22: image 67.4% (155/230) vs text 87.1% (202/232). On the 224 rows eligible in both: image-miss/text-hit 54 rows vs image-hit/text-miss 11 rows (McNemar strongly asymmetric).
  - per attribute entity@22 image vs text: capital 0.56 vs 0.88, currency 0.71 vs 0.84, language 0.69 vs 0.89, calling_code 0.72 vs 0.88.
  - entity@23 is symmetric (19% vs 20%; discordant 15 vs 11) and the READOUT curve is identical (L23 48% vs 48%, discordant 16 vs 17; L24 96 vs 94).
  - So the end of the handoff (readout takeover) is matched, but block 21 (movers 21.1/21.5) has already moved part of the IMAGE entity while the text entity still needs block 22. Direction is opposite to the Cohen/Venhoff "images resolved later" story; magnitude is ~one block at one layer. "Same handoff depth" holds at block resolution only to within one block. Caveat: the image site is ALL 144 image tokens (pooled patch; see F4) whereas the text site is one token, so image-site residual information may be read from more places.
- Readout per attribute at L24: currency is the laggard in both (image 0.84, text 0.78); everything else 0.98-1.00.

## F4. Representation retrieval (flags_crossmodal summary.json -> crossmodal.representation; x1 log)

- **Doc error: the image "entity site" is ALL 144 image tokens, not the object tokens.** `build_side` sets `entity = img[0].nonzero()` over `ids == m.image_id` (methods/text_entity_contrast.py ~L150) and `crossmodal_capture` mean-pools it. image_enrichment's capture confirms the grid has 144 tokens (object 8, ring 16, background 120). RUN_REPORT_PAPER.md:132 says "image: object tokens" — wrong. The same holds for every E6 `entity@L` curve and the entity-site freezes (F6): the image patch/freeze covers the whole canvas (120 background tokens), the text patch one token.
- **Entity-site rows are 4 identical copies of 84 countries, not 336 independent rows.** Every entity_by_layer top-1 x 84 is an integer (centered counts: L0 35, L1 67, L2 69, L3 77, L4-8 81, ... L25 83); the resid (last-token) values are not (e.g. L1 7.5/84). The entity precedes the question in both prompts, so under causal attention its representation does not depend on the attribute group. Effective n = 84 for the entity site; any CI computed on 336 is too narrow by 2x.
- **L1 80% (67/84) — what it is and is not.** Not a tie artefact (ties are handled; L0 resid reads exactly chance-rank 42.5). Already 35/84 = 41.7% at L0, i.e. the vision merger's pooled output vs the raw input embedding of the name's last token, with NO fitted map (same_cos 0.037 vs diff -0.0004). image_enrichment's logit lens at object tokens gives name top-1 only 3-8% at L1-5 (results/image_enrichment/flags/summary.json vocab.image.object/pooled), so the alignment is not through unembedding (vocab) directions. A permutation null is uninformative here (centered top-1 under shuffled labels is 1/84 by construction); the useful controls are (i) a NOISE/blank-object image (pooled background only) and (ii) a shuffled-country text control, plus (iii) restricting the image pool to the 8 object tokens. The crossmodal_reps.pt needed for any CPU re-analysis is NOT in the local checkout (`find . -name crossmodal_reps.pt` returns nothing) — it must be pulled from the pod first.
- **Ridge << centered at the entity site has a mechanical explanation:** ridge is fitted on 42 countries (x4 identical copies = rank 42) and tested on 42 unseen countries; the dual-form map can only carry identity through a <=41-dim span of training countries, so held-out top-1 (17-50/84 pooled) is expected to fall below a no-fit cosine when the two spaces are already aligned. This answers PAPER_TODO X1 follow-up (c) without new compute; ridge is the wrong instrument for "same coordinates", centered cosine is the right one (with offset reported).
- Last-token residual: centered top-1 non-monotone — 18% at L3, collapses to 5-7% at L4-L13, rises 32% (L19) -> 92% (L20) -> 89% (L21, a dip) -> 99.4% (L22) -> 100% (L23+). hidden_states[20] is the input to block 20, i.e. BEFORE any mover block (21-23) writes. So the last token is cross-modally identifiable before the movers run while a last-token swap there does not transfer (README curves readout@20-21 = 0%). Also ridge img->txt DROPS after L23 (98.5% -> 91.7% at L24) while centered stays 100%.
- Per-head: same-country cosine 0.64-0.93 (centered). Two heads are the weak ones: 22.13 (ridge 46.7%/32.7% i>t/t>i; norm ratio img/txt 1.77) and 23.17 (ridge 68.2/75.3); 22.17 also has norm ratio 1.68 and the only POSITIVE diff_cos (+0.026, ridge +0.023) — i.e. its centered outputs share a component across different countries, a sign it carries something other than identity (attribute? modality-specific scale). 22.13/22.17 are exactly the movers that never enter either modality's E6 top-20 (F5). The movers' joint write: centered same 0.934 vs diff -0.010 (the -0.010 is the forced ~-1/83 centering identity, as PAPER_CLAIM_AUDIT 2d notes).

## F5. Head lists (flags/summary.json -> heads)

- image top-10: 24.25, 23.4, 26.24, 21.1, 23.3, 26.22, 26.26, 22.19, 23.17, 26.25
- text  top-10: 23.4, 26.24, 24.25, 21.1, 23.3, 22.19, 26.26, 26.25, 23.6, 26.22
- Shared 9 = 4 movers (21.1, 22.19, 23.3, 23.4) + 5 late heads (24.25, 26.22, 26.24, 26.25, 26.26). The ONLY difference is 23.17 (image) vs 23.6 (text) — both are movers. So, read precisely, the two lists differ by a swap of one mover for another; the 5 late heads appear in both and in the same top-5 order roughly. Mover overlap at the mover level: 4/5 of each list's movers shared; top-20: image has 7 movers (incl. 21.5, 23.6, 23.17), text 6 (no 21.5).
- Three common10 heads — 22.13, 22.15, 22.17 — are in NEITHER modality's top-20 under this ranking (entity patch at L_e=21, delta_resid). Ranking is only over blocks >= L_e = 21, so heads before block 21 (e.g. routers 19-20 or any text-only mover earlier) could not appear in either list by construction — the "same heads" test cannot see an earlier text route.
- Sufficiency asymmetry: top5 image 33.9% vs text 26.3%; top10 80.9% vs 89.7%; top20 92.6% vs 93.1%; random10 0% both.
- Per-row head-phase records were not written (heads_rows.jsonl only with --mover_subsets; flags run did not use it), so row-level same-vs-cross head-set disagreement cannot be checked for E6.

## F6. MLP freezes: the "early-MLP difference" is a base-overwrite effect; the lookup stage shows an unreported image-vs-text difference

Sources: results/tier3/text_Le4_freeze/summary.json (P22, L_e=4 both; log logs/tier3/p22_freeze_Le4_20261018_130237.log) and flags/summary.json freeze (E6, L_e=21). rows.jsonl in text_Le4_freeze is EMPTY (0 bytes) and E6 rows.jsonl contains only curve records — freeze arms have no per-row data anywhere; all numbers below are summary.json.

| arm (transfer %, eligible) | image P22 | text P22 | image E6 | text E6 |
|---|---|---|---|---|
| entity_patch | 100.0 | 99.6 | 96.9 | 96.5 |
| entity MLPs L_e..L_e+5 @base | **32.3** (base_kept 60.3) | **0.9** (96.1) | 96.1 | 96.1 |
| entity MLPs @mean | **84.3** | **80.1** | 96.9 | 95.2 |
| readout 16-22 @base / @mean | 95.2 / 94.3 | 95.7 / 94.8 | (clipped to 21-22) 92.6/93.0 | 92.2/93.9 |
| readout 23-26 @base | 1.7 | 1.7 | 1.7 | 1.3 |
| readout 23-26 @mean | **39.3** | **20.8** | **36.7** | **20.8** |
| readout 22-27 @base / @mean | 0.4 / 15.3 | 0.0 / 10.0 | 0.4 / 10.0 | 0.0 / 4.3 |

- **The 0.9% vs 32.3% contrast is only in the @base arm.** With @mean (the arm that tests NEED without re-writing the base's answer) text and image are nearly equal: 80.1% vs 84.3% (drops of 19.5 and 15.7 points from the entity patch). So "text depends on early entity MLPs, images much less" (PAPER_TODO.md:310) is not supported as a dependence claim; what differs is that the text name's own early-MLP outputs, re-imposed, override the patched residual (base_kept 96.1%), whereas re-imposing the image's early MLP outputs (over 144 tokens) leaves 32% transfer. Confound: the text site is 1 token, the image site is 144 tokens of which ~120 are background that differs little between countries — base-freezing near-identical background MLP outputs is close to a no-op, which alone can produce the higher image number. An object-only (8-token) image freeze is needed before claiming a modality difference.
- **Late-lookup freeze, @mean, differs by modality, twice:** image keeps 39.3% / 36.7% transfer vs text 20.8% / 20.8% (P22 and E6; Wilson CIs roughly 33-46 vs 16-27, non-overlapping; unpaired). Base-freeze kills both (1.3-1.7%). So both NEED MLPs 23-26, but image runs retain more source answer when those MLPs are replaced by an average — the image route has some answer-carrying path not in MLPs 23-26 (or its late MLP outputs are less country-specific). "other" absorbs the rest (image 55.0%, text 72.3%). This is an unreported difference at the stage the paper calls "same lookup".
- Late-MLP freeze in the text condition OFF flags: the x2b_tec runs (F7) — see below.
- 1 row silently missing from every freeze arm (image eligible 229 vs 230 in curves/heads; all-rows n=251 vs 252): the freeze phase skips chunks of size 1 when `mean` is requested.

## F7. Off flags: brands / celebrities (results/paper/x2b_tec_*, x2b_crossmodal_*, results/x11_hold_checks/full/raw/x13_crossmodal_*)

### F7a. Crossmodal installs, row level (my recomputation; matches X13 SUMMARY to rounding)
| run | into image same / cross | into text same / cross | entity-fact attrs (same/cross, image; text) | category/year attrs |
|---|---|---|---|---|
| x2b brands (own 8 movers) | 30.3 / 35.4 (n175) | 33.1 / 30.9 (n181) | hq_country .54/.66; .59/.57 | founded_year ~.26; industry 0.00-0.03 |
| x2b celebrities (own 8) | 36.5 / 43.9 (n244) | 47.1 / 43.0 (n244) | nationality .69/.86; .89/.83; native_language .72/.83; .85/.77 | birth_year .11-.12; occupation 0.00 / .10/.05 |
| x13 brands (common10) | 52.8 / 52.3 (n176) | 51.1 / 52.2 (n178) | hq_country 1.00/1.00; .98/1.00 | founded_year .21-.24; industry .02-.05 |
| x13 celebrities (common10) | 50.0 / 52.5 (n238) | 52.9 / 52.5 (n240) | nationality .91/.96; .97/.91; native_language .89/.94; .94/.94 | birth_year .21-.27; occupation 0.00-.02 |

- **Systematic donor asymmetry, 5/5 runs:** mean(ld_cross - ld_same) is positive into image and negative into text in every run: flags +0.26/-0.25, x2b brands +0.41/-0.56, x2b celebs +0.56/-0.73, x13 brands +0.37/-0.43, x13 celebs +0.50/-0.49. I.e. TEXT-run mover values push harder toward the source answer than IMAGE-run values, whichever run receives them. On x2b celebs it is visible in hits: nationality into image same .69 vs cross (text donor) .86; 20 rows cross-only vs 2 same-only. "Modality-invariant payload" is right about identity (cross ≈ same in hits), but the payload is not equal in strength; a paired test on ld would show it is significant (sd ~0.7-1.7, n 175-244, mean shift 0.25-0.7 -> t roughly 5-9; my rough estimate, not a formal test).
- **Common10 (flags heads) beats each entity's own mover set** on its own entity: brands hq_country 1.00 (common10) vs 0.54-0.66 (own 8); celebs nationality .91-.97 vs .69-.89. The extra common10 heads (21.5, 22.13, 22.19 for brands; 22.13, 22.19, 23.17 for celebs) matter. Implication for the paper: the brand/celeb "own movers" from image_head_pipeline are an incomplete set; the generalisation claim should use common10.
- **Failures are item-level and modality-shared**: P(text fails | image fails) = 0.79 flags, 0.89 / 0.81 x2b, 0.95 / 0.92 x13, vs P(text fails | image ok) 0.02-0.13. Category attributes (industry, occupation) are 0-5% in BOTH modalities; years ~20% in both.
- **Selection bias:** off flags a row is kept only where image and text answers agree token-for-token to the divergence (`modality_mismatch` dropped 25-38 rows per run), plus `model_wrong` 120-153. The interchange claim is therefore tested only on items both modalities already answer identically; this should be stated.
- **Row sets drift between runs of the same pairs:** brands model_wrong 120 (x2b, batch 64) vs 125 (x13, batch 48), modality_mismatch 29 vs 25; eligible image 175 vs 176. Own-gold generation is batch-size sensitive (bf16/sdpa padding), so x2b and x13 are not on identical rows.

### F7b. Handoff curves off flags, row level (x2b_tec rows.jsonl; 171 brands / 240 celebs rows eligible in both conditions)
- Text entity site (name's last token) is weak off flags: entity@0 text 71/171 brands, 76/240 celebs vs image 100%; text entity_patch at L_e only 74.6% / 84.2%. Multi-token brand/person names: the last token is not the entity site. The README-style "entity arrives at the same depth (L_e 12-13 both)" rests on the L_e picking rule, not on matching curves: the text entity curve rises to ~81% (brands L11) / 89% (celebs L5-7) and declines gradually from L11-13, the image curve has two drops (L13-15 and L20-22).
- **Per attribute, the category attributes show a real modality difference in routing** (counts image/text, both-eligible rows):
  - brands industry (n53): entity@20 1 / 15, readout@20 0 / 1, readout@22 **3 / 49**, readout@23 36 / 52.
  - celebs occupation (n59): entity@20 3 / 25, readout@22 **13 / 53**, readout@23 42 / 58.
  - In the IMAGE condition at L20-22 neither the whole-image patch nor the last-token patch transfers industry/occupation (1/53 and 0/53 at L20): the information sits at some THIRD position set (question / template tokens) — an image-only intermediate hop. In TEXT the last token already carries it at L22 (49/53). Entity facts (hq_country, nationality, native_language) do not show this: readout@22 6/5, 6/3, 3/2 and @23 69/61, 48/53, 38/36.
  - Pooled readout@22: brands img-only 5 vs txt-only 49 rows; celebs 9 vs 49 — nearly all of it from industry/occupation (and some years). So "same handoff depth" holds for entity facts but NOT for category attributes, where text is one layer earlier and image takes a detour. Unreported. (Related to PAPER_TODO P17/D6 "two-hop route" for animals.)
- Head sets (x2b_tec heads): the shared top-10 heads again include the 26.x group (brands 7 shared: 21.4, 22.15, 23.3 + 26.15/24/25/26; celebs 8: 21.4, 21.5, 22.15, 23.3 + 26.0/24/25/26). Cross head-SET installs are weak: brands image_top10 into text 9.6% (vs text's own top10 34.5%), text_top10 into image 31.6% (vs image own top10 11.1%); celebs 6.2% vs 12.5% and 15.4% vs 8.8%. With L_e = 12-13 these rankings include heads downstream of a mid-depth patch, so they are not mover-specific, and top-10 sufficiency is low in both modalities (8.8-34.5%).
- **Late-MLP freeze WAS run in the text condition off flags** (x2b_tec freeze, L_e 12/13): readout 23-26 @base image/text brands 18.7 / 9.0, celebs 10.4 / 4.6; 22-27 @base 8.2 / 1.7, 2.5 / 0.0; @mean 23-26 59.1 / 53.1, 55.8 / 45.8. Normalised by each condition's entity_patch (96.5/74.6, 97.5/84.2): @base 23-26 brands 19% vs 12%, celebs 11% vs 5%; @mean brands 61% vs 71%, celebs 57% vs 54%. Off flags the late-MLP freeze does not kill transfer as completely as on flags (flags 1.3-1.7%), and @mean leaves >50% — lookup is less concentrated in MLPs 23-26 off flags in both modalities. Mid readout MLPs 16-22 @base cost text more than image (brands 54.2 vs 81.3; celebs 45.8 vs 64.6). Entity-position MLPs L_e..+5: @mean image 95.9/92.5 vs text 67.2/70.4 (from 96.5/97.5 and 74.6/84.2): text loses 7-14 points, image 1-5 — this mid-depth (not early) entity-MLP need is the better evidence for "text needs entity-position MLPs more", but here too the text site is 1 token vs the image's full grid.

## F8. Prompt-order confound (affects every image-vs-text timing/routing comparison)

From the logs' printed example prompt (logs/tier1/e6_*.log line 3; logs/paper/x2b_*.log line 3) and adapters/qwen2_5_vl.build_inputs (image content item precedes the text item):
- image: `<image>` FIRST, then "For the country shown, capital means ...; ... Give only the requested value. Report the capital of this country."
- text: "For the country named, capital means ...; ... Give only the requested value. **The country is France.** Report the capital of this country."
So in the image condition ~50-80 instruction tokens (which enumerate every attribute, and for brands/celebs the closed category lists "exactly one of: Automotive, Technology, ...", "actor, musician, ...") sit AFTER the entity and can attend to it; in the text condition they sit BEFORE the name and cannot. Consequences that the docs attribute to modality but this layout predicts:
- mlp_lookup/flags_full/FOLLOWUPS.md §7: image movers read .43-.60 from non-flag image tokens and .14-.34 from question/assistant tokens that "already hold the entity"; text movers read the name directly (.57). Same heads, different keys — partly forced by token order.
- F7b: image-only intermediate hop for industry/occupation (neither entity site nor last token carries it at L20-22) — the instruction's category list after the image is the obvious candidate site; in text it is before the name.
- F3: image entity-site transfer falling earlier (L22 67% vs 87%) — other positions already hold a copy in the image layout.
Fix: a text arm with the name in the image's slot (e.g. "Country: France.\nFor the country named, ...") or an image arm with the image after the instruction. Without it, upstream "modality differences" are not separable from token order.

## F9. Lookup stage: lens top tokens (results/mlp_lookup/flags_full/toptokens.json, 8 flags x 4 questions x 2 modes)

Median full-vocab rank of the ASKED value at the last column (image | text), recomputed:
| L | capital | currency | language | calling_code | 
|---|---|---|---|---|
| 22 | 18407 \| 12203 | 3201 \| 2649 | 1141 \| 1708 | 79524 \| 88704 |
| 23 | 13673 \| 8648 | 3190 \| 886 | 37 \| 40 | 93268 \| 100181 |
| 24 | 33.5 \| 16.5 | 584 \| 316 | 11.5 \| 17 | 88244 \| 78075 |
| 25 | 5 \| 4.5 | 41.5 \| 44.5 | 5 \| 6 | 103289 \| 86523 |
| 26 | 2 \| 1.5 | 3 \| 3 | 1 \| 1.5 | 11774 \| 5841 |
| 27 | 1 \| 1 | 1.5 \| 1.5 | 1.5 \| 1.5 | 17 \| 17.5 |
- Values surface at L24-25 in both modes; text is ~half the rank at L23-24 for capital/currency (n=8, weak). The image-mode numbers match FOLLOWUPS.md §6's table exactly; "text-prompt numbers are close" is confirmed. Median rank of the country NAME is lower (better) in text at every late layer (L24 882 vs 1626; L28 8 vs 12.5).
- Generation disagreements between modes among these 32 pairs: JP calling_code image ' 359' (wrong; Bulgaria's code) vs text ' 81'; EG calling_code image ' 206' vs text ' 20'; ES currency image ' EUR' vs text ' ESP'. The image errors are calling-code digit errors, consistent with image calling_code accuracy 91.7% vs text 100%.
- What is missing for "same lookup": no INTERCHANGE at the MLP site (e.g. image-run MLP 23-26 outputs into text runs). The closest is FOLLOWUPS.md §4 (residual entity component from text runs into image runs at L22-27: additive 72.7 vs 72.4 at L24) — residual-level, flags only. The freeze evidence (both modalities killed by @base 23-26 freeze) shows both NEED those MLPs, but F6 shows they differ under @mean.

## F10. Smaller peculiarities
- E1 log (logs/tier1/e1_20261013_162534.log) prints `calling_code_rank nan%` rows: expected, since every calling code is excluded from vocab ranks (image_enrichment summary rank_exclusions lists 84/84 codes); harmless but the table row should be dropped.
- Readout curve L0 = 0 with ties handled (resid@0 centered mean_rank 42.5 = chance by construction) — correct.
- The image_enrichment flags summary documents identity_batched_max_abs = 0.0 and identity_batch1_max_abs = 0.0 (image-token activations identical across questions) — the same fact implies the 4x duplication in F4.
- E6 text accuracy is higher or equal on every flags attribute (capital +2.4, currency +3.6, language 0, calling_code +8.3); off flags celebrities birth_year 66.7 vs 95.2 and nationality 79.8 vs 88.1 favour text, occupation 96.4 vs 88.1 favours IMAGE (appearance cue), brands ~equal.

## Synthesis: "same circuit for image and text", stage by stage

FOR (strongest first)
1. Content interchange at the movers (flags): text-run mover values into image runs 211/230 = 91.7%, identical hit rate to image->image; image->text 206/232 = 88.8% vs 90.9%. Self donor 0%, random10 0%. Off flags with common10: entity-fact attributes 89-100% cross ≈ same (hq_country 1.00/1.00, nationality .96/.91, native_language .94/.94).
2. Failure profiles are shared item-by-item across modality (P(text fail | image fail) 0.79-0.95 vs 0.02-0.13 otherwise), and the attribute-level pattern (currency weak on flags; industry/occupation ~0 and years ~20% off flags) is identical in both modalities.
3. Readout takeover at the last token is at the same layer for entity facts (flags L23 48/48%, L24 96/94; brands hq_country / celebs nationality readout@23 69/61, 48/53).
4. Head set: image and text top-10 differ by one mover swap (23.17 vs 23.6); image movers suffice in text (87.1% with text values).
5. Per-head representations: each mover's last-column output retrieves the same country across modalities at 92-100% (centered).
6. Both modalities are killed by base-freezing last-token MLPs 23-26 (1.3-1.7% flags).

AGAINST / caveats
1. The 87.1/88.3 numbers are head-set transfers, not interchange (F1); do not label them "activation interchange".
2. Payload strength is not modality-invariant: text donors are stronger in 5/5 runs (F7a).
3. Lookup differs under @mean freezing (image 36.7-39.3% vs text 20.8%, flags, twice) (F6).
4. The headline early-MLP contrast (0.9 vs 32.3) disappears under @mean (80.1 vs 84.3); likely a site-size (1 vs 144 tokens) and base-overwrite effect (F6).
5. Category attributes (industry, occupation) route differently: image-only detour through a third position set, text readout one layer earlier (F7b) — confounded with prompt order (F8).
6. Flags entity-site transfer dies ~half a block earlier for images (F3).
7. Heads below block 21 were never ranked in either modality (L_e = 21), so an extra earlier text-only route is untested.
8. Off flags, own-mover sets are weak (30-47%) and cross head-set installs are 6-16% (F7b).
9. Selection: off-flags rows require identical image/text answers.

Missing to make it airtight
- Prompt-order-matched text arm (F8). Most important; cheap.
- Object-only (8-token) image site and all-name-token text site for curves/freezes (`--text_entity_site all` exists; no object-only option for image in text_entity_contrast).
- Cross-modal interchange at MLP 23-26 (lookup content) and a cross-modal router install, to close "same routers" and "same lookup" causally.
- A paired test on ld for the donor asymmetry; continuous full-answer readout (currency/calling codes/years are multi-token).
- crossmodal_reps.pt pulled locally + noise-image/blank-object control for the L0/L1 entity-site alignment.
- P22-style early-MLP @mean freeze on brands/celebrities (only flags exists at L_e=4).

Follow-up ideas
- "Louder text payload": scale image donors by alpha in [1, 1.5] to see if the cross>same ld gap is a gain difference (normmatch matches norms, not projections onto the answer axis); project donor deltas on dla's base_minus_source axis per modality.
- Use the shared currency failures (15 rows) as a probe: swap_trace what is generated — if it is a third currency code, it is a readout issue identical across modalities, which is itself a strong same-circuit datum.
- Locate the image-only third position for industry/occupation with position_sets (`tok:-K`, instruction span) at L19-22.
- Multi-token text names: entity curve split by name length is a free Geva-style "detokenization by L2" result (multi-token-source rows recover from 37% at L0 to 100% at L2).
