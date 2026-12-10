# Run report: batch 5 (review GPU follow-ups X28, X23, X32, X33), 2026-12-10

Branch `review-gpu-batch5`. Per PAPER_RUNBOOK §"Batch 5" and §4 "Report".

## Environment

| item | value |
|---|---|
| GPU | 1x NVIDIA A100-SXM4-80GB (driver 580.178.04), `GPU=a100` batch profile (tec=64 compose=64 jacobian=64 route=64 ceiling=64 das=32) |
| software | torch 2.9.1+cu130, transformers 5.16.1, scikit-learn 1.9.1, pyvene 0.1.8 (--no-deps), Python 3.14 (/opt/conda) |
| VADE-evals | lane 1 / lane 2 launched on e6ff556; lane 1b (X28b) and lane 1c (X33 Gemma) on 06b05d5 |
| VADE | b8dfaf9 (detached; `git pull` failed, see Deviations) |
| BASE / HF_HOME | `/root` / `/root/hf_home` |
| MPS | off (two independent tmux lanes sharing one GPU) |

Pre-flight checks (step 4): `tests/test_review_followups.py` 18 passed (20 passed after pulling 06b05d5);
`tests/test_pixtral_adapter.py tests/test_gemma3_adapter.py` 31 passed, 6 skipped -- all six skips are
Gemma tokenizer-not-cached (`tests/test_gemma3_adapter.py:316,332,339,349,359,366`), run before the HF login;
`DRY=1 bash scripts/run_review_gpu.sh lane1 lane2`: 0 FAILED.

## Steps, lanes, wall time

| lane (tmux) | step | done in |
|---|---|---|
| lane1 | x28_smoke_idefics3 | 1 min |
| lane1 | x28_chain_idefics3 | 30 min (LANE_EXIT=0) |
| lane1b | x28b_chain_idefics3 (rerun on 06b05d5) | 31 min (LANE_EXIT=0) |
| lane1c | x33_pipeline_gemma-3-12b-it | 272 min |
| lane1c | x33_summary_gemma-3-12b-it | 0 min (LANE_EXIT=0) |
| lane2 | x23_block23_language / capital / currency / calling_code | 14 / 13 / 8 / 13 min |
| lane2 | x32_verify_pixtral-12b, x32_prune_flags_pixtral-12b, x32_prune_brands_pixtral-12b | 0 / 5 / 4 min |
| lane2 | x32_verify_gemma-3-12b-it, x32_prune_flags_gemma-3-12b-it, x32_prune_brands_gemma-3-12b-it | 0 / 7 / 5 min |
| lane2 | x33_pipeline_pixtral-12b | 214 min |
| lane2 | x33_summary_pixtral-12b | 0 min (LANE_EXIT=0) |

Lane 2 ran 10:40-15:30 UTC. Lane 1c ran 11:53-16:25 UTC, alongside lane 2 until 15:30. Peak GPU memory with
two lanes was ~60.8 / 80 GB (two 12B models in X33); there was no out-of-memory error, so lane 2 never needed the
no-`GPU=a100` restart. No `logs/paper/gpu_usage.csv` sampler ran in this batch, so there are no power figures.

No `!! x32/x33 ... FAILED` or `!! x33: ... skipped` line was printed by any lane.

## Self-checks

| exp | check | result | evidence |
|---|---|---|---|
| X28 | 1. image and text accuracy printed, comparable to X3's | PASS | `clean accuracy (VADE matcher)` table: image 63.1-73.8%, text 88.1-100.0%; X3's (VADE prompts) 72.2-78.4% |
| X28 | 1b. `pair rows` > 100 after drops | PASS | `227 pair rows (dropped: {'no_label': 0, 'same_label': 8, 'model_wrong': 267, 'no_divergence': 0, 'modality_mismatch': 10})` |
| X28 | 2. `install:movers<-cross:self` and `install:mlp23-31<-cross:self` keep base | PASS | X28b: transfer 0.0% in both conditions; base_kept 97.8 / 98.7% (movers) and 94.7 / 99.1% (mlp), image / text |
| X28 | clean / source_clean = 100% base / 100% source | PASS | every attribute, both conditions (table below) |
| X23 | `residual` @L24 matches the committed last_token curve within noise | PASS | n=128 vs committed n=32: language 100.0 vs 100.0, capital 75.0 vs 68.8, currency 71.1 vs 75.0, calling_code 5.5 vs 6.2 |
| X32 | 1. verify_sites: every site "all checks passed" | PASS (both) | Pixtral (layer 20) and Gemma (layer 24): `residual / attn_output / attn_head_output / mlp_output / mlp_hidden: all checks passed` |
| X32 | 2. `[flags] accuracy:` line printed | PASS (both) | quoted in X32 below |
| X33 Pixtral | 3. stage-1 scoring guard: layer-0 image swap >= 85% | PASS | source_read language 100.0%, capital 98.4% |
| X33 Pixtral | 4. phase 1c: read-back exact, o_proj consistency < 5% | PASS | `o_proj INPUT reads back what was installed: worst 0.00e+00`; o_proj consistency 0.16-0.21% every block |
| X33 Pixtral | 4. identity ~0 with full coverage | n/a (coverage incomplete) | identity 30.7% (language) / 32.9% (capital); log: `diverges, and --blocks is missing downstream block(s) [32..39] / [33..39], which explains it` |
| X33 Pixtral | 5. phase 3 k=0 reproduces unhooked | PASS | `nothing patched (k=0): cause= 0.0% base_kept= 68.8%` = unhooked (language); 79.7% = 79.7% (capital) |
| X33 Gemma | 3. stage-1 scoring guard >= 85% | PASS | source_read language 96.9%, capital 100.0% |
| X33 Gemma | 4. phase 1c: read-back exact, o_proj consistency < 5% | PASS | `worst 0.00e+00 (block 46)`; o_proj consistency 0.23-0.24% (blocks 44-46) |
| X33 Gemma | 4. identity ~0 with full coverage | n/a (coverage incomplete) | identity 37.3% (language) / 34.5% (capital); log: `diverges, and --blocks is missing downstream block(s) [17..43, 47]` / `[27..43, 47]`, `which explains it` |
| X33 Gemma | 5. phase 3 k=0 reproduces unhooked | PASS | `nothing patched (k=0): cause= 3.1% base_kept= 79.7%` = unhooked (language); 0.0 / 96.9% = unhooked (capital) |

## X28: the shared-circuit chain on Idefics3 (own / per-condition golds)

Two runs. `x28_chain_idefics3` (e6ff556) -> `results/review_gpu/x28_chain_idefics3_owngolds/flags/` (committed in
PR #2). `x28b_chain_idefics3` (06b05d5, casing-agnostic cross-modal scoring) ->
`results/review_gpu/x28_chain_idefics3_owngolds_v2/flags/`. **X28b is the one to read.** 06b05d5 changes
scoring only: every row's mean LD is identical between the runs. Transfer percentages in heads and freeze move by
0-14 points, almost all upward. The large changes are in crossmodal (see below).

Smoke: `6 pair rows (dropped: {'no_label': 0, 'same_label': 1, 'model_wrong': 8, 'no_divergence': 0, 'modality_mismatch': 1})`.

**Clean accuracy (VADE matcher)**

| attribute | image | text | gap |
|---|---|---|---|
| capital | 73.8% | 100.0% | +26.2% |
| currency | 72.6% | 92.9% | +20.2% |
| language | 63.1% | 88.1% | +25.0% |
| calling_code | 66.7% | 98.8% | +32.1% |

**Curves (X28b), L_e = 16 for both conditions** (`entity patch layer L_e: {'image': 16, 'text': 16}`)

| L | image:entity | image:readout | text:entity | text:readout |
|---|---|---|---|---|
| 0 | 100.0 | 0.0 | 93.8 | 0.0 |
| 4 | 96.5 | 0.0 | 99.6 | 0.0 |
| 8 | 95.2 | 0.0 | 99.6 | 0.0 |
| 12 | 95.2 | 0.0 | 99.6 | 0.0 |
| 14 | 91.6 | 0.0 | 99.6 | 0.0 |
| 15 | 93.8 | 0.0 | 96.9 | 0.0 |
| 16 | 94.3 | 0.0 | 96.9 | 0.0 |
| 17 | 47.1 | 13.7 | 60.4 | 11.9 |
| 18 | 27.3 | 25.1 | 15.4 | 28.2 |
| 19 | 23.8 | 30.0 | 10.6 | 30.8 |
| 20 | 6.6 | 44.1 | 5.7 | 44.9 |
| 22 | 7.0 | 47.6 | 5.3 | 48.9 |
| 24 | 6.2 | 52.4 | 3.5 | 57.3 |
| 25 | 0.0 | 87.2 | 0.0 | 98.2 |
| 28 | 0.0 | 91.6 | 0.0 | 98.7 |
| 31 | 0.0 | 97.4 | 0.0 | 100.0 |

(every layer is in the log, `logs/review_gpu/x28b_chain_idefics3_20261210_111928.log`.) Both conditions hand
the entity off in the same place (17-20) and the readout climbs in two steps, 17-20 and 24-25. Qwen's L_e is 21
for both conditions.

**Heads (X28b), transfer, n = 227**

| arm | image | text |
|---|---|---|
| entity_patch | 94.3% | 96.9% |
| install:top5 / top10 / top20 | 3.5 / 1.8 / 23.8% | 0.4 / 6.2 / 77.5% |
| install:image_movers | 12.3% | 3.1% |
| install:text_top10 (into image) / image_top10 (into text) | 12.8% | 0.0% |
| install:random10 | 0.0% | 0.0% |

- image top-20: `30.24, 30.25, 24.3, 31.1, 29.11, 31.2, 31.14, 31.5, 29.10, 30.27, 16.9, 30.26, 31.7, 31.0, 29.25, 26.3, 28.18, 24.1, 30.0, 28.29`
- text top-20: `30.25, 30.24, 24.3, 29.11, 30.27, 30.26, 31.1, 16.9, 31.14, 31.2, 29.10, 29.25, 31.3, 31.7, 31.0, 28.18, 29.8, 26.3, 31.5, 17.23`
- `image top-10 ∩ text top-10: [(24, 3), (29, 11), (30, 24), (30, 25), (30, 27), (31, 1), (31, 2), (31, 14)] (8/10)`
- image movers in the image top-10: `[(24, 3)]`; in the text top-10: `[(16, 9), (24, 3)]`

**Freeze (X28b), entity patch at L_e = 16, transfer / base / other**

| arm | image | text |
|---|---|---|
| entity_patch | 94.3 / 0.0 / 5.7 | 96.9 / 0.9 / 2.2 |
| readout:16-22 @base / @mean / @other | 57.7 / 77.1 / 59.0 | 70.5 / 81.9 / 71.8 |
| readout:23-31 @base / @mean / @other | 4.0 / 41.0 / 7.0 | 9.7 / 34.4 / 8.4 |
| entity:16-21 @base / @mean / @other | 90.3 / 89.9 / 85.0 | 93.0 / 95.6 / 92.5 |

Readout:23-31 frozen at base blocks the transfer in both conditions (4.0% / 9.7%). Freezing at @other sends 92.5%
/ 89.4% of rows to `other`, so those blocks write the answer, not just gate it.

**Crossmodal representation** (n = 336, chance top-1 1.2%), top-1 matched country, centered / ridge image->text:
resid@0 0.0 / 0.0, @4 44.0 / 27.1, @15 59.2 / 45.2, @17 81.8 / 68.8, @20 85.4 / 68.5, @25 87.2 / 71.7, @31 86.0 / 72.6;
entity@0 38.1 / 14.3, entity@8 72.6 / 34.5, entity@15 73.8 / 31.0. The residuals of the same country in the two
modalities become aligned from layer 17 (centered cosine same-minus-diff 0.60 -> 0.78 at 25).

**Crossmodal install (X28b), all arms, n = 227 per condition**

| arm | image: transfer / base_kept / other | text: transfer / base_kept / other |
|---|---|---|
| clean | 0.0 / 100.0 / 0.0 | 0.0 / 100.0 / 0.0 |
| source_clean | 100.0 / 0.0 / 0.0 | 100.0 / 0.0 / 0.0 |
| movers<-same | 12.3 / 72.2 / 15.4 | 4.8 / 85.0 / 10.1 |
| movers<-cross | 12.3 / 72.7 / 15.0 | 5.3 / 84.1 / 10.6 |
| movers<-cross:normmatch | 21.6 / 61.2 / 17.2 | 4.4 / 83.3 / 12.3 |
| movers<-cross:self | 0.0 / 97.8 / 2.2 | 0.0 / 98.7 / 1.3 |
| random10<-same | 0.0 / 98.7 / 1.3 | 0.0 / 100.0 / 0.0 |
| random10<-cross | 0.0 / 99.6 / 0.4 | 0.0 / 100.0 / 0.0 |
| mlp23-31<-same | 78.9 / 4.4 / 16.7 | 63.9 / 10.6 / 25.6 |
| mlp23-31<-cross | 73.1 / 2.6 / 24.2 | 73.1 / 10.1 / 16.7 |
| mlp23-31<-cross:self | 0.0 / 94.7 / 5.3 | 0.0 / 99.1 / 0.9 |

**mlp23-31 installs per attribute, src_hit / base_hit (n per attribute: calling_code 57, capital 72, currency 62,
language 36)**

| arm | cond | calling_code | capital | currency | language |
|---|---|---|---|---|---|
| <-cross:self | image | 0/57 | 0/72 | 0/59 | 0/27 |
| <-same | image | 53/1 | 56/6 | 44/2 | 26/1 |
| <-cross | image | 57/0 | 39/4 | 45/1 | 25/1 |
| <-cross:self | text | 0/57 | 0/72 | 0/62 | 0/34 |
| <-same | text | 57/0 | 25/11 | 46/3 | 17/10 |
| <-cross | text | 53/2 | 44/14 | 46/2 | 23/5 |
| clean | both | 0/57 | 0/72 | 0/62 | 0/36 |
| source_clean | both | 57/0 | 72/0 | 62/0 | 36/0 |

What 06b05d5 fixed: in the first run, `<-cross:self` matched base on only 25/72 capital, 42/62 currency and 15/36
language rows (image); 24/72, 47/62 and 14/36 (text). These were casing misses, not transfers. X28b reads
72/72, 59/62, 27/36 (image) and 72/72, 62/62, 34/36 (text). The same fix raised `<-cross` capital from 26 to 39/72
(image) and 0 to 44/72 (text), and language (text) from 2 to 23/36.

**Compared with Qwen** (`results/text_entity_contrast/flags_crossmodal/`): Qwen's movers carry the entity across
modalities (movers<-cross 91.7% image / 88.8% text; <-same 91.7 / 90.9). Idefics3's movers do not (12.3 / 5.3%);
there, the late last-token MLPs (23-31) carry it (73.1% both directions), and the head lists are dominated by
blocks 29-31, i.e. after the movers.

## X23: block-23 sublayer superadditivity, n = 128 (Qwen2.5-VL-7B, last_token)

cause / base_kept / other (%), `results/review_gpu/x23_block23/<attr>.json`. L = block L-1.

**language** (unhooked: source 1.6%, base 95.3%)

| L (block) | residual | attn_output | mlp_output | attn+mlp |
|---|---|---|---|---|
| 21 (20) | 1.6 / 95.3 / 3.1 | 1.6 / 95.3 / 3.1 | 1.6 / 95.3 / 3.1 | 1.6 / 95.3 / 3.1 |
| 22 (21) | 7.0 / 87.5 / 5.5 | 1.6 / 94.5 / 3.9 | 1.6 / 95.3 / 3.1 | 1.6 / 94.5 / 3.9 |
| 23 (22) | 70.3 / 23.4 / 6.2 | 2.3 / 96.1 / 1.6 | 1.6 / 95.3 / 3.1 | 5.5 / 89.8 / 4.7 |
| 24 (23) | 100.0 / 0.8 / 0.0 | 8.6 / 89.1 / 2.3 | 2.3 / 93.0 / 4.7 | 63.3 / 27.3 / 9.4 |

**capital** (unhooked: source 0.0%, base 100.0%)

| L (block) | residual | attn_output | mlp_output | attn+mlp |
|---|---|---|---|---|
| 21 (20) | 0.0 / 98.4 / 1.6 | 0.0 / 100.0 / 0.0 | 0.0 / 100.0 / 0.0 | 0.0 / 100.0 / 0.0 |
| 22 (21) | 2.3 / 93.0 / 4.7 | 0.0 / 96.1 / 3.9 | 0.0 / 100.0 / 0.0 | 0.0 / 96.1 / 3.9 |
| 23 (22) | 41.4 / 45.3 / 13.3 | 0.8 / 98.4 / 0.8 | 0.0 / 98.4 / 1.6 | 2.3 / 93.0 / 4.7 |
| 24 (23) | 75.0 / 0.0 / 25.0 | 10.2 / 70.3 / 19.5 | 3.1 / 91.4 / 5.5 | 53.9 / 15.6 / 30.5 |

**currency** (unhooked: source 0.0%, base 86.7%)

| L (block) | residual | attn_output | mlp_output | attn+mlp |
|---|---|---|---|---|
| 21 (20) | 0.0 / 85.9 / 14.1 | 0.0 / 86.7 / 13.3 | 0.0 / 86.7 / 13.3 | 0.0 / 86.7 / 13.3 |
| 22 (21) | 0.8 / 85.9 / 13.3 | 0.8 / 86.7 / 12.5 | 0.0 / 85.9 / 14.1 | 0.8 / 85.2 / 14.1 |
| 23 (22) | 19.5 / 46.1 / 34.4 | 0.8 / 76.6 / 22.7 | 0.0 / 83.6 / 16.4 | 1.6 / 71.1 / 27.3 |
| 24 (23) | 71.1 / 3.1 / 25.8 | 6.2 / 64.1 / 29.7 | 5.5 / 64.8 / 29.7 | 28.9 / 29.7 / 41.4 |

**calling_code** (unhooked: source 0.0%, base 100.0%)

| L (block) | residual | attn_output | mlp_output | attn+mlp |
|---|---|---|---|---|
| 21 (20) | 0.0 / 100.0 / 0.0 | 0.0 / 100.0 / 0.0 | 0.0 / 100.0 / 0.0 | 0.0 / 100.0 / 0.0 |
| 22 (21) | 0.0 / 90.6 / 9.4 | 0.0 / 98.4 / 1.6 | 0.0 / 100.0 / 0.0 | 0.0 / 96.9 / 3.1 |
| 23 (22) | 3.9 / 45.3 / 50.8 | 0.0 / 92.2 / 7.8 | 0.0 / 99.2 / 0.8 | 0.0 / 89.8 / 10.2 |
| 24 (23) | 5.5 / 22.7 / 71.9 | 0.0 / 89.8 / 10.2 | 0.8 / 82.0 / 17.2 | 5.5 / 44.5 / 50.0 |

Block 23 is superadditive on every attribute at n = 128: attention-only + MLP-only = 10.9 / 13.3 / 11.7 / 0.8%
vs both 63.3 / 53.9 / 28.9 / 5.5% (language / capital / currency / calling_code). N6's language triple at n = 32
was 9.4 / 0 / 75.0; it is 8.6 / 2.3 / 63.3 here. Calling_code stays near 0 under exact match because the
last-token patch reaches only the first answer token (CLAUDE.md, swap_trace); its `other` column carries the
effect (71.9% at residual L24).

## X32: the third-family gate, Pixtral-12B and Gemma-3-12B

**verify_sites** (full_image, layer L/2): Pixtral layer 20 and Gemma layer 24, every site
`all checks passed` (residual, attn_output, attn_head_output, mlp_output, mlp_hidden).

Each site also prints an informational line for the full real-source swap. At Pixtral layer 20, every site reads
`IDENTICAL -- this site/layer has no causal effect on this row at all` for both rows, although the swap
does move the logits (`patch writes: full source swap moves the logits by max|delta|=0.6016` residual,
`0.9062` mlp). Layer 20 is past Pixtral's image->text handoff (X33 stage 1 puts patch_layer at 18-19), so the
image positions no longer matter there. It is not a hook fault: checks 1-5 pass. Gemma layer 24 shows the same
for row 1 on every site except residual.

**Clean flags accuracy (VADE text match, n = 504 per attribute) and pruned test rows**

| model | calling_code | capital | currency | language | test rows kept (of 14052) |
|---|---|---|---|---|---|
| Qwen2.5-VL-7B | 99.6% | 99.8% | 86.9% | 92.5% | 13332 |
| Idefics3-8B | 72.2% | 77.2% | 78.4% | 76.0% | 10746 |
| Pixtral-12B | 69.6% | 73.2% | 72.0% | 73.2% | 10638 |
| Gemma-3-12B | 94.4% | 96.6% | 92.5% | 87.5% | 12698 |

Pruned train rows: Pixtral 24623 / 25560 / 24617 / 23730, Gemma 34183 / 34174 / 32951 / 30015 (calling_code /
capital / currency / language). Brands (hq_country): Pixtral 73.0% (test 8335 -> 5304), Gemma 75.2%
(8335 -> 6379). Verbatim:

- `[flags] accuracy: calling_code 69.6% (n=504), capital 73.2% (n=504), currency 72.0% (n=504), language 73.2% (n=504)` (Pixtral)
- `[flags] accuracy: calling_code 94.4% (n=504), capital 96.6% (n=504), currency 92.5% (n=504), language 87.5% (n=504)` (Gemma)
- `[brands] accuracy: founded_year 53.4% (n=640), hq_country 73.0% (n=640), industry 72.9% (n=635)` (Pixtral)
- `[brands] accuracy: founded_year 73.3% (n=640), hq_country 75.2% (n=640), industry 89.4% (n=635)` (Gemma)

**Decision rule.** Gemma's flags accuracy averages 92.8% vs Pixtral's 72.0%, a 20.8-point gap, outside the
~10-point margin within which Pixtral is preferred. By the rule, the full chain runs next on **Gemma-3-12B**.
X33's Gemma result below (no clear readout destination) is a caveat for that choice.

## X33: head discovery on Pixtral-12B and Gemma-3-12B

`image_head_pipeline` stages 1-3 (flags, language + capital, n = 64, text scoring, block-matched null).
`results/x15_cross_model_heads/<slug>/`.

**Pixtral-12B** (40 blocks x 32 heads)

| attribute | source_read | handoff (depth) | window | image swap | k90 | top-k90 | null@k90 mean / max |
|---|---|---|---|---|---|---|---|
| language | 100.0% | 18-31 (0.45-0.80) | 18-31 | 98.4% | 32 | 90.6% | 0.0 / 0.0% |
| capital | 98.4% | 19-32 (0.47-0.82) | 19-32 | 96.9% | not reached | -- | -- |

- top-8 heads, language: `18.20 31.11 23.25 19.22 19.21 24.9 28.13 22.4`
- top-8 heads, capital: `32.29 31.11 23.25 24.9 31.10 32.14 24.11 22.4`
- Shared by both top-8s: 31.11, 23.25, 24.9, 22.4.
- k-curve, language: top-6 78.1%, top-8 84.4%, plateau ~90% from k = 32 (= all 448 traced heads, 90.6%).
- k-curve, capital: 28.1% at k = 4, 50.0% at 16, plateau 60.9% from k = 32 (= all 448); so 90% of the swap is
  not reachable with heads in this window (the untraced blocks 33-39 still read the clean image, per phase 1c).
- Block-matched random sets read 0.0% at every k on both attributes; random-8: 0.0%.
- Shuffled-donor control: `CONFIRMED at top-8 ... (own=4.7%, donor=92.2%)` (language);
  `CONFIRMED at top-16 ... (own=10.9%, donor=60.9%)` (capital).

Warning (stage 1, language), verbatim:
`!! only 68.8% of unhooked answers match base_label (the model is wrong about many BASE items, which pruning allows): base_kept and the last-token curve are capped there, so read them relative to that floor`

**Gemma-3-12B** (48 blocks x 16 heads)

| attribute | source_read | handoff (depth) | window | image swap | k90 | top-k (all 48 traced) | null@k mean / max |
|---|---|---|---|---|---|---|---|
| language | 96.9% | 17-47 (0.35-1.00) | 44-46 | 95.3% | not reached | 3.1% (= unhooked 3.1%) | 3.1 / 3.1% |
| capital | 100.0% | 27-47 (0.56-1.00) | 44-46 | 96.9% | not reached | 0.0% (= unhooked 0.0%) | 0.0 / 0.0% |

- top-8 heads, language: `44.10 45.1 44.11 46.4 45.3 45.0 46.5 44.2`
- top-8 heads, capital: `44.10 45.1 46.4 44.11 45.3 45.0 45.2 44.2`

**Gemma's head discovery is a null.** Installing every head of the chosen window (blocks 44-46, 48 heads) at
the last token transfers nothing: the k-curve is flat at the unhooked level for every k (language 3.1%, capital
0.0%), the same as block-matched random heads. The shuffled-donor control is flat too (`ALL 48 shuffled: own= 3.1% donor= 7.8%`;
capital `own= 0.0% donor= 4.7%`).

Why: the pipeline found no read point. Stage 1 warned, verbatim:
- language: `!! last-token residual swap moves the answer off base at most 42% (floor 20%) -- no clear destination for the read`
- capital: `!! last-token residual swap moves the answer off base at most 27% (floor 3%) -- no clear destination for the read`

So read_end defaulted to the last layer (`patch_layer=17 image_end=30 read_end=48 handoff blocks 17-47` for
language; patch_layer 27, range 27-47 for capital). Stage 2 then swept every window of <= 3 blocks. **None comes
near the image swap**: the best, 44-46, reaches first-token transfer 29.6% (language) and 26.1% (capital),
against 85.2% and 60.9% for all attention blocks of the range installed together (17-47, 496 heads; 27-47, 336
heads). Stage 2's full-coverage identity holds on that metric (`first_src 85.2% vs 85.2% -> OK`; capital
60.9% vs 60.9%). The pipeline picks the best small window even when it is far from 95% of the best, and stage 3
then traces a window that carries almost nothing. Stage 2's per-block mass at the last token is largest at blocks
44-46 (|delta_dla| 24.7 / 8.6 / 17.4 for language; next 38 at 16.8 and 42 at 9.2), which is why those blocks win: they are where the change
lands, not where it is carried.

Read with Gemma-3's architecture: bidirectional attention over image tokens and a very late, diffuse transfer
(the last-token residual swap never exceeds 42%). A small head circuit like Qwen's is not found by this
procedure on Gemma at n = 64; the transfer is spread over many blocks (17-47 together carry 85%).

**Compared with Qwen and Idefics3.** Qwen's handoff is blocks 21-23 of 28 (relative depth 0.75-0.82) with k90 ~10;
Idefics3's is 16-19 + 24 of 32 (0.50-0.59, 0.75). Pixtral's window is far wider (14 blocks, 0.45-0.82), and its
language k90 is 32 heads. Its handoff starts earlier in relative depth but ends at the same place as Qwen's.
Gemma has no localized window: its readout transfer needs the whole 17-47 range (0.35-1.00), and the 3-block window
X15 picks carries nothing.

## Deviations and things to know

1. **Pod restart before batch 5.** /opt/conda's packages and the tmux server were gone. Reinstalled
   `transformers==5.16.1 accelerate scikit-learn==1.9.1 pillow numpy tqdm huggingface_hub joblib pytest matplotlib`
   and `pyvene==0.1.8 --no-deps` (into `/root/.local/workspace/python-packages`); torch stayed 2.9.1+cu130.
2. **`cd /root/VADE && git pull` failed**: `fatal: could not read Username for 'https://github.com'` (private repo,
   no credentials on the pod). VADE stayed at b8dfaf9. Nothing in batch 5 needed a newer VADE.
3. **Lane 2 restarted once.** It was first launched as `x23` alone (10:37). When e6ff556 redefined `lane2` to
   include X33, I killed it after ~3 min and relaunched it as `lane2` at 10:40. Left behind: a partial
   `logs/review_gpu/x23_block23_language_20261210_103713.log`. That run also appended into
   `logs/Qwen2.5-VL-7B-Instruct/flags/ndm/language/..._last_token_mlp_hidden_pruned/ceiling_sweep_last_token_layers21-22-23-24.log`
   (logs open in append mode), so that file starts with the aborted run's lines. `results/review_gpu/x23_block23/`
   holds only the relaunched run's output.
4. **X28 was run twice.** After lane 1's X28 (e6ff556), 06b05d5 made cross-modal scoring casing-agnostic and
   added `x28b`; it ran in tmux `lane1b` into a new `_v2` directory. The first run's outputs are kept and were
   merged in PR #2.
5. **X33 on Gemma ran in this batch** (tmux `lane1c`, launcher step `gemma`), at the user's request once lane 1
   was idle, although the runbook defers it to a later batch.
6. **HF_TOKEN.** Lane 2's environment had no `HF_TOKEN`. Gemma's gate still passed, because `HF_HOME=/root/hf_home`
   holds the token file from `hf auth login` (user ovindu-a); verified with `HF_TOKEN` unset (`whoami`, gated
   `config.json` download). Lane 1c's `HF_TOKEN` was set from that same file, since the shell had none to pass through.
7. **x15_summary wrote a partial Gemma summary.** Lane 2's `x33_summary_pixtral-12b` (15:30) regenerated
   `results/x15_cross_model_heads/{SUMMARY.md, gemma-3-12b-it/SUMMARY.md}` while Gemma had finished language only.
   Lane 1c's own `x33_summary_gemma-3-12b-it` regenerated them at the end with both attributes. This is how
   x15_summary.py behaves (it summarizes whatever is on disk); no result was lost.
8. **Console output.** The launcher prints `done in` only to the console, so each lane's console was teed to
   `/root/lane_console/b5_lane{1,1b,1c,2}.out` (outside the repo, not committed).
9. **`crossmodal_reps.pt`** (349 MB, X28b; also in the first run) is gitignored (`*.pt`) and not committed.
10. **Push.** `git push -u origin review-gpu-batch5` failed on the pod (`fatal: could not read Username for
    'https://github.com'`; no GitHub credentials), so the branch must be pushed and the PR opened from elsewhere.
11. **Per-stage logs** (`logs/gemma-3-12b-it/`, `logs/pixtral-12b/`, and X23's
    `logs/Qwen2.5-VL-7B-Instruct/flags/ndm/*/..._last_token_mlp_hidden_pruned/ceiling_sweep_last_token_layers21-22-23-24.log`)
    are committed separately, after the main results commit. Gitignored `*.pt` files are not committed.
