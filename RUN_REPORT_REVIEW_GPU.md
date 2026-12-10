# Run report: batch 4 (review follow-ups, X16-X31), review GPU run

Run on 2026-12-09, 11:02-21:13 UTC, on one GPU pod. Spec: `PAPER_RUNBOOK.md` §2 "Batch 4" and §3 X16-X31.
Paths are relative to the VADE-evals root unless noted.

## 0. Summary

**Scope:** per the user's decision, only session 1 and the Idefics3 lane were run. **Session 2 was
deliberately not run:** X19, X23, X24, X25, X26, X29 and X31 have no full runs. Their tiny smoke paths ran
inside `smoke` only, by agreement.

| Exp | Status | Headline |
|---|---|---|
| X16 | **done**, self-check 2 FAIL | The object-site (8/16 tokens) image entity patch starts at only 66-76% at L0, not ~100%, so the object-site L_e is not comparable. At `entity:+0-+5` the object site is far more freezable than the all-image site (flags @base transfer 13.1 vs 96.1). |
| X17 | **done** after the fix (f841d9d) | brands compose B.A 2.1 / 0.0 / 6.2 at k = 4 / 8 / 16; celebrities 12.3 / 12.3 / 25.4. compose_random is 0.0 everywhere. |
| X18 | **done**, all checks pass | With own-answer candidates, the MLP 23-26 readout edit becomes attribute-selective on celebrities: nationality cause 44.2 (X14 4.7) at iso 82.7; native_language 43.9 (X14 11.4). |
| X20 | **done**, all checks pass | The 10 movers alone match the all-84-head cut: 47.6 vs 45.1 with the question cut, 93.1 vs 92.3 without. Random 10 = 94.8. |
| X21 | **done**, all checks pass | Name-first changes almost nothing on flags (one cell: text entity@22 87.1 → 73.9). The celebrities text entity curve decays earlier. |
| X22 | **done**, all checks pass | The MLP 23-26 output is interchangeable across modalities. It carries the year attributes the movers miss (founded_year / birth_year ~97-100% vs 17-26%). |
| X27 | **done**; check 1 not verifiable here, check 2 pass | The two-wave 16-19+24 window beats every ≤3-block window on all 5 attributes. k90 = 12 / 12 / 10 / 8 / 14. brands hq_country reaches only 38.6 vs 89.5. |
| X28 | **NOT RUN** (smoke failed twice) | 0 eligible image rows. Cause: casing. Idefics3 answers image prompts in lowercase, while flags is scored against capitalised stored labels. Needs `--own_golds` in `text_entity_contrast`. |
| X30 | **done** after the fix | delta_dla routers: brands compose 2.1, celebrities 9.6, vs X13's 0.0 / 12.3. |

## 1. Environment

| | |
|---|---|
| GPU | 1x NVIDIA A100-SXM4-80GB (81920 MiB), driver 580.178.04, CUDA 13.0; compute mode Default; **MPS off** |
| Python | 3.14.6 (`/opt/conda`; the image's own CUDA torch was kept, `/opt/conda/bin` prepended to PATH) |
| torch / transformers | 2.9.1+cu130 / 5.16.1 (also torchvision 0.24.1, scikit-learn 1.9.1, pyvene 0.1.8 `--no-deps`) |
| Extra package | `matplotlib`: `import pyvene` failed on it, so only that was installed |
| VADE | `b8dfaf9` (Add freeze-to-end sweep under enrichment/) |
| VADE-evals | `04ef963` for the first pass; `f841d9d` (Fix compose_random head collision and the X28 smoke sample size) for the reruns from 17:41 UTC. Partial results committed locally as `d26bb18` on branch `review-gpu-batch4` (not pushed). |
| HF_HOME | `/root/hf_home`; both models pre-downloaded (32 GB); `PYTORCH_ALLOC_CONF=expandable_segments:True` |
| Batch sizes | `GPU=a100` profile for every real step: tec=64 compose=64 jacobian=64 route=64 ceiling=64 das=32. No OOM, no reduced batches. |

### Pre-run checks

| Check | Result |
|---|---|
| `pytest -q -rs tests/test_review_followups.py` | **16 passed** |
| `pytest -q tests/` | **578 passed, 18 skipped, 0 failed** (303 s). The 18 skips are the real-tokenizer tests for Gemma-3 (6), LLaVA-1.5 (6) and Pixtral (6), whose processors are not in the HF cache; none of those models is used in batch 4. |
| `DRY=1 run_review_gpu.sh smoke session1 idefics3` | **0 FAILED, 30 ok**. session2 was left out because it was excluded from the run. |
| `run_review_gpu.sh smoke` | **SMOKE_EXIT=0**, every "Smoke must show" item present (below). 9 parts, 0-2 min each, ~10 min total. |

Smoke must-show items (logs `logs/review_gpu/smoke_*_20261209_113048.log`):

| Item | Verbatim |
|---|---|
| X16 | `  image entity site: object = 8 of 144 image tokens`; FREEZE tables with `freeze:readout:23-26@other` rows; `freeze_rows.jsonl` (108 lines) |
| X18 | `  own nationality/nationality_prefill_v1: 6/6 items with a readout, 4 values, forced-prefix depth {0: 2, 2: 4}`; `own_answers.json` written |
| X20 | `    [check] knockout with NO keys vs clean: max \|dlogit\| = 0.00e+00`; `    [check] stacked knockout with NO keys vs clean: max \|dlogit\| = 0.00e+00` |
| X21/X22 | `  example text prompt: 'The country is France. For the country named, ...'`; rows `install:mlp23-26<-cross` and `install:mlp23-26<-cross:self` |
| X31 | `  question donor Q: text prompt (C named, asked A); E/T/base stay image runs`; `    [check] routers: read-back worst \|installed - read\| = 0.00e+00` |

## 2. Steps, lanes and wall time

Lanes were tmux sessions. Each lane's console (with the `done in` lines, which the step logs do not contain) is kept
in `/root/lane_console/<lane>.out` on the pod.

| Lane | Window (UTC) | Step | done in | Log |
|---|---|---|---|---|
| lane1 (session1) | 11:41- | x16_freeze_object_flags | 36 min | `x16_freeze_object_flags_20261209_114126.log` |
| lane1 | | x16_freeze_object_brands | 16 min | `..._brands_20261209_114126.log` |
| lane1 | | x16_freeze_object_celebrities | 13 min | `..._celebrities_20261209_114126.log` |
| lane1 | | x16_freeze_image_flags | 22 min | `x16_freeze_image_flags_20261209_114126.log` |
| lane1 | | x17_compose_brands_rk4 | 22 min | `x17_compose_brands_rk4_20261209_114126.log` (superseded, see §5) |
| lane1 | -13:39 | x17_compose_brands_rk16 | **FAILED** | `x17_compose_brands_rk16_20261209_114126.log` |
| lane2 (idefics3) | 11:41- | idefics3_prune_flags | 5 min | `idefics3_prune_flags_20261209_114126.log` |
| lane2 | | idefics3_prune_brands | 4 min | |
| lane2 | | x27_windows / x27_trace: language | 6 / 3 min | `x27_{windows,trace}_language_20261209_114126.log` |
| lane2 | | x27 capital | 6 / 2 min | |
| lane2 | | x27 currency | 6 / 2 min | |
| lane2 | | x27 calling_code | 6 / 2 min | |
| lane2 | | x27 hq_country | 6 / 3 min | |
| lane2 | -12:39 | x28_smoke_idefics3 | **FAILED** | `x28_smoke_idefics3_20261209_114126.log` |
| lane1b | 14:52-14:57 | x30_compose_dla_brands (04ef963) | **FAILED** | `x30_compose_dla_brands_20261209_145210.log` |
| laneA | 14:57- | x18_readout_own_heads | 54 min | `x18_readout_own_heads_20261209_145753.log` |
| laneA | | x18_readout_own_mlp | 93 min | `x18_readout_own_mlp_20261209_145753.log` |
| laneA | -17:40 | x20_route_movers | 15 min | `x20_route_movers_20261209_172519.log` |
| laneB | 14:59- | x21_name_first_flags | 98 min | `x21_name_first_flags_20261209_145953.log` |
| laneB | | x21_name_first_celebrities | 50 min | |
| laneB | | x22_crossmodal_mlp_flags | 16 min | `x22_crossmodal_mlp_flags_20261209_172930.log` |
| laneB | | x22_crossmodal_mlp_brands | 10 min | |
| laneB | -18:08 | x22_crossmodal_mlp_celebrities | 11 min | |
| laneC (f841d9d) | 17:41- | x17_compose_brands_rk4 | 34 min | `x17_compose_brands_rk4_20261209_174111.log` |
| laneC | | x17_compose_brands_rk16 | 22 min | |
| laneC | | x17_compose_celebrities_rk4 | 44 min | |
| laneC | -20:06 | x17_compose_celebrities_rk16 | 43 min | |
| laneD (f841d9d) | 18:58-18:59 | x28_smoke_idefics3 | **FAILED** | `x28_smoke_idefics3_20261209_185853.log` |
| laneE (f841d9d) | 20:06- | x30_compose_dla_brands | 22 min | `x30_compose_dla_brands_20261209_200634.log` |
| laneE | -21:13 | x30_compose_dla_celebrities | 43 min | |

### GPU usage

`scripts/run_review_gpu.sh` does not write `logs/paper/gpu_usage.csv`. The file in the repo is from an earlier batch
(commit 595ecb6), so this batch has **no per-lane memory or power log**. Spot readings from the hourly checks:

| Lanes | Memory used | Utilization |
|---|---|---|
| 1 | 21-33 GB | 51-100% |
| 2 | 41-52 GB | 92-100% |

The 3-lane plan was never used: session 2 was cut and the user changed step 6 to two lanes. The two-lane vs Tier-3
~1.5x question therefore cannot be answered.

Occupancy, 11:41-21:13 (9.5 h):

| Time (UTC) | Lanes |
|---|---|
| 11:41-12:39 | 2 |
| 12:39-13:39 | 1 (lane2 stopped) |
| **13:39-14:52** | **0: idle ~73 min**, waiting for a decision after the X17 failure |
| 14:57-18:08 | 2 |
| 18:08-18:58 | 1 (laneB finished unnoticed) |
| 18:58-21:13 | 1 (only x17 → x30 left to run) |

## 3. Self-checks

| Exp | # | Check | Verdict | Evidence |
|---|---|---|---|---|
| X16 | 1 | object site 8/144 (flags, brands), 16/144 (celebrities) | PASS | `image entity site: object = 8 of 144 image tokens` / `= 16 of 144` |
| X16 | 2 | object-site image `entity@L` ~100% at the earliest layers | **FAIL** | L0/L1/L2: flags 66.5/66.5/66.5, brands 72.1/70.9/70.9, celebrities 76.3/76.3/78.9 (all-image site: 100/100/100) |
| X16 | 3 | `freeze_rows.jsonl` exists; `@other` key differs from both row entities | PASS (flags) / CANNOT VERIFY (brands, celebrities) | Present on every `@other` record, on no other arm. flags: 0/2008 `other` equal base or source (rows rebuilt from `sample_pairs`; 252 rows, 4 dropped, matches the log). brands/celebrities rows come from own answers and cannot be rebuilt without the model. |
| X17 | 1 | `clean` matches X13 row for row | PASS on scored rows | Same items for every row (192 brands, 384 celebrities). On eligible-distinct rows clean is identical (C.X 100%). Clean text differs on 4/192 brands and 6/384 celebrities rows, all year answers on **unscored** rows (e.g. brands row 50 `' 2002'` → `' 1944'`, celebrities row 306 `' 1904'` → `' 1899'`). X13 ran on molab (RTX Pro 6000, batch 48), this run on an A100 at batch 64. |
| X17 | 2 | `compose_random` near 0 | PASS | 0.0% B.A in all 4 runs; read-back `compose_random: ... = 0.00e+00` |
| X18 | 1 | most items get a readout per template | PASS | nationality 221/236, occupation 236/236, native_language 236/236. Forced-prefix depth is item-level here and R7's 8% / 61% are pair-level, so they are not directly comparable: nationality 30.8% forced (1-token 5.0%), occupation 90.7%. |
| X18 | 2 | clean divergence-point accuracy > 80% | PASS | `clean divergence-point-token accuracy among candidates: nationality 92.3%, occupation 98.7%, native_language 99.2%` |
| X18 | 3 | geometry two-fold item-held-out; eval unchanged | PASS | `"folds": {"n_items": [30, 29]}`, `"measured_on": "held-out items (2-fold mean)"`; `transform gate: M=0 == clean (exact); M=I == full on 100% of rows` |
| X20 | 1 | both NO-keys lines < 1e-2 | PASS | `max \|dlogit\| = 0.00e+00` (both) |
| X20 | 2 | A@V reconstruction at the bf16 floor | PASS | 19 lines, 1.67e-03 to 1.72e-03 (P27: same range) |
| X21 | 1 | prompt starts `The country is France. For the country named,` | PASS | verbatim; celebrities: `'The person is Abraham Lincoln. For the person named, ...'` |
| X21 | 2 | text accuracy within a few points of default order | PASS | flags within 1.2 pts on every attribute. celebrities occupation +9.5 (97.6 vs 88.1), others within 3.6. |
| X22 | 1 | `install:mlp23-26<-cross:self` keeps base | PASS | T/B into image, into text: flags 0.0/98.3, 0.0/99.8; brands 0.0/98.3, 0.0/99.4; celebrities 0.0/100.0, 0.0/99.6 |
| X22 | 2 | mover arms reproduce X1/X13 within noise | PASS | flags = X1 rows exactly (0 discordant rows, max \|Δld\| ≤ 0.375); brands and celebrities within 3 pts of X13, inside the CIs |
| X27 | 1 | stage guard (source read ≥ 85%) | CANNOT VERIFY in X27 | X27 runs no layer-0 guard. X3's committed guard on the same model passed (`source_read` 0.969-1.0, `results/image_head_pipeline_Idefics3-8B-Llama3/*/*/pipeline.json`). |
| X27 | 2 | phase 3 k=0 = unhooked row | PASS (5/5) | e.g. capital `nothing patched (k=0): cause= 1.6% base_kept= 73.4%` = `unhooked: cause= 1.6% base_kept= 73.4%` |
| X28 | 1 | image and text accuracy printed and comparable to X3 | printed; partly comparable | `language 63.1% 86.9% +23.8%`. X3 image: 75.8% (VADE templates) / ~75% (controlled, hand-checked); X3 never ran text. |
| X28 | 2 | `cross:self` installs keep base | NOT RUN | crossmodal phase never reached |
| X30 | 1 | router list differs from X13 | PASS | brands `19.21 19.27 20.17 21.0 21.19 22.8 22.16 22.22` vs X13 `19.21 19.27 20.2 20.17 20.18 21.0 21.17 22.25` (4 shared); celebrities shares 4 of 8 as well |
| X30 | 2 | `clean` matches X13 | PASS on scored rows | as X17 #1 (same 4 / 6 unscored year rows) |
| X30 | 3 | `compose_random` near 0 | PASS | 0.0% B.A, read-back 0.00e+00, both entities |

## 4. Report back

### X16. Upstream freeze at matched entity sites

L_e (`summary.json` → `entity_layer`), and the entity patch alone at L_e:

| run | image L_e | text L_e | entity_patch T, image / text |
|---|---|---|---|
| object, flags | 7 | 21 | 61.6 / 96.5 |
| object, brands | 9 | 14 | 64.7 / 77.3 |
| object, celebrities | 9 | 12 | 71.1 / 82.5 |
| all-image, flags | 21 | 21 | 96.9 / 96.5 |

Object-site image `entity@L` curve (self-check 2):

| L | 0 | 2 | 4 | 7 | 9 | 12 | 15 | 19 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| flags object | 66.5 | 66.5 | 63.9 | 61.7 | 49.1 | 44.3 | 31.3 | 21.3 | 18.3 | 6.1 | 1.3 |
| brands object | 72.1 | 70.9 | 72.1 | 70.9 | 65.1 | 44.2 | 12.8 | 5.8 | 4.7 | 3.5 | 0.0 |
| celebrities object | 76.3 | 78.9 | 77.2 | 73.7 | 71.1 | 57.9 | 30.7 | 25.4 | 15.8 | 9.6 | 0.0 |
| flags all-image | 100.0 | 100.0 | 100.0 | 100.0 | 99.6 | 99.1 | 99.6 | 98.3 | 97.0 | 67.0 | 19.1 |

FREEZE tables, transfer / base_kept / other (%). Restricted per the runbook to eligible rows that carry an `other` key:

| Entity | n (image / text) | Eligible (image / text) |
|---|---|---|
| flags | 229 / 231 | same (every eligible row has a donor, so the table equals `summary.json`) |
| brands | 81 / 84 | 85 / 88 |
| celebrities | 112 / 112 | 114 / 114 |

On all-eligible rows, `summary.json` @base/@mean are within 2.7 pts of these.

| entity | cond | span | @base | @mean | @other |
|---|---|---|---|---|---|
| flags obj | image | entity:7-12 | 13.1/82.5/4.4 | 28.4/65.5/6.1 | 25.3/67.2/7.4 |
| flags obj | image | readout:23-26 | 0.9/96.5/2.6 | 29.7/21.0/49.3 | 9.2/6.6/84.3 |
| flags obj | text | entity:21-26 | 96.1/1.7/2.2 | 95.2/2.2/2.6 | 96.1/1.7/2.2 |
| flags obj | text | readout:23-26 | 1.3/93.1/5.6 | 21.2/9.1/69.7 | 8.2/6.9/84.8 |
| brands | image | entity:9-14 | 8.6/90.1/1.2 | 24.7/72.8/2.5 | 19.8/74.1/6.2 |
| brands | image | readout:23-26 | 9.9/90.1/0.0 | 43.2/32.1/24.7 | 23.5/17.3/59.3 |
| brands | text | entity:14-19 | 58.3/32.1/9.5 | 66.7/22.6/10.7 | 63.1/25.0/11.9 |
| brands | text | readout:23-26 | 7.1/91.7/1.2 | 46.4/26.2/27.4 | 15.5/10.7/73.8 |
| celebs | image | entity:9-14 | 30.4/65.2/4.5 | 56.2/39.3/4.5 | 40.2/49.1/10.7 |
| celebs | image | readout:23-26 | 8.0/90.2/1.8 | 43.8/34.8/21.4 | 24.1/8.9/67.0 |
| celebs | text | entity:12-17 | 48.2/46.4/5.4 | 68.8/27.7/3.6 | 63.4/29.5/7.1 |
| celebs | text | readout:23-26 | 5.4/94.6/0.0 | 53.6/22.3/24.1 | 15.2/5.4/79.5 |
| flags all-img | image | entity:21-26 | 96.1/0.4/3.5 | 96.9/0.0/3.1 | 96.9/0.0/3.1 |
| flags all-img | image | readout:23-26 | 1.7/91.7/6.6 | 38.0/7.9/54.1 | 9.6/6.1/84.3 |

Flags `entity:+0-+5`, image condition, object site (spans 7-12) vs all-image site (spans 21-26), n = 229:

| value | object T | all-image T | Δ | object B | all-image B |
|---|---|---|---|---|---|
| entity_patch | 61.6 | 96.9 | −35.3 | 36.7 | 0.0 |
| @base | 13.1 | 96.1 | −83.0 | 82.5 | 0.4 |
| @mean | 28.4 | 96.9 | −68.5 | 65.5 | 0.0 |
| @other | 25.3 | 96.9 | −71.6 | 67.2 | 0.0 |

The two sites sit at different L_e (7 vs 21), and the object-site patch itself is weak (61.6), so this is not a
matched comparison (self-check 2).

### X17 and X30. Composition off flags

Eligible-distinct rows; % of rows answering each label. X13 = `results/x11_hold_checks/full/raw/x13_compose_<e>/`
(k = 8, ranked by delta_resid).

| entity | run | routers | n | routers C.A | compose B.A | compose_random B.A | movers B.X | clean C.X |
|---|---|---|---|---|---|---|---|---|
| brands | X17 k=4 | 19.27 20.17 20.18 21.0 | 48 | 35.4 | 2.1 | 0.0 | 39.6 | 100.0 |
| brands | X13 k=8 (delta_resid) | 19.21 19.27 20.2 20.17 20.18 21.0 21.17 22.25 | 48 | 12.5 | 0.0 | 0.0 | 39.6 | 100.0 |
| brands | X17 k=16 | 19.21 19.27 20.1 20.2 20.17 20.18 21.0 21.14 21.17 21.19 21.25 22.8 22.22 22.24 22.25 22.27 | 48 | 54.2 | 6.2 | 0.0 | 39.6 | 100.0 |
| brands | **X30 k=8 (delta_dla)** | 19.21 19.27 20.17 21.0 21.19 22.8 22.16 22.22 | 48 | 45.8 | 2.1 | 0.0 | 39.6 | 100.0 |
| celebrities | X17 k=4 | 19.21 20.17 20.18 21.0 | 114 | 38.6 | 12.3 | 0.0 | 47.4 | 100.0 |
| celebrities | X13 k=8 (delta_resid) | 19.21 20.2 20.17 20.18 21.0 21.17 21.25 22.8 | 114 | 21.1 | 12.3 | 0.0 | 47.4 | 100.0 |
| celebrities | X17 k=16 | 18.21 19.20 19.21 19.23 19.27 20.2 20.17 20.18 21.0 21.17 21.19 21.25 22.8 22.24 22.25 22.27 | 114 | 87.7 | 25.4 | 0.0 | 47.4 | 100.0 |
| celebrities | **X30 k=8 (delta_dla)** | 19.21 19.27 20.17 21.0 21.19 22.3 22.8 22.16 | 114 | 40.4 | 9.6 | 0.0 | 47.4 | 100.0 |

Ranking routers by |delta_dla| removes the k = 8 router dip (routers C.A: brands 12.5 → 45.8, celebrities
21.1 → 40.4). Composition (B.A) still stays low on both entities. The highest is celebrities at k = 16, with 25.4.

### X18. X14 refit with own-answer candidates (celebrities)

Baselines: X14 = `results/x11_hold_checks/full/raw/x14_celebrities_{heads,mlp}/`. Flags E3 = `results/readout_jacobian/flags/`
and `results/readout_jacobian/flags__mlp_hidden_b23-26/`.

Eval phase, cause / iso / final (%). n = 360 / 300 / 360 cause rows and 882 / 948 / 915 iso rows, the same as X14.

| site | target | arm | X18 cause | X18 iso | X18 final | X14 cause | X14 iso | X14 final |
|---|---|---|---|---|---|---|---|---|
| heads | nationality | clean / full | 1.9 / 63.3 | 88.4 / 40.4 | 45.1 / 51.9 | 1.9 / 61.9 | 87.7 / 40.7 | 44.8 / 51.3 |
| heads | nationality | readout | 45.3 | 59.6 | 52.4 | 57.8 | 53.3 | 55.6 |
| heads | nationality | isolated | 1.7 | 87.0 | 44.3 | 1.9 | 85.8 | 43.9 |
| heads | nationality | random | 1.9 | 86.2 | 44.1 | 1.9 | 85.6 | 43.8 |
| heads | occupation | clean / full | 0.0 / 0.0 | 72.0 / 12.9 | 36.0 / 6.5 | 0.0 / 0.0 | 69.7 / 13.1 | 34.9 / 6.5 |
| heads | occupation | readout | 0.0 | 67.8 | 33.9 | 0.0 | 66.4 | 33.2 |
| heads | occupation | isolated | 0.0 | 70.3 | 35.2 | 0.0 | 70.1 | 35.0 |
| heads | occupation | random | 0.0 | 70.2 | 35.1 | 0.0 | 69.8 | 34.9 |
| heads | native_language | clean / full | 0.3 / 85.0 | 81.1 / 38.4 | 40.7 / 61.7 | 0.8 / 85.0 | 79.7 / 38.0 | 40.3 / 61.5 |
| heads | native_language | readout | 73.1 | 66.3 | 69.7 | 82.5 | 53.1 | 67.8 |
| heads | native_language | isolated | 2.5 | 77.7 | 40.1 | 2.5 | 77.4 | 39.9 |
| heads | native_language | random | 1.7 | 78.2 | 40.0 | 3.1 | 79.1 | 41.1 |
| MLP 23-26 | nationality | clean / full | 1.9 / 60.0 | 88.4 / 25.5 | 45.1 / 42.8 | 1.9 / 59.2 | 87.7 / 25.6 | 44.8 / 42.4 |
| MLP 23-26 | nationality | readout | **44.2** | **82.7** | 63.4 | 4.7 | 84.6 | 44.6 |
| MLP 23-26 | nationality | isolated | **37.5** | 88.2 | 62.9 | 1.9 | 85.9 | 43.9 |
| MLP 23-26 | nationality | random | 1.9 | 88.4 | 45.1 | 1.9 | 89.4 | 45.7 |
| MLP 23-26 | occupation | clean / full | 0.0 / 23.7 | 72.0 / 7.1 | 36.0 / 15.4 | 0.0 / 23.7 | 69.7 / 7.5 | 34.9 / 15.6 |
| MLP 23-26 | occupation | readout | 9.3 | 69.2 | 39.3 | 5.0 | 69.6 | 37.3 |
| MLP 23-26 | occupation | isolated | 7.0 | 68.9 | 38.0 | 2.7 | 69.5 | 36.1 |
| MLP 23-26 | occupation | random | 0.0 | 71.6 | 35.8 | 0.0 | 72.0 | 36.0 |
| MLP 23-26 | native_language | clean / full | 0.3 / 78.6 | 81.1 / 21.4 | 40.7 / 50.0 | 0.8 / 78.1 | 79.7 / 21.4 | 40.3 / 49.7 |
| MLP 23-26 | native_language | readout | **43.9** | **78.0** | 60.9 | 11.4 | 78.7 | 45.1 |
| MLP 23-26 | native_language | isolated | 13.9 | 77.2 | 45.6 | 5.6 | 79.5 | 42.5 |
| MLP 23-26 | native_language | random | 0.8 | 80.0 | 40.4 | 1.1 | 78.9 | 40.0 |

Flags E3 for comparison, cause / iso:

| site | arm | capital | currency | language | calling_code |
|---|---|---|---|---|---|
| heads | readout | 93.9 / 4.1 | 56.7 / 3.5 | 89.8 / 4.4 | 55.8 / 21.8 |
| heads | isolated | 0.0 / 93.9 | 0.0 / 98.9 | 1.7 / 94.9 | 0.0 / 94.1 |
| MLP 23-26 | readout | 91.9 / 76.0 | 59.4 / 78.5 | 74.0 / 82.6 | 60.6 / 92.3 |
| MLP 23-26 | isolated | 62.5 / 91.3 | 43.9 / 94.9 | 48.0 / 94.1 | 53.9 / 94.0 |

Held-out geometry, reach. Values are own target / largest off-target, as ranges over blocks.

| site | readout own | readout off | isolated own | isolated off | random |
|---|---|---|---|---|---|
| heads 21-23, X18 | 0.797-0.869 | 0.075-0.691 (nat ↔ lang 0.53-0.69; occupation ≤ 0.23) | 0.093-0.585 | ≤ 0.036 | 0.034-0.176 |
| heads 21-23, X14 | 0.776-0.874 | 0.095-0.618 | 0.125-0.446 | ≤ 0.041 | |
| MLP 23-26, X18 | 0.686-0.895 | 0.005-0.180 | 0.461-0.855 | ≤ 0.018 | ≤ 0.005 |
| MLP 23-26, X14 | 0.741-0.932 | 0.003-0.156 | 0.568-0.905 | ≤ 0.014 | |
| flags E3 heads / MLP | 0.727-0.844 / 0.610-0.953 | 0.309-0.665 / 0.002-0.291 | 0.015-0.092 / 0.396-0.835 | ≤ 0.014 / ≤ 0.020 | |

Per-block values are in `results/review_gpu/x18_readout_own/celebrities_*/geometry.json`.

Reading: the geometry barely moves from X14. The eval changes at the MLPs: with own-answer candidates, the readout
edit at MLP 23-26 becomes attribute-selective on celebrities (cause 44 / 44 at iso 83 / 78), which is flags' E3
pattern at lower cause. At the heads the readout edit is less of a whole-entity swap than on flags (iso 60-68 vs
3.5-21.8). Occupation stays low at both sites, and its full-swap ceiling at the MLPs is only 23.7.

### X20. Same-pairs route knockout, movers only

n = 233 eligible (252 rows, `(4 dropped: golds never diverge)`).

- **+img_patch:** transfer / base_kept / other (meanLD).
- **cut only:** base_kept / other.

| readout cut (21-23) ↓ / question cut (0-27) → | off: +img_patch | off: cut only | on: +img_patch | on: cut only |
|---|---|---|---|---|
| none | 99.6 / 0.0 / 0.4 (10.62) | 100.0 / 0.0 | 95.3 / 0.0 / 4.7 (7.93) | 95.3 / 4.7 |
| 10 movers | 93.1 / 2.1 / 4.7 (8.07) | 98.7 / 1.3 | **47.6** / 1.7 / 50.6 (2.27) | 40.3 / 56.7 |
| all heads (84) | 92.3 / 1.7 / 6.0 (8.04) | 99.1 / 0.9 | **45.1** / 2.1 / 52.8 (2.20) | 41.2 / 56.7 |
| random 10 (RAND10_A) | 100.0 / 0.0 / 0.0 (10.63) | 99.6 / 0.4 | 94.8 / 0.0 / 5.2 (7.91) | 96.1 / 3.9 |

The all-heads-with-question-cut cell, `ro_blocks_noq+img_patch`, reproduces P27's `movers_noq+img_patch` exactly:
45.1 / 2.1 / 52.8, LD 2.20.

Object / background keys (movers only, no question cut), +img_patch:

| keys cut | transfer / base / other (LD) | P27 (all 84 heads) |
|---|---|---|
| object | 99.1 / 0.0 / 0.9 (10.42) | 99.1 |
| background | 97.0 / 0.9 / 2.1 (9.70) | 97.4 |

No `_obj_noq` / `_bg_noq` arms were in the spec.

### X21. Name-first text prompt

Clean accuracy (%):

| entity | attr | text X21 | text default | Δ |
|---|---|---|---|---|
| flags | capital / currency / language / calling_code | 100.0 / 91.7 / 90.5 / 98.8 | 100.0 / 92.9 / 90.5 / 100.0 | 0 / −1.2 / 0 / −1.2 |
| celebs | nationality / occupation / birth_year / native_language | 88.1 / 97.6 / 98.8 / 85.7 | 88.1 / 88.1 / 95.2 / 85.7 | 0 / +9.5 / +3.6 / 0 |

Image accuracy is unchanged, except celebrities birth_year 67.9 vs 66.7 (one item).

Text curves (entity / readout transfer), X21 / default. Baselines:
- **flags:** `results/text_entity_contrast/flags` (64 pairs, the first 64 of X21's 128 pairs). Matched rows, text n 230 vs 232.
- **celebrities:** `results/paper/x2b_tec_celebrities`. Unmatched rows, text n 269 vs 240. The unchanged image curve differs by up to 5.1 pts, so that is the noise floor.

| L | flags entity | flags readout | celebs entity | celebs readout |
|---|---|---|---|---|
| 0 | 86.1/87.9 | 0/0 | 28.3/31.7 | 0/0 |
| 4 | 100.0/99.6 | 0/0 | 84.0/86.2 | 0/0 |
| 10 | 99.1/99.6 | 0/0 | 78.8/86.2 | 0/0 |
| 12 | 99.1/99.1 | 0/0 | 71.7/85.0 | 0/0 |
| 14 | 98.7/98.7 | 0/0 | 55.4/76.7 | 0/0 |
| 16 | 98.3/98.3 | 0/0 | 45.7/66.2 | 0/0 |
| 19 | 98.3/97.8 | 0/0 | 43.5/57.5 | 0/0 |
| 21 | 96.5/96.1 | 0/0 | 27.9/37.9 | 9.3/12.1 |
| 22 | **73.9/87.1** | 3.5/0.9 | 8.9/10.8 | 30.1/37.9 |
| 23 | 17.8/20.3 | 49.1/48.3 | 0.7/0.8 | 86.6/86.2 |
| 24 | 0/0 | 94.8/94.4 | 0/0 | 99.6/100 |
| 27 | 0/0 | 99.6/100 | 0/0 | 100/100 |

Crossmodal install, movers. Values are transfer T; self is T/B. random10 ≤ 0.4 everywhere.

| run | order | n img/txt | →img same | →img cross | →img self | →txt same | →txt cross | →txt self |
|---|---|---|---|---|---|---|---|---|
| X21 flags | name_first | 464/464 | 91.8 | 92.2 | 0.0/100.0 | 91.4 | 90.7 | 0.0/100.0 |
| X22 flags | default | 464/472 | 91.8 | 92.0 | 0.0/99.6 | 90.7 | 89.0 | 0.0/99.8 |
| X21 celebs | name_first | 270/269 | 45.2 | 44.8 | 0.0/99.6 | 48.0 | 46.5 | 0.0/100.0 |
| X22 celebs | default | 244/244 | 49.6 | 51.6 | 0.0/99.6 | 52.0 | 51.6 | 0.0/100.0 |

Celebrities X21 and X22 cover different row sets (name-first drops fewer rows as `modality_mismatch`: 9 vs 35), so
the 45-vs-50 level difference is not a matched comparison. Within each run, same ≈ cross.

### X22. Cross-modal interchange at MLPs 23-26

`s/c` = paired discordant counts: rows that transfer only with the same-modality donor / only with the cross-modality donor.

| entity | into | n | MLP same | MLP cross | MLP self T/B | MLP s/c | movers same | movers cross | movers s/c |
|---|---|---|---|---|---|---|---|---|---|
| flags | image | 464 | 91.4 | 90.1 | 0.0/98.3 | 17/11 | 91.8 | 92.0 | 3/4 |
| flags | text | 472 | 89.2 | 88.8 | 0.0/99.8 | 11/9 | 90.7 | 89.0 | 12/4 |
| brands | image | 175 | 68.6 | 71.4 | 0.0/98.3 | 0/5 | 50.9 | 49.7 | 2/0 |
| brands | text | 181 | 86.2 | 80.7 | 0.0/99.4 | 12/2 | 48.6 | 49.7 | 1/3 |
| celebs | image | 244 | 69.7 | 75.8 | 0.0/100.0 | 0/15 | 49.6 | 51.6 | 3/8 |
| celebs | text | 244 | 84.0 | 79.1 | 0.0/99.6 | 13/1 | 52.0 | 51.6 | 7/6 |

Per attribute, transfer, same/cross:

| entity | attribute | →img MLP | →img movers | →txt MLP | →txt movers |
|---|---|---|---|---|---|
| brands | founded_year | 97.4/100.0 | 25.6/20.5 | 100.0/97.5 | 17.5/22.5 |
| brands | hq_country | 100/100 | 100/100 | 100/100 | 98.7/100 |
| brands | industry | 5.3/12.3 | 0/0 | 59.7/45.2 | 4.8/3.2 |
| celebs | birth_year | 96.9/100.0 | 23.1/23.1 | 100.0/98.5 | 23.1/26.2 |
| celebs | nationality | 87.1/92.9 | 91.4/95.7 | 94.3/91.4 | 97.1/91.4 |
| celebs | native_language | 91.5/95.7 | 89.4/93.6 | 95.7/91.5 | 93.6/93.6 |
| celebs | occupation | 4.8/16.1 | 0/0 | 46.8/35.5 | 0/1.6 |
| flags | currency | 74.6/71.2 | 74.6/72.0 | 69.2/69.2 | 67.5/63.3 |

The other flags attributes are ≥ 89.6 in all four arms.

The MLP 23-26 output is interchangeable across modalities. Off flags, the MLP cross-vs-same difference flips sign
with the recipient: into image, cross wins (0/5, 0/15); into text, same wins (12/2, 13/1).

### X27. Idefics3 two-wave windows

Sufficiency first_src (%), n = 64 rows:

| attribute | unhooked | image patch @16 | best ≤3-block | 16-19 | 24 | **16.17.18.19.24** | 16.24 | 16-24 (288 heads) |
|---|---|---|---|---|---|---|---|---|
| flags language | 1.6 | 87.1 | 16-17: 11.3 | 21.0 | 3.2 | **75.8** | 32.3 | 77.4 |
| flags capital | 1.6 | 82.8 | 16-18: 4.7 | 23.4 | 1.6 | **79.7** | 14.1 | 81.2 |
| flags currency | 1.6 | 95.3 | 16-18: 9.4 | 15.6 | 4.7 | **70.3** | 20.3 | 70.3 |
| flags calling_code | 0.0 | 89.1 | 16-18: 20.3 | 81.2 | 0.0 | **85.9** | 21.9 | 90.6 |
| brands hq_country | 0.0 | 89.5 | 22-24: 10.5 | 8.8 | 8.8 | **38.6** | 19.3 | 50.9 |

Phase 3 on blocks 16-19 + 24 (cause %, no image patch):

| attribute | ceiling (160 heads) | k=8 | k=10 | k=12 | k=14 | k=16 | null k=10/12/14 (mean, max of 3) | k90 |
|---|---|---|---|---|---|---|---|---|
| flags language | 76.6 | 35.9 | 39.1 | 73.4 | 73.4 | 73.4 | 4.7,4.7 / 4.7,4.7 / 4.7,4.7 | 12 |
| flags capital | 76.6 | 40.6 | 53.1 | 71.9 | 73.4 | 73.4 | 1.6,1.6 / 1.6,1.6 / 1.6,1.6 | 12 |
| flags currency | 64.1 | 54.7 | 60.9 | 59.4 | 57.8 | 54.7 | 0.0 ×3 | 10 |
| flags calling_code | 85.9 | 87.5 | 87.5 | 85.9 | 85.9 | 85.9 | 0.0 ×3 | 8 |
| brands hq_country | 37.5 | 23.4 | 26.6 | 23.4 | 39.1 | 39.1 | 3.1,3.1 / 3.1,4.7 / 2.6,3.1 | 14 |

k90 is measured against this window's own ceiling, which is below the image patch.

Phase 4:

| Attribute | Verdict |
|---|---|
| language | `CONFIRMED at top-12` |
| capital | `CONFIRMED at top-12` |
| currency | `CONFIRMED at top-8` |
| calling_code | `CONFIRMED at top-8` |
| hq_country | `partial: ... Best donor rate was 50.0% at ALL 160 (own=9.4%)` |

X3's late-attention `@mean` arm, read from `results/x3_idefics3/severed/*/summary.json` (no rerun). Values are
src_first / base_first / other, %.

| attribute | heads+attn[25-31] @base | **@mean** | @other |
|---|---|---|---|
| flags language | 46.9 / 35.9 / 17.2 | **78.1 / 7.0 / 14.1** | 67.2 / 7.0 / 17.2 |
| flags capital | 46.9 / 14.8 / 37.5 | **64.1 / 1.6 / 34.4** | 58.6 / 1.6 / 38.3 |
| flags currency | 75.0 / 5.5 / 23.4 | **78.1 / 3.9 / 19.5** | 75.0 / 1.6 / 26.6 |
| flags calling_code | 71.1 / 7.8 / 21.1 | **71.9 / 7.0 / 21.1** | 71.9 / 6.2 / 20.3 |
| brands hq_country (text match) | 22.7 / 68.0 / 9.4 | **48.4 / 45.3 / 6.2** | 33.6 / 43.8 / 10.2 |

### X28. Shared-circuit chain on Idefics3: NOT RUN

The smoke step `x28_smoke_idefics3` failed both times, so `x28_chain_idefics3` never started:

| Run | Code | Pairs | Log | Output (preserved) |
|---|---|---|---|---|
| 1 | 04ef963 | 4 | `logs/review_gpu/x28_smoke_idefics3_20261209_114126.log` | `results/review_gpu/smoke/x28_idefics3.n4_failed_run/` |
| 2 | f841d9d | 16 | `logs/review_gpu/x28_smoke_idefics3_20261209_185853.log` | `results/review_gpu/smoke/x28_idefics3/` |

Run 2, verbatim. Run 1 is identical except `4 pair rows (0 dropped ...)`, and text 100.0% at L16:

```
clean accuracy (VADE matcher)
  attribute        image    text     gap
  language        63.1%   86.9%  +23.8%
  15 pair rows (1 dropped: golds never diverge)
  curves 1/1

   L     image:entity   image:readout     text:entity    text:readout
   4                -               -         100.0%            0.0%
  16                -               -          88.9%            0.0%
Traceback (most recent call last):
  File "/root/VADE-evals/methods/text_entity_contrast.py", line 983, in <module>
    main()
  File "/root/VADE-evals/methods/text_entity_contrast.py", line 831, in main
    assert L_e[cond] is not None, f"{cond}: the entity-site curve never transfers; nothing to trace"
AssertionError: image: the entity-site curve never transfers; nothing to trace
```

Eligibility in run 2 (all 15 rows):

| condition | n_eligible | clean T/B/O (LD) | source_clean T/B/O (LD) |
|---|---|---|---|
| image | **0** | 0.0 / 13.3 / 86.7 (−11.11) | **6.7** / 0.0 / 93.3 (**+15.24**) |
| text | 9 | 0.0 / 73.3 / 26.7 (−12.07) | 80.0 / 0.0 / 20.0 (+15.53) |

**Cause.** This was checked in the code; the casing part is a hypothesis.
- **What the code does.** A row is eligible only if the clean and source runs' **argmax** equals the gold token. LD is measured between the two gold tokens only (`circuit_common.py:384-390`).
- **flags uses stored labels.** For flags, `text_entity_contrast` always scores against the stored, capitalised labels: `uses_own_golds(args.entity)` is called without `own_golds` (`text_entity_contrast.py:784`), and the script has no `--own_golds` option.
- **The repo documents the casing problem.** `attribute_switch_sweep.py:145-147`: *"Idefics3 answers the flags controlled prompts in lowercase (' luxembourg.' vs ' Luxembourg'), which token golds score as wrong."*
- **The pattern in the numbers.** The model's top token is the lowercase form, so it almost never matches the gold token and hits are ~0. The two capitalised gold tokens still rank correctly against each other, so LD is +15.
- **X3 hit the same thing.** On the same model it read 8/96 eligible, with clean language 12.5% (`logs/paper/x3_switch_gate_20261019_140915.log`), and was fixed with `--own_golds`. Raw X3 image answers are lowercase: `' english.'`, `' dutch.'`, `' arabic.'`.

The f841d9d change (4 → 16 smoke pairs) could therefore not help. X28 needs an own-answer gold option in
`text_entity_contrast` for the image condition. One caveat for that fix: the own-gold path's `modality_agree` filter
may then drop most rows as `modality_mismatch` if the text answers stay capitalised.

## 5. Failures, fixes and deviations

1. **X17 brands rk16 and X30 brands failed at 04ef963** with the same `compose_random` read-back error, verbatim:
   ```
       [check] compose_random: read-back worst |installed - read| = 5.50e-01        (X17 rk16)
       [check] compose_random: read-back worst |installed - read| = 1.29e+00        (X30 brands)
   AssertionError: compose_random: patch and capture address different tensors
   ```
   The random mover and random router sets shared a head: 21.10 (X17 rk16) and 22.0 (X30). That head received two
   donors' values. `random_sets` excluded the real sets but not each other. Fixed upstream in f841d9d: the routers are
   redrawn excluding the random movers, only when the two sets collide. The fix was pulled after laneA finished, and
   X17 (all 4) and X30 (both) were rerun. All read-backs are 0.00e+00.
2. **X17 brands rk4 rerun, with a backup first.** Rerunning `x17` by name rewrites `brands_rk4`. The first-run output
   was copied to `results/review_gpu/x17_compose/brands_rk4.first_run/` first. The rerun is **byte-identical**:
   `rows.jsonl` and `summary.json` match with `cmp`, as expected for a collision-free draw.
3. **X28 smoke output backed up** to `smoke/x28_idefics3.n4_failed_run/` before the 16-pair rerun.
4. **Lane changes.** Per the user, the first plan was session1 + idefics3 as two lanes, with session2 never started.
   - After the two failures, x30 / x18 / x20 / x21 / x22 were run by name, as laneA (x18 → x20) and laneB (x21 → x22).
   - The reruns ran as laneC (x17) and laneE (x30), plus laneD (x28).
   - Twice a lane's loop shell was killed so that no step could run twice while the step in flight finished: lane1b
     (x30 failed on its own at the same moment) and laneC (x17 finished normally).
5. **Environment.** `pip` was not on PATH, so the image's `/opt/conda` (with CUDA torch) was put first on PATH. `matplotlib` was installed so that `import pyvene` works.
6. **Tracked logs appended, not overwritten.** X27 appended to 5 tracked `logs/Idefics3-8B-Llama3/.../head_window_sweep_patch16*.log` files: +60/+61 lines each, 0 removed.
7. **Archive file list.** `find logs/Qwen2.5-VL-7B-Instruct -newer scripts/run_review_gpu.sh` would match nothing, because the 17:41 pull updated the script. The 5 Qwen files this run added (from the smoke run: the X19 head_trace log and the X25 `_x25smoke` ceiling sweeps) were listed explicitly instead.
8. **Partial commit.** `d26bb18` on local branch `review-gpu-batch4` holds the results finished by 17:50, without `.pt` files. Not pushed. Later results are not committed.

## 6. Unexpected, quoted from the logs

- **X16, one row dropped in FREEZE** in flags (both runs) and brands: progress goes `  freeze 4/6` → `  freeze 6/6`.
  The skipped chunk had a single row, and the `len(chunk) < 2` guard skips it. The rows are flags row 110 (capital)
  and brands row 36 (founded_year), so curves n_eligible 230 vs freeze 229.
- **X16 brands has few rows:** `89 pair rows (dropped: {'no_label': 0, 'same_label': 26, 'model_wrong': 64, 'no_divergence': 0, 'modality_mismatch': 13})`.
- **X18 rows skipped:** `--gold own: 60/2832 probe rows have no divergence-point readout (answer is a prefix of another value, or no other value) and are skipped`.
- **X18 low coverage:** `own nationality/nationality_prefill_v2: 44/59 items with a readout`.
- **X18 clean vs X14 clean.** Clean generations differ on 131 / 3765 rows. The X18 heads and MLP runs agree with each other exactly; X14 ran on molab.
- **X21 celebrities row filtering:** `270 pair rows (dropped: {'no_label': 0, 'same_label': 81, 'model_wrong': 152, 'no_divergence': 0, 'modality_mismatch': 9})`. The default order drops 38 as `modality_mismatch`.
- **X22 row sets.** X22 picked different rows from X13 under the same config (brands `model_wrong` 120 vs 125, `modality_mismatch` 29 vs 25), so its row counts match `results/paper/x2b_crossmodal_*` instead. `rows.jsonl` is 0 bytes in all three X22 dirs (crossmodal-only run; same as X1).
- **X27, phase 1c identity diverges** on all five attributes, as expected for a window missing blocks:
  `the image-patched run: 29.349%   <-- the identity; must be ~0` /
  `-> diverges, and --blocks is missing downstream block(s) [20, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31], ...` (capital).
- **X27, zeroing all 160 traced heads does not cut the read**, except on calling_code. `image patch + ALL 160 heads ZEROED: cause=` reads:

  | Attribute | cause |
  |---|---|
  | capital | 73.4% |
  | language | 48.4% |
  | currency | 93.8% |
  | calling_code | 12.5% |
  | hq_country | 57.8% |

  So the untraced blocks carry the image too.
- **X27 hq_country, phase 3 is non-monotone:** k=12 gives 23.4 < k=10's 26.6, and k=14 gives 39.1 > the 160-head ceiling of 37.5.
- **Idefics3 warnings, every run:** `[transformers] Model config: pad_token_id must be \`None\` or an integer within the vocabulary (between 0 and 31999), got 128002.` and `Ignoring clean_up_tokenization_spaces=True for BPE tokenizer`.
- **Harmless warnings everywhere:** the HF unauthenticated-requests notice and pyvene's `nnsight is not detected` / `torch.tensor(sourceTensor)` UserWarning.
- No OOM, and no crash other than the self-check failures above.

## 7. Package

`/root/review_gpu_results.tgz` contains:
- this report;
- `results/review_gpu/`, including the gitignored `readout_fit.pt` and `crossmodal_reps.pt`;
- `logs/review_gpu/`;
- the 5 new Qwen logs;
- `logs/Idefics3-8B-Llama3/`;
- `../VADE/models/Idefics3-8B-Llama3/` (idefics3_prep ran).
