# Paper runbook: experiments for the final paper

Instructions for the session running on the GPU pod. This file is a queue: experiments are
added over time (section 3) and run together in one batch. `PAPER_TODO.md` says *why* each
one is needed; this file only says what to run, what must hold, and what to report.
`CLAUDE.md` explains every script.

## Ground rules

- **Do not edit anything under `methods/`, `tests/` or `scripts/`, and do not change any
  hyperparameter, head list, layer or row count.** A failed self-check is evidence; patching
  the code to make it pass destroys it. Stop that step, record what happened, and report.
- **The one allowed change:** if a step runs out of GPU memory, rerun just that step by name
  without `GPU=a100` (section 2), and record that you did.
- Never delete or overwrite anything under `results/` or `logs/` that existed before you
  started. Every step below writes to its own directory.
- **Never edit, commit or pull-modify code in `../VADE`.** It is a separate benchmark repo and is
  used as-is. The only writes there are new output files under `../VADE/models/<model slug>/`
  (accuracy predictions, pruned tuples), as for every earlier model.
- Do not `git commit` or `git push` unless the user says to.
- If something is ambiguous, stop and ask the user. Do not guess.

## 1. Setup and checks

If the pod is new, do `GPU_RUNBOOK.md` section 1 (clone both repos side by side under
`/workspace`, `HF_HOME`, pip install, `pyvene --no-deps`). On an existing pod:

```bash
cd /workspace/VADE-evals && export HF_HOME=/workspace/hf_home PYTORCH_ALLOC_CONF=expandable_segments:True
git pull
python -c "from huggingface_hub import snapshot_download as d; d('HuggingFaceM4/Idefics3-8B-Llama3')"   # ~17 GB, X3
python -c "from huggingface_hub import snapshot_download as d; d('llava-hf/llava-1.5-7b-hf')"            # ~14 GB, X4
python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
python -m pytest -q -rs tests/            # expect 0 failures and 0 skips (both tokenizers now cached)
```

Off-pod (2026-10-21, CPU, torch 2.14.1, transformers 5.16.1, with LLaVA's tokenizer/processor files
cached but no weights): 487 passed, 8 skipped. The skips are the Idefics3 real-tokenizer tests, which need
the download above. If any test fails on the pod, stop and report it
verbatim. A failure in `test_idefics3_adapter.py` blocks X3, one in `test_x2b_entities.py` blocks
X2b, one in `test_head_cross.py` blocks the X2 rerun, and one in `test_llava_adapter.py` blocks X4.
The other lanes may still run.

**X4's six real-processor tests passed off-pod** (2026-10-21, real tokenizer and processor, no weights).
They check:
- the chat template and that it writes no BOS, with exactly one added;
- 576 contiguous image tokens;
- `tokenize_template` / `encode_image` matching `build_inputs`;
- an unresampled 336 px canvas;
- the assistant-header and phrase columns;
- the controlled router prompts differing in exactly one column (each field word is one Llama-2 token);
- the `entities.build_batch` path.

VADE's unmodified accuracy-sweep call was also checked: one BOS and 576 image tokens per row. On the pod
the six must still show as PASSED, not skipped.


## 2. Batch 4 (next): X16-X31, the review follow-ups (independent of batch 3)

The GPU half of PAPER_TODO §10 (R9-R22, from `analysis/paper_review_2026_12_02/REPORT.md`). One launcher,
`scripts/run_review_gpu.sh`, one function per X-step, every output under `results/review_gpu/`, logs in
`logs/review_gpu/`. Seven steps needed new code, all off by default so earlier runs are unchanged:

| ID | Experiment | PAPER_TODO | Step | New code |
|---|---|---|---|---|
| X16 | Upstream image-vs-text freeze, object-only image site, `@other` | R9 (P0) | `x16` | `text_entity_contrast --image_entity_site object`, `--freeze_values ... other`, `freeze_rows.jsonl` |
| X17 | Composition off flags at router_k 4 / 16 | R10 (P0) | `x17` | none |
| X18 | X14 refit with own-answer candidates (celebrities) | R11 (P0) | `x18` | `readout_jacobian --gold own` |
| X19 | Necessity of common10 vs where the entity enters (L14-21) | R12 (P1) | `x19` | none |
| X20 | Same-pairs route knockout restricted to the 10 movers | R13 (P1) | `x20` | `route_knockout` `#heads` part suffix |
| X21 | Name-first text prompt: curves + crossmodal | R14 (P1) | `x21` | `text_entity_contrast --text_order name_first` |
| X22 | Cross-modal interchange at last-token MLPs 23-26 | R15 (P1) | `x22` | `text_entity_contrast --crossmodal_mlp 23-26` |
| X23 | Block-23 sublayer superadditivity, n=128 | R16 (P1) | `x23` | none |
| X24 | Full-coverage head_trace (blocks 21-27) | R17 (P1) | `x24` | none |
| X25 | Layer-28 cells on post-fix code; `seq:before` per token | R18 (P1) | `x25` | none |
| X26 | vrh clean arm at batch 1 vs 16; DBM MLP masks at mask_lr 1e-2, 2 seeds | R19 (P2) | `x26` | none |
| X27 | Idefics3 two-wave windows + k = 10/12/14 | R20 (P0) | `x27` | none |
| X28 | The shared-circuit chain on Idefics3 | R21 (P0) | `x28` | none |
| X29 | Nested discovery: window chosen on train; 100-draw null | R22 (P1) | `x29` | none |
| X30 | Composition off flags, routers ranked by \|delta_dla\| (answer axis) | R10b (P0) | `x30` | `circuit_compose --router_rank delta_dla` |
| X31 | Cross-modal ROUTER interchange: text question donor into image runs | R15b (P1) | `x31` | `circuit_compose --question_donor text` |

Not here: R19's year DAS (a VADE-side change, never made from this repo), and R19's DBM at residual L16
(X26 runs DBM at MLPs 23-26 instead, where the full-swap ceiling is known to be live).

**Steps** (one A100 / RTX Pro 6000; Qwen steps and Idefics3 steps can share the card as two lanes):

```bash
tmux new -s review
cd /workspace/VADE-evals && export HF_HOME=/workspace/hf_home PYTORCH_ALLOC_CONF=expandable_segments:True
git pull
python -m pytest -q -rs tests/test_review_followups.py      # 16 passed, 0 skipped
python -m pytest -q tests/test_tier1_circuit.py tests/test_tier3_route.py tests/test_x2b_entities.py tests/test_crossmodal.py
DRY=1 bash scripts/run_review_gpu.sh smoke session1 session2 idefics3   # 0 FAILED; validates every command
bash scripts/run_review_gpu.sh smoke                        # every new code path on the real model, tiny sizes
GPU=a100 bash scripts/run_review_gpu.sh session1            # lane 1: X16 X17 X30 X18 X20 X21 X22 (P0 first)
GPU=a100 bash scripts/run_review_gpu.sh idefics3            # lane 2: X27 X28 (prunes Idefics3 tuples if absent)
GPU=a100 bash scripts/run_review_gpu.sh session2            # after lane 1: X31 X19 X23 X24 X25 X26 X29
```

Any step reruns alone by name (`GPU=a100 bash scripts/run_review_gpu.sh x20`). Steps that write a JSON per
row group resume; the others rerun from the start into the same directory.

**Smoke must show** (else stop and report): X16 smoke prints `image entity site: object = 8 of 144 image
tokens` and a FREEZE table with `@other` rows, and writes `freeze_rows.jsonl`; X18 smoke prints
`own nationality/...: N/6 items with a readout` with N >= 2 and writes `own_answers.json`; X20 smoke prints
`[check] knockout with NO keys vs clean` and `stacked knockout with NO keys` both < 1e-2; the X21/X22 smoke
prints an example prompt starting `The country is` and a CROSSMODAL install table with `install:mlp23-26<-cross`
and `install:mlp23-26<-cross:self` rows; X31 smoke prints `question donor Q: text prompt` and a
`[check] routers: read-back worst` line < 1e-2.

**Time (rough, A100, from Tier-3 step times; smoke prints the real minutes):** session 1 ~13-15 h
(X17 and X30 composition are the longest, ~1-1.5 h per run), session 2 ~18-22 h (X19, X26, X29 ~4-5 h each),
idefics3 ~6-8 h. ~40-45 GPU-hours serial; three lanes gave ~1.5x before, so about a day of wall time. If
session 2 must be cut, drop X29's null first, then X25's per-token run.

## 2. Batch 3 (queued): X4, LLaVA-1.5-7B

| ID | Experiment | PAPER_TODO item | Steps | Lane |
|---|---|---|---|---|
| X4 | LLaVA-1.5-7B: movers, routers, MLP lookup, plus X1's crossmodal swap | §0 non-Qwen model | `x4` (= `scripts/run_x4_llava.sh all`) | 1 |

X4 is one dependent chain: gate → prep → pipeline → overlap → depth → routers → severed → crossmodal.
It is a single lane. Running it beside anything else is fine memory-wise: Idefics3, a model of the same
size, peaked at roughly 25-35 GB alone in batch 2.

**Steps:**

```bash
tmux new -s paper3
cd /workspace/VADE-evals && export HF_HOME=/workspace/hf_home PYTORCH_ALLOC_CONF=expandable_segments:True
python -m pytest -q -rs tests/test_llava_adapter.py tests/test_prompt_styles.py   # 20 + 4 passed, 0 skipped
bash scripts/run_paper.sh smoke3                         # every X4 stage at tiny size on the real model
GPU=a100 bash scripts/run_paper.sh b3_lane1              # X4 in full
```

If you need to stop partway, each X4 stage can be rerun alone:
`GPU=a100 bash scripts/run_x4_llava.sh <step>`, where step is gate, prep, pipeline, overlap, depth,
routers, severed or crossmodal.

**If an automatic window misfires** (as both did on X3), do NOT run the stage by hand. Rerun it through
the launcher with the override variables, so the choice is in the command line and the log:

```bash
X4_PATCH=<layer> X4_BLOCKS="<b1> <b2> ..." GPU=a100 bash scripts/run_x4_llava.sh pipeline
X4_ROUTER_PATCH=<layer> X4_ROUTER_BLOCKS="<b1> ..." GPU=a100 bash scripts/run_x4_llava.sh routers
```

Before overriding, the user must approve the window. Report both the rule's choice and the override.

**Time is not estimated.** Expect about X3's (stage 1 about 40 min, stages 2-3 about 80 min, routers about
90 min, severed about 30 min). Add about 3× for stage 1 at n=128 rows, and about 2× for the router sweep at 16
countries.

## 2a. Batch 2 (X2b, X3, X2 cross-question rerun): done 2026-10-19, RUN_REPORT_PAPER_BATCH2.md

Kept for reference.


| ID | Experiment | PAPER_TODO item | Steps | Lane |
|---|---|---|---|---|
| X3 | Idefics3-8B-Llama3: movers, routers, MLP lookup on a Llama LM | §0 non-Qwen model | `x3` (= `scripts/run_x3_idefics3.sh all`) | 1 |
| X2b | Brands, celebrities: routers, composition, text contrast + crossmodal | §0 full story | `x2b_brands`, `x2b_celeb` | 2, 3 |
| X2r | Cross-question rerun: common10, own-answer golds, entity facts only | §0 cross-question | `x2r_cross_brands`, `x2r_cross_celeb` | 2, 3 |

**Lanes.** Each lane is one dependent chain, so nothing inside a lane can run in parallel:
- X3: gate → prep → pipeline → overlap → depth → routers → severed.
- X2b, per entity: sweep → window → trace → compose → text contrast → crossmodal.

The two entities and the model are independent of each other.

| lane | runs | the chain stops early if |
|---|---|---|
| `b2_lane1` | X3 | `GATE FAILED` (accuracy < 50%); the lane exits, report the table |
| `b2_lane2` | X2b brands, then X2r brands | a step raises (set -e). A missing trace window is NOT a stop: trace and compose are skipped, the rest runs |
| `b2_lane3` | X2b celebrities, then X2r celebrities | same as lane 2 |

**Memory: this batch is heavier than batch 1, so stagger the lanes and watch.** Known peaks:
- `circuit_compose` at batch 64: 31.6 GB (Tier-3 P20);
- the cached attribute-switch engine at batch 64: 24.5 GB (P26);
- `head_swap_vade`: ~22 GB (batch 1);
- Idefics3-8B has never been run here. Its weights are ~17 GB, so expect lane 1 at 25-35 GB.

Three lanes could therefore reach ~90 GB if their peaks coincide.
- Start lane 1, wait ~15 minutes (past the gate), and read `nvidia-smi`.
- Start lane 2 and wait ~15 minutes.
- Start lane 3 only if the total is under ~45 GB. Otherwise start it when lane 1 or 2 finishes.
- If a step runs out of memory: let the others finish, then rerun that step by name without
  `GPU=a100`, and record it. For X3 the steps are `bash scripts/run_x3_idefics3.sh <step>`.

**Time is only roughly estimated.** Batch 1 ran in 70 min against an estimate of 2.5-4 h per lane, so
treat any estimate here as an upper bound. Known sizes:
- X2b's attribute-switch sweep is its largest stage: 71k generation runs for brands and 95k for
  celebrities (dry run). Tier-3 P25 did ~69k cached runs in ~45 min, so expect ~45-60 min per entity.
- The X2 cross rerun is ~1.1-2k generations per run, three runs per entity.
- X3 has no timing at all: it downloads a new model and runs the full pipeline on it.

### Steps

**1. Smoke (one window).** It covers every batch-2 step, including X3 on the real model:

```bash
tmux new -s paper2
cd /workspace/VADE-evals && export HF_HOME=/workspace/hf_home PYTORCH_ALLOC_CONF=expandable_segments:True
bash scripts/run_paper.sh smoke2
```

Check that:
- every step prints `-> [smoke_...] done` (X3's print `-> [x3_smoke_...] done`), with no traceback;
- the first line reads `head check ok: ...`;
- `x3_smoke_tests` reports 26 passed, 0 skipped.

If one entity's or X3's smoke fails, hold that lane back and run the others.

**2. Optional: MPS**, exactly as in batch 1 (section 2b, step 2).

**3. Lanes**, each in its own tmux window with the same `cd` / `export` line, staggered as above:

```bash
GPU=a100 bash scripts/run_paper.sh b2_lane1
GPU=a100 bash scripts/run_paper.sh b2_lane2
GPU=a100 bash scripts/run_paper.sh b2_lane3
```

Log the GPU in a spare window, as in batch 1:

```bash
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm \
    --format=csv -l 30 > logs/paper/gpu_usage_batch2.csv
```

**4. After the lanes:**
1. `echo quit | nvidia-cuda-mps-control`, if MPS was started.
2. Check every self-check in X2r, X2b and X3 (section 3).
3. Write the report (section 4) as `RUN_REPORT_PAPER_BATCH2.md`.

## 2b. Batch 1 (X1, X2): done 2026-10-19, RUN_REPORT_PAPER.md

Kept for reference. The lanes are now named `b1_lane1..3` (`lane1..3` still work).

### Run order: smoke, then three lanes on one A100

Everything runs through `scripts/run_paper.sh`, which logs each step to
`logs/paper/<step>_<stamp>.log` and writes results under `results/paper/`. Section 3's
per-experiment commands are what each named step runs; you do not need to type them.

| ID | Experiment | PAPER_TODO item | Steps |
|---|---|---|---|
| X1 | Mover-head content, image vs text | §2 image-vs-text convergence | `x1` |
| X2 | Brands + celebrities: mover install, cross-question, MLP lookup | §0 full story on brands/celebrities | `x2_swap_*`, `x2_cross_*`, `x2_severed_*`, `x2_score` |

### Why three lanes, and how they are balanced

The last two pod sessions (`logs/tier3/GPU_USAGE_session1.md`, `RUN_REPORT_TIER3.md` §5)
measured how these jobs use the card:
- They are **CPU-dispatch bound.** One Python core runs at 100% per job; mean power is about
  205 of 400 W.
- That makes **bigger batches the cheapest speed-up**, so every lane runs `GPU=a100` (batch 64).
- **Parallel lanes help, but not linearly.** Three lanes gave about 1.5x throughput, not 3x.
- **Memory limits the lane count.** a100-profile jobs peaked at 22-32 GB each, and three lanes
  reached 78.8 GB once. So three lanes is the ceiling; a fourth would run out of memory.

The lanes are balanced by generation count (dry runs, 2026-10-19). Celebrities' install is
2,308 generations per arm against brands' 1,394, so it is split across two lanes by head set.

| lane | steps | ~generations |
|---|---|---|
| 1 | `x2_swap_celeb_a`: celebrities clean, full_image, nat_top8, lang_top8 (+ random nulls) | ~14k |
| 2 | `x2_swap_brands` (8 arms), `x2_cross_brands` (×2 alignments), `x2_severed_brands` | ~16k |
| 3 | `x2_swap_celeb_b` (cons6, common10 + nulls), `x2_cross_celeb` (×2), `x2_severed_celeb`, `x1` | ~16k |

Expected wall time is about 2.5-4 h per lane, extrapolated from Tier-3 rates (P3: 14k
generations in 217 min at batch 16 alongside two other lanes). This is not measured. X1 sits
last in lane 3 because it is the one step with no earlier timing; if it runs long, nothing
waits on it.

### Steps

**1. Smoke (~15-25 min, one window).** It also runs the head-list check:

```bash
tmux new -s paper
cd /workspace/VADE-evals && export HF_HOME=/workspace/hf_home PYTORCH_ALLOC_CONF=expandable_segments:True
bash scripts/run_paper.sh smoke
```

Smoke numbers mean nothing. Check only that every step prints `-> [smoke_...] done`, with no
traceback, and that the first line reads `head check ok: ...`.

**2. Optional: MPS.** It lets the three lanes' kernels overlap instead of time-slicing. It is
untested on this pod. Start it only while no CUDA process is running, and skip it if the
daemon refuses:

```bash
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps CUDA_MPS_LOG_DIRECTORY=/tmp/mps
mkdir -p /tmp/mps && nvidia-cuda-mps-control -d
```

If MPS is on, export the same two variables in every lane window.

**3. Start the lanes one at a time,** each in its own tmux window (`Ctrl-b c`), with the same
`cd` / `export` line as step 1:

```bash
GPU=a100 bash scripts/run_paper.sh lane1
GPU=a100 bash scripts/run_paper.sh lane2
GPU=a100 bash scripts/run_paper.sh lane3
```

- Start lane 1, wait ~10 minutes, and read the `nvidia-smi` peak. Then start lane 2, wait
  again, then lane 3.
- Keep the total under ~72 GB. If adding a lane would pass that, wait for one to finish.
- In a spare window, log `nvidia-smi` every 30 s for the report:

  ```bash
  nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm \
      --format=csv -l 30 > logs/paper/gpu_usage.csv
  ```

- **If a step runs out of memory:**
  1. Only its lane stops (`set -e`).
  2. Let the other lanes finish.
  3. Rerun that step by name, without `GPU=a100` (e.g. `bash scripts/run_paper.sh x2_cross_celeb`).
  4. Record that you did.
- **No step resumes.** A rerun rewrites that step's own outputs from scratch. That is safe:
  every step writes only its own directory.

**4. After all three lanes finish:**

```bash
bash scripts/run_paper.sh x2_score               # CPU only, a few minutes
echo quit | nvidia-cuda-mps-control              # only if MPS was started
```

Then check every self-check in section 3 and write the report (section 4).

## 3. Experiments

### X1. Mover-head content: image vs text-named entity

**Question.** E6 showed the same heads move the entity in both conditions. Is what they
carry the same? Two parts in one run: representational (does image-run France sit nearest
text-run France, per layer and per mover head?) and causal (do text-run mover values install
into an image run, and the reverse?).

**Rerun after the fix (2026-10-19).** The first pod run crashed at the layer-0 ridge solve.
Layer 0's last-column residual is the same token embedding in every row, so the centered matrix
was all zeros and the solve was singular. The regularizer is now floored, so that layer reads
chance (self-check 5), and a test covers the case. After `git pull` and
`python -m pytest -q tests/test_crossmodal.py`, run X1 on its own:
`GPU=a100 bash scripts/run_paper.sh x1`. It overwrites only its own output directory.

**Runs as:** step `x1` (lane 3), with smoke in `smoke`. It executes
`text_entity_contrast.py --phases crossmodal --batch_size 64 --out_dir
results/text_entity_contrast/flags_crossmodal`.

Defaults: flags, 64 pairs × 4 attributes, `common10` movers, batch 16, seed 0. The
representation part always uses all 84 countries × 4 attributes.

**Self-checks** (on the full run; report each as pass/fail with the number):

1. In both install tables, `clean` transfer = 0% and `source_clean` = 100% (eligibility
   filter working). `n_eligible` should be roughly 220-240 per condition (E6 had 230/232).
2. `install:random10<-same` and `install:random10<-cross`: transfer ≤ 5%.
3. `install:movers<-cross:self` (the base country's own values from the other condition):
   base kept ≥ 85%. If it is far lower, foreign-modality vectors break the run on their own,
   and every cross arm is uninterpretable. Report it prominently.
4. `install:movers<-same` is in the same range as E6's `install:image_movers` (87-91%). E6
   installed entity-patched values, this run installs clean source values, so a few points'
   difference is expected; more than ~15 points is not.
5. In the representation table, `resid@0` top-1 ≈ chance (≈1.2% for 84 countries). The
   last column is the same token in every prompt there, so anything above chance is a bug.

**Outputs:** `summary.json` (`crossmodal.representation`, `crossmodal.install`),
`crossmodal_rows.jsonl` (per-row install records), `crossmodal_reps.pt` (all captured
vectors, for CPU re-analysis; gitignored, so copy it off the pod).

**Report back:**
- Both install tables as printed.
- The representation table's resid curve (layers 0-27), the entity curve, and the mover
  rows.
- The first layer where `resid` ridge top-1 exceeds 50%: "where the image run becomes the
  text run".

**How to read it:**

| result | reading |
|---|---|
| cross ≈ same | the moved payload is modality-invariant |
| cross low, normmatch recovers it | same direction, different scale |
| cross low, self also breaks | the two conditions' mover spaces are incompatible |

### X2. Brands and celebrities: the parts of the story that run today

**Question.** Does the flags story hold on two more entities? This covers the three pieces
whose scripts already support them: the continuous mover install (VADE-scored),
cross-question patching (do the movers carry the entity rather than the asked attribute?),
and MLP freezing on the attributes not yet covered. Routers, composition and the text
contrast need code first (X2b, section 5).

Already done, so do not rerun: `head_severed` on brands/hq_country and celebrities/
nationality + native_language (`results/head_severed/*__gold-own`), and
`head_vocab_projection` on both entities.

**Runs as** (section 2 assigns them to lanes):

| step | runs | output under `results/paper/` |
|---|---|---|
| `x2_swap_brands` | `head_swap_vade` on brands: hq_top8, cons6, common10 (heads + random nulls), clean, full_image | `x2_swap_brands/` |
| `x2_swap_celeb_a` | the same on celebrities: nat_top8, lang_top8, clean, full_image | `x2_swap_celebrities_a/` |
| `x2_swap_celeb_b` | celebrities: cons6, common10 (heads + random nulls) | `x2_swap_celebrities_b/` |
| `x2_cross_brands` / `x2_cross_celeb` | `head_cross`, 64 pairs, seed 0, `--align matched` and `step0` | `x2_cross_*/cross_n64_<align>.jsonl` |
| `x2_severed_brands` | `head_severed --gold own`: founded_year, industry | `x2_severed_brands_year_industry/` |
| `x2_severed_celeb` | `head_severed --gold own`: occupation, birth_year | `x2_severed_celebrities_occ_year/` |
| `x2_score` | VADE `score.py` for every install arm × attribute, on the pruned tuples (CPU) | `x2_swap_*/scores/<arm>/<attribute>/` |

Settings shared by these steps:
- `--limit_pairs 128` for the installs.
- `--patch_layer 19` for `full_image`: both entities' image plateau ends there, and the
  default 21 under-reads them.
- Severed flags as in the committed E7 runs: n=128, freeze values base / mean / other, MLP span
  22-27, singles 23-26, attention 24-27.
- Brands cross-question stays at seed 0 with n ≤ 64. Larger samples draw AIRBUS, which has no
  `industry` label and crashes `head_cross` (fix G, section 5).
- **Random nulls differ from a single run.** Each install step draws its random-head nulls from
  its own seed-0 RNG, so the celebrities nulls are not the ones a single combined run would draw.

Head sets come from `results/image_head_pipeline/<entity>/<attr>/head_trace_*.json`
(`phase1_ranked[:8]`). The launcher refuses to run if they drift from:

| set | heads |
|---|---|
| brands hq_country (BH) | `23.3,21.4,22.17,23.4,23.6,22.15,23.17,21.1` |
| celebrities nationality (CN) | `23.3,22.17,23.4,23.6,21.4,22.15,21.5,21.1` |
| celebrities native_language (CL) | `22.17,23.4,21.1,23.6,23.3,22.19,22.15,19.6` |
| cons6 | `21.1,22.15,22.17,23.3,23.4,23.6` (shared by all three) |

**Self-checks:**

0. Every step prints `head check ok: ...` (the launcher exits otherwise).
1. Install: `random_heads_*` cause ≤ 5% on every attribute; `clean` cause ≈ 0.
2. Install: `full_image` cause ≥ 70% on hq_country, nationality and native_language (the
   pipeline's own image-swap ceiling there was 90-100%).
3. Cross: each run prints its cells and a self-patch control. Self-patch must keep ≥ 85% of
   the base answer (flags read 91.8-93.4%).
4. Severed: every run prints `self-checks: {... 'identity': 'bit-exact' ...}`. Anything
   else: stop that run and report.
5. If any step raises `KeyError` on an item or attribute, report it verbatim; do not
   change the seed or sample size to dodge it.

**Outputs:** `results/paper/x2_*` (table above).

**Report back:**
- Per entity × attribute × arm: cause / iso / final from the score summaries.
- Each cross run's cell table, matched and step0 side by side, next to flags' R11 (81.2% same
  question, 65.1% donor asked another question).
- The severed tables for the four new attributes.
- One line on whether the category attributes (industry, occupation) behave like entity
  facts or like the animals category traits (P14).

### X2r. Cross-question rerun on brands and celebrities (own-answer golds, common10)

**Question.** Is the moved payload the ENTITY rather than the asked attribute on brands and celebrities,
as on flags? Base A is asked Q1 and donor B is asked Q2; is the answer B's answer to Q1? Batch 1's X2
run could not say, for three reasons:
- it scored against stored lowercase labels, so the self cell read 81%, not 100%;
- it used each entity's top-8, which installs far worse than common10 (62% vs 96% on brands);
- it averaged over attributes the movers do not carry (years, industry, occupation).

A per-attribute rescore of those rows, by hand, gave same question 39-61% and another question
6-38%, against flags' 81% / 65%. That is too confounded to quote.

**What is new in the code:** `head_cross --gold own` and `--q1_attributes`.
- `--gold own` first generates the model's own unhooked answer for every (item, question) a row
  needs. It keeps an answer only if VADE's matcher accepts it against the stored label, then
  classifies by normalized exact match.
  - Rows whose four golds are not all valid are `excluded`.
  - CONTENT SHIFT is reported per base question, on INFORMATIVE rows only: base and donor answer
    Q1 differently.
  - Each row also stores `label_stored`, the old scoring, for comparison.
- `--q1_attributes` restricts the base question to the entity facts. The donor still asks every
  question, so the `both` cell survives.

**Runs as** (`results/paper/x2r_cross_*/`):

| step | runs |
|---|---|
| `x2r_cross_brands` | common10, base question hq_country, n=256 pairs, `--align matched` and `step0`; plus brands' top-8 (matched) for comparison with batch 1 |
| `x2r_cross_celeb` | the same with nationality + native_language, n=128 pairs |

**Self-checks:**
1. `self` cell: base_q1 ≥ 99%. With own golds the self-patch is an exact identity (batch 1 showed
   640/640 rows reproducing the clean answer).
2. The `own answers matching the stored label` line prints for every attribute. Report it
   verbatim; it sets how many rows survive.
3. Informative rows in the per-question table: n ≥ 60 in the `flag` column for each base question.
   Fewer: report it and say the CI is wide.
4. `question` cell: moved to A's answer to Q2 at ≤ 5% (flags 0.0%).

**Report back:**
- each run's 4-way cell table;
- the per-base-question table (same / another / shift), matched and step0 side by side, next to
  flags R11 (81.2 / 65.1, shift −16.1; step0 removes most of it);
- common10 vs top-8 at matched;
- the `excluded` count.

**How to read it:**

| result | reading |
|---|---|
| same ≈ another (shift ≈ 0 under step0) | entity, not attribute, as on flags |
| large shift that survives step0 | question-conditioned content on these entities |
| low "same" even with common10 | the movers carry less of these entities at the answer column |

### X2b. Brands and celebrities: routers, composition, text contrast

**Question.** The rest of the flags story, on two more entities:
- **Routers:** do router heads in blocks ~19-21 carry *which attribute was asked*? (Attribute-switch
  sweep → `attr_head_trace`.)
- **Composition:** do movers from one run and routers from another compose into an answer neither
  run produced? (`circuit_compose`.)
- **Text contrast:** does the entity arrive later when shown than when named, and do the same mover
  heads carry it in both conditions? (`text_entity_contrast`, plus `crossmodal` as in X1.)

**What is new in the code (read before judging any number):**
- **Controlled prompts.** Each entity has its own controlled prompt (`attribute_switch_sweep.ENTITY_SPECS`):
  - one instruction defining every field word;
  - `Report the <field> of this brand|person.`;
  - the `Answer:` prefill.

  Field words are one token each (brands: country / year / industry; celebrities: country /
  profession / year / language), so prompts differ in exactly one column.
- **Own-answer golds.** Labels are stored lowercase and the model adds articles, so golds are the
  model's own clean answers under these prompts, kept only where VADE's matcher accepts them
  against the stored label. Consequences:
  - the sweep runs only the baselines on rows the model gets wrong;
  - `attr_head_trace` drops those rows before phase 0, so phase 0 reads ~100%;
  - the text contrast keeps a pair only if the image-run and text-run answers agree up to the
    divergence token.
- **Year answers** tokenize as `['Ġ', '1', '9', '6', '1']`, like flags' calling codes. A year donor's
  `donor_first` therefore only says "a number was started":
  - in the sweep, read `donor_full` for year donors;
  - in `attr_head_trace`, whose scorer reads at most 3 answer tokens, even `full` covers only the
    century.
- **The trace window is not chosen by hand.** `attribute_switch_report.py --window` applies a fixed rule
  to the sweep (it reproduces flags' patch_layer 15, blocks 15-22). The launcher evals the
  `PATCH=... BLOCKS="..."` line it prints. If there is no window, trace and compose are skipped and
  the lane continues.

**Runs as** `x2b_brands` / `x2b_celeb` (`scripts/run_paper.sh`'s `x2b_entity`), each with the entity's
own traced mover top-8 (BH / CN). Output goes to `results/paper/x2b_*_<entity>*`:

| stage | brands | celebrities |
|---|---|---|
| attribute-switch sweep (`--sites residual attention --scopes earlier_text last_token --block_spans --attention_spans 3 --execution cached`) | 24 items | 16 items |
| report + window (`--window`) | | |
| `attr_head_trace` at that window | 128 items | 84 items |
| `circuit_compose` (own movers + own routers) | 64 items | 64 items |
| `text_entity_contrast` (all phases), then `--phases crossmodal` | 128 pairs | 128 pairs |

`--n_pairs 128` (flags used 64), because own-answer rows lose more pairs to a shared label (61 of 128
brands are US-headquartered), a wrong answer, or image/text disagreement.

**Self-checks** (per entity; report each as pass/fail with the number):

1. Sweep report: the `self` control's base_kept ≥ 0.99 and `paraphrase` ≥ 0.97 (flags: 0.9998 /
   0.9977). Eligible rows should be ≥ 50% of the rows with baselines. Report the per-attribute
   clean-accuracy line verbatim either way.
2. Sweep report: `--window` printed a `PATCH=... BLOCKS="..."` line. If it raised ("no handoff" or
   "degenerate window"), the launcher prints `no trace window`; report the handoff table.
3. Trace phase 0: base and donor `first` ≥ 95% (own-answer golds; anything lower means generation
   differs between batchings). Report the `own-answer golds: kept ... dropped ...` line.
4. Trace phase 1b asserts the head patch was reached (it raises otherwise). Phase 1c's verdict line
   must be either `MATCHES` or `diverges, and --blocks omits downstream block(s)` (as on flags). Any
   other verdict: report it and do not read phases 2-4.
5. Trace phase 2: `question patch only (k=0)` first ≥ 80%; it prints a warning below 10%. Phase 3:
   `nothing patched (k=0)` equals the `unhooked` row (it prints `!!` otherwise).
6. Compose: the first batch prints `[check]` read-back and self-install lines (they assert).
   On eligible-distinct rows, `clean` ≥ 95% C.X and `compose_random` ≥ 85% C.X (flags E4: 99.1% /
   99.1%).
7. Text contrast: `curves` has `n_eligible` ≥ 100 per condition. If fewer, say so; the `rows
   (dropped: {...})` line shows why. Crossmodal: X1's self-checks 1-3 and 5 apply unchanged
   (`n_eligible` has no fixed expectation here).
8. Any `KeyError`, `AssertionError` or `ValueError`: the lane stops. Quote it verbatim.

**Report back** (per entity):
- **Sweep:** the handoff table (layer, block, question resid, last resid, last attn), the
  attention-span table and the chosen window, with flags' for comparison (crossing in blocks 17-21;
  patch 15, blocks 15-22).
- **Trace:**
  - the top-20 heads table, per-block totals, the phase 2/3 curves and phase 4's verdict line;
  - do the top-8 routers sit in blocks 19-21, as on flags?
  - how many of flags' router top-8 recur
    (`logs/attr_head_trace/flags/attr_head_trace_patch15_blocks15-22_all_text_n84.json`)?
- **Compose:** the eligible-distinct table as printed, next to flags' E4 (n=548): movers 91.8% B.X,
  routers 85.6% C.A, compose 78.8% B.A, target_window 92.2% B.A, target_complement 91.8% C.X.
- **Text contrast:** the accuracy table, the curves table, L_e per condition, the head-set transfer
  table and the freeze table; for crossmodal, X1's report-back items.

### X3. A non-Qwen language model: Idefics3-8B-Llama3

**Question.** Do movers, routers and the late-MLP lookup exist on a model whose language model is not
Qwen2.5? Idefics3-8B-Llama3's is Llama-3.1-8B (32 blocks × 32 heads). InternVL3-8B shares Qwen2.5-7B's
text stack, so it does not count. Closes PAPER_TODO §0's first item.

Every head list, trace window and freeze span is derived from this model's own runs by
`methods/circuit_windows.py`. Its rules are unit-tested to reproduce Qwen's hand-picked arguments from
Qwen's own numbers. Never pass Qwen's blocks or heads (`common10`, 15-22, 22-27) to an X3 command.

**Needs, beyond section 1:** the Idefics3 download. VADE's code is not changed. Its accuracy sweep runs
unmodified through `methods/vade_accuracy_sweep.py`, which loads it by path and injects
`--processor_kwargs` (tests: `tests/test_vade_accuracy_sweep.py`). Like E8's InternVL run, the sweep and
`prune_tuples` still WRITE their outputs (predictions, pruned tuples) under
`../VADE/models/Idefics3-8B-Llama3/`, the path every reader here expects. Those are new files only;
nothing existing in VADE changes.

**Model facts the code relies on** (checked against transformers 5.16; the offline tests assert them):
- one 364 px tile (`do_image_splitting=False`), so 169 image tokens in a 13 × 13 grid;
- `shares_object_grid = False`, so only `full_image` and `last_token` position sets are valid;
- exactly one BOS (the default processor call doubles it; the adapter asserts it does not);
- `--execution cached` is refused for non-Qwen models; every step here is serial.

**Runs as** step `x3` (lane 1), which is `GPU=a100 bash scripts/run_x3_idefics3.sh all`. Its steps run in
this order and log to `logs/paper/x3_<step>_<stamp>.log`:
- **`gate`** (~15 min): sweeps flags capital / language and brands hq_country, and needs each ≥ 50%
  accurate. On `GATE FAILED` the lane stops; report the table. The rows land in the predictions file
  `prep` resumes from.
- **`prep`:** the full accuracy sweep on flags and brands (`methods/vade_accuracy_sweep.py
  --processor_kwargs '{"do_image_splitting": false}'`), then `prune_tuples`. Output goes to `../VADE/models/Idefics3-8B-Llama3/`.
- **`pipeline`:** `image_head_pipeline --n_layers 32 --n_heads 32` on the four flags attributes and on
  brands hq_country.
- **`overlap`:** `head_overlap` *within* Idefics3. Head IDs do not transfer across models.
- **`depth`:** the handoff and mover window as a fraction of depth, next to Qwen-7B, Qwen-3B and
  InternVL.
- **`routers`:** flags only. A `--baselines_only` gate, then the residual crossover sweep (layers 1-32),
  then `attr_head_trace` on the window `circuit_windows router` picks.
- **`severed`:** `head_severed --gold own --freeze_values base mean other`, once per flags attribute
  and once for brands hq_country. Each run uses that attribute's own top-8 movers, with freeze spans
  from their deepest block.

To rerun one step after a failure: `GPU=a100 bash scripts/run_x3_idefics3.sh <step>`. To leave out a
flags attribute whose trace was voided by self-check 4:
`X3_SEVERED_ATTRS="capital language" GPU=a100 bash scripts/run_x3_idefics3.sh severed`.

**Self-checks** (report each as pass/fail with the number):

0. Smoke: `x3_smoke_tests` reports 26 passed, 0 skipped.
1. Gate: `GATE PASSED`, with the three accuracies.
2. Pruning: `stats/*_tuples_prune_summary.md` keeps ≥ 64 test cause rows for each traced attribute.
3. Pipeline: every attribute passes its own scoring guard (layer-0 `full_image` swap ≥ 85% source
   match). If one stops after stage 1, report which, with its printed `swap_trace` command. Do not
   run that command.
4. Pipeline: each `head_trace` log's phase 1c ends in `-> MATCHES.`, and there is no
   `!! k=0 differs from unhooked` line. Any other verdict voids that attribute's trace: report it,
   and rerun `severed` without it (above).
5. Routers: `ROUTER GATE PASSED` (≥ 24 of 96 rows eligible). Every `/self` arm has
   donor_first ≤ 5%. `circuit_windows router` prints no `WARNING:` lines; if it does, quote them.
6. Severed: every run prints `self-checks: {... 'identity': 'bit-exact' ...}`.
7. Only new paths under `results/x3_idefics3/`, `results/image_head_pipeline_Idefics3-8B-Llama3/`,
   `logs/image_head_pipeline_Idefics3-8B-Llama3/`, `logs/paper/` and
   `../VADE/models/Idefics3-8B-Llama3/`.

**Outputs:**
- `results/x3_idefics3/`;
- `results/image_head_pipeline_Idefics3-8B-Llama3/` (`SUMMARY.md` per entity);
- `../VADE/models/Idefics3-8B-Llama3/`. This is a separate repo; package it too.

**Report back:**
- the accuracy table;
- both pipeline `SUMMARY.md` files;
- the `depth` table (Qwen-7B's flags movers are blocks 21-23 of 28, relative depth 0.79-0.86);
- the overlap consensus table;
- the router crossover curves, `router_window.json` and `attr_head_trace`'s phase-3 curve;
- the severed tables next to Qwen's E7 / P10;
- every derived-argument line the launcher echoes (`router window ...`, `... severed args ...`).

**How to read it:**

| result | reading |
|---|---|
| movers in one window, top-8 transfer high, freezing late MLPs kills it | same circuit on a Llama LM |
| movers found but the MLP freeze leaves transfer intact | the lookup sits elsewhere in this model |
| no router crossover (warnings) | the controlled prompts do not elicit a routed read here |

### X4. LLaVA-1.5-7B: the circuit, and the cross-modal swap, on the reference VLM

**Question.** Do the three stages appear on LLaVA-1.5, the model most prior work uses?
- movers carrying the entity;
- routers carrying the asked attribute;
- a late last-token MLP lookup;

Does X1's result hold there too: are mover outputs from a text-named run interchangeable with those from
an image run? Cohen et al. and Venhoff et al. report that LLaVA resolves an image's entity too late to
reuse its language model's recall circuit, so a later or weaker circuit here is itself a finding. Closes
PAPER_TODO §0's non-Qwen item, with X3.

**Model facts the code relies on** (transformers 5.16; the offline tests assert them):
- **Language model:** Vicuna-7B (Llama-2), 32 blocks × 32 heads × 128, RMSNorm, untied bias-free
  `lm_head`, causal 1-D RoPE.
- **Image tokens:** CLIP ViT-L/14 at 336 px gives 576 image tokens in a 24 × 24 raster grid with the CLS
  token dropped. VADE's canvas is 336 × 336, the native size, so there is no resize and no tiling. Each
  token covers exactly 14 canvas px.
- **No processor kwargs:** the accuracy sweep runs VADE's script unmodified through
  `methods/vade_accuracy_sweep.py`.
- **Position sets:** `shares_object_grid = False`, so only `full_image` and `last_token` are valid.
- **BOS:** the chat template (`USER: <image>\n{question} ASSISTANT: {prefill}`) does not write BOS. The
  adapter adds exactly one, and so does `circuit_common.text_prompt` for the text-entity runs.
- **Controlled prompts (`VADE_PROMPT_STYLE=what_is`, set by the launcher):** on images, LLaVA answers
  the Qwen wording (`... Report the capital of this country.` + `Answer:`) with the country NAME. X9
  measured 0-1% accuracy, with 50-55% of answers being the name. The routers and crossmodal steps
  therefore ask `... What is the capital of this country?` with the same `Answer:` prefill:
  - image accuracy over 84 flags is 52 / 40 / 52 / 37% (capital / currency / language / calling code),
    with 0-1% name answers;
  - text accuracy is 76-95%;
  - each attribute pair still differs in exactly one token, and so does the paraphrase arm;
  - in the logit lens, the asked value is top-1 from layer 29.

  `field_prefill` (`The capital of this country is`) scored about 5 points higher, but its prefill
  differs per attribute, so it cannot be selected. `X4_PROMPT_STYLE=default` restores the Qwen wording
  for comparison. Steps that use VADE's own templates (pipeline, severed) are unaffected.

**What differs from X3's launcher, on purpose:**
- stage-1 curves at n=128 rows (`X4_N_CEIL`);
- the router sweep at 16 countries (`X4_N_ROUTER_COUNTRIES`);
- `--own_golds` on every router step;
- window overrides through `X4_PATCH` / `X4_BLOCKS` / `X4_ROUTER_PATCH` / `X4_ROUTER_BLOCKS`;
- `X4_SCORING=text` if flags' pipeline scoring guard fails on casing;
- the controlled-prompt style (`X4_PROMPT_STYLE`, default `what_is`), checked by a prompt gate in `gate`;
- a final `crossmodal` step: X1 on flags, using LLaVA's own consensus movers (heads in ≥ 3 of the 4 flags
  top-8s, or `X4_MOVERS`). It never uses Qwen's common10.

**Self-checks** (report each as pass/fail with the number):

0. `tests/test_llava_adapter.py`: 19 passed, 0 skipped, on the pod.
1. Gate: `GATE PASSED` (flags capital, flags language and brands hq_country each ≥ 50%), with the three
   accuracies. If it fails, X4 stops; report the table. That is a result: LLaVA's recognition is too
   weak for this design.
1b. Prompt gate: `PROMPT GATE PASSED`. Every attribute's image accuracy is ≥ 25% under the chosen style,
   ≤ 10% of answers name the country, and the prompts are aligned. Quote the printed line. If it fails,
   rerun `methods/prompt_style_check.py` with all styles, report its table, and stop before routers.
2. Pruning keeps ≥ 64 test cause rows for each traced attribute.
3. Pipeline: every attribute passes its scoring guard (layer-0 `full_image` ≥ 85% source match). If flags
   fails on casing, rerun the pipeline with `X4_SCORING=text` and say so.
4. Pipeline: the automatic window. Report the rule's patch layer and blocks per attribute, and whether
   phase 1c says `MATCHES` or `diverges, --blocks omits ...`. If a window is clearly off a dip, follow
   section 2's override procedure; do not run by hand.
5. Routers: `ROUTER GATE PASSED` (≥ 24 eligible rows); `/self` donor_first ≤ 5%; `circuit_windows router`
   prints no `WARNING:` (quote any that appear).
6. Severed: every run prints `identity: bit-exact`.
7. Crossmodal: X1's self-checks 1-3 and 5 (clean 0% / source 100%; random-10 ≤ 5%; self keeps base ≥ 85%;
   `resid@0` top-1 ≈ chance). Report the mover list the launcher echoes.
8. Only new paths under `results/x4_llava/`, `results/image_head_pipeline_llava-1.5-7b-hf/`,
   `logs/image_head_pipeline_llava-1.5-7b-hf/`, `logs/paper/` and `../VADE/models/llava-1.5-7b-hf/`.

**Outputs:**
- `results/x4_llava/`: smoke, prompt_style_check, head_overlap, depth.json, switch_*, router_window*.json, attr_heads,
  severed_args, severed, crossmodal_flags;
- `results/image_head_pipeline_llava-1.5-7b-hf/`, with a `SUMMARY.md` per entity;
- `../VADE/models/llava-1.5-7b-hf/`, the accuracy predictions and pruned tuples. These are new files in
  the VADE tree; package them.

**Report back:**
- **Accuracy:** the accuracy table.
- **Pipeline:**
  - both pipeline `SUMMARY.md` files;
  - the stage-1 curves, image and last-token, by layer;
  - the depth table, next to Qwen-7B's flags movers at blocks 21-23 of 28 and Idefics3's 16-24 of 32;
  - the overlap consensus table.
- **Routers:** the crossover curves, the window, `attr_head_trace` phases 2-4, and how many router heads
  overlap the movers.
- **Severed:** the tables, next to Qwen's E7 / P10 and Idefics3's X3 §4.4.
- **Crossmodal:** both install tables, and the resid / entity / per-head retrieval rows, next to X1 on
  Qwen (cross 91.7% = same 91.7%).

**How to read it:**

| result | reading |
|---|---|
| compact movers, MLP freeze kills the install, cross ≈ same | the same circuit on LLaVA, modality-invariant payload included |
| movers later or more spread than on Qwen, weak install | consistent with "too late to recall": LLaVA's entity resolves late |
| gate fails | LLaVA does not recognize these entities well enough to trace; report, do not lower the bar |

<!-- Template for the next experiment. Copy it, give it the next X-number, add its steps to
scripts/run_paper.sh (a function per step, plus the case line), add it to section 2's table,
and put each step in the lane with the fewest generations (dry-run it for the count).

### X10. Attention cut-off at the answer position (molab pilot done; full run not batched yet)

**Question.** Once the entity is in the answer position's residual, do the MLPs write the value from
that residual alone? `methods/attn_cutoff.py` stops the answer position (the last prompt token and
every generated token) from reading other positions in blocks >= L, and sweeps L:
- `attn_self`: attend only to itself;
- `attn_zero`: the attention output is removed;
- `mlp_zero`: the control, removing the MLP output instead.

It compares the answer and the logit lens with the clean run.

**Pilot result** (PAPER_TODO X10, 16 flags × 4 attributes): on Qwen2.5-VL-7B and InternVL3-8B the
answer survives with attention cut from L24 (82-88%) but not with the MLPs cut from L24 (2-24%).
LLaVA keeps 79% with `attn_zero` from L22.

**Full run, when batched** (one model per command; about 10 min each on an A100 at these sizes):

```bash
python -m pytest -q tests/test_attn_cutoff.py      # 8 passed, includes the attention-mask equivalence
python methods/attn_cutoff.py --model_id Qwen/Qwen2.5-VL-7B-Instruct --n_items 84 --layer_step 1
python methods/attn_cutoff.py --model_id OpenGVLab/InternVL3-8B-hf --n_items 84 --layer_step 1
VADE_PROMPT_STYLE=what_is python methods/attn_cutoff.py --model_id llava-hf/llava-1.5-7b-hf --n_items 84 --layer_step 1
```

Outputs go to `results/attn_cutoff/<model slug>/` (`summary.json`, `rows.jsonl`).

### XN. Title

**Question.** One or two sentences, and the PAPER_TODO item it closes.

**Smoke:**
```bash
...  2>&1 | tee logs/paper/xN_smoke.log
```

**Full:**
```bash
...  2>&1 | tee logs/paper/xN_<name>.log
```

**Self-checks:** numbered, each with a threshold.

**Outputs:** paths.

**Report back:** what to paste into the report.
-->

### X11-X14. Hold checks on molab (done 2026-10-29)

**Question.** Do the headline results hold up under the controls reviewers will ask for? The four checks are:
- mean ablation of the movers, with 10 random draws;
- the attention cut-off on every entity;
- the common10 cross-modal swap and composition on brands and celebrities;
- the head vs MLP editing contrast on celebrities.

**Run:** molab notebook `notebooks/x11_hold_checks.py` (`molab` branch). Press **1. Set up**, then **2. Run**: smoke
first, then full. A full run takes ~2.5 h on an RTX Pro 6000. New options: `vrh_ablation --ablation zero mean` and
`attn_cutoff --entity`. `head_cross.vade_matcher` falls back to `common/text_match.py` when `VADE/eval/score.py`
is absent.

**Outputs:** `results/x11_hold_checks/{SUMMARY.md, full/X11_transcribed.md}`. Raw rows are in the notebook's zip.

### X15. Same role, model-specific sparsity: the head-discovery procedure on Gemma-3, Pixtral, Idefics3

**Question.** Does the rule-based procedure that found Qwen's movers (`methods/image_head_pipeline.py`:
handoff window from the two ceiling curves, then head_window_sweep, then head_trace) find an
entity-mover bottleneck on three more language-model families, and how concentrated is it? Closes the
PAPER_TODO §0 X15 item. Models: `google/gemma-3-12b-it` (Gemma; `gemma-3-4b-it` for smoke),
`mistral-community/pixtral-12b` (Mistral-Nemo), `HuggingFaceM4/Idefics3-8B-Llama3` (Llama-3.1, rerun by
rule at n=64 rather than X3's hand-picked 16-24).

**Model facts the code relies on** (transformers 5.16; asserted in the adapters and offline tests):
- Gemma-3: 896 px SigLIP, 4×4 average pool, 16 × 16 = 256 soft tokens (21 canvas px each), pan-and-scan
  off; post-attention / post-MLP norms BEFORE the residual add (the `attn_output` / `mlp_output` sites
  are the post-norms); RMSNorm gain is `1 + weight`; head_dim 256 (12B: 16 × 256 = 4096 ≠ hidden 3840);
  image tokens attend bidirectionally (the adapter derives `token_type_ids`, in forward and in
  generate's static-cache path), so `seq:before` is not a null; template writes BOS, the processor's
  default call doubles it; no final-logit softcap (asserted).
- Pixtral-12B: 336 px canvas kept at native size, 16 px patches, 21 × 21 = 441 `[IMG]` tokens with an
  `[IMG_BREAK]` after each row (`[IMG_END]` last), so the image block is 462 tokens and not contiguous;
  head_dim 128 (32 × 128 = 4096 ≠ hidden 5120); `extra` adds `image_sizes`.
- Both: `shares_object_grid = False`; `entity_ring1` is COMPUTED as the smallest whole-cell box
  containing the object (InternVL3's convention; VADE's file wins if it ever has an entry).

**Run (molab):** `notebooks/x15_cross_model_heads.py` on the `molab` branch, RTX Pro 6000. Paste an HF
token whose account accepted Gemma-3's licence, press **1. Set up** (adapter tests must show 0 skipped),
then **2. Run** with Gemma-3 4B at smoke size, then the three models at full size. Per model it runs:

```bash
python methods/ndm/verify_sites.py --model_id M --entity flags --attribute language --layer <L/2> --positions full_image
python methods/own_accuracy_prune.py --model_id M --entities flags --attributes language capital
python methods/image_head_pipeline.py --model_id M --entity flags --attributes language capital \
    --n_layers L --n_heads H --n_rows_ceiling 64 --n_rows 64 --scoring text \
    --knockout_ks 1 2 3 4 6 8 12 16 24 32 48 64 96 --null_ks 1 2 3 4 6 8 12 16 24 32 48 64 96 --null_draws 3 \
    --control_k 1 2 4 8 16 --out_root results/x15_cross_model_heads/<slug>/pipeline
python methods/x15_summary.py
```

(L × H: Gemma-3-12B 48 × 16, 4B 34 × 8; Pixtral 40 × 32; Idefics3 32 × 32. The notebook reads them
from each config.) Brands/hq_country is a notebook option for the second entity.

**Self-checks:**
1. Adapter tests 0 skipped (`tests/test_{gemma3,pixtral,idefics3}_adapter.py`).
2. `verify_sites`: every site "all checks passed" (the notebook stops the model otherwise).
3. Stage 1 scoring guard: layer-0 image swap (`source_read`) ≥ 85% on the pruned rows.
4. head_trace phase 1c: read-back exact, `o_proj` consistency < 5% in the clean run, and with full
   coverage the identity ~0.
5. head_trace phase 3 `k=0` reproduces the unhooked row.

**Outputs:** `results/x15_cross_model_heads/<slug>/{summary.json, SUMMARY.md, verify_sites.log,
accuracy/, pipeline/<entity>/<attribute>/}`, the cross-model table `results/x15_cross_model_heads/SUMMARY.md`,
and stage logs `logs/image_head_pipeline_<slug>/` (all in the notebook's zip; unzip at the repo root).

**Report back:** per model and attribute: clean accuracy, handoff blocks and depth, chosen window,
image-swap cause, k90 with the block-matched null at k90 (mean/max) and k90 / all heads, the k90 head
list; the k-curve for `language`; every warning. Compare with Qwen (21-23 of 28, common10 = 10 heads)
and X3's hand-picked Idefics3 window (16-24, no ≤3-block window). Role checks (name rank, cross-modal
swap, mean ablation) are a later step.

### X16. Upstream image-vs-text freeze, at matched entity sites (R9)

**Question.** Do the two modalities differ upstream at all? The old upstream contrast (0.9 vs 32.3) was
`@base` only and froze MLPs at all 144 image positions against ONE name token; `@mean` read 80.1 vs 84.3
(review C1). Closes PAPER_TODO R9.

**Run:** `x16` -- `text_entity_contrast --phases curves freeze --image_entity_site object --freeze_values base
mean other` on flags, brands and celebrities (64 pairs, every attribute, default freeze specs
`readout:16-22 readout:23-26 readout:22-27 entity:+0-+5`), plus flags at the old all-image site with the same
three values. `@other` = a third entity's clean values (another row of the batch, same attribute, whose base
is neither of the pair's AND whose answer is neither of theirs). `@other` covers only rows that have such a
donor, so compare it with `@base`/`@mean` on the rows carrying an `other` key in `freeze_rows.jsonl`.

**Self-checks:**
1. The log prints `image entity site: object = 8 of 144` (flags, brands) / `16 of 144` (celebrities).
2. The object-site image `entity@L` curve is ~100% transfer at the earliest layers (if it is not, the
   object's 8 tokens do not hold the entity at L0-2 -- report the curve; the picked L_e is then not comparable).
3. `freeze_rows.jsonl` exists and its `@other` rows carry an `other` key different from both row entities.

**Outputs:** `results/review_gpu/x16_freeze_object/<entity>/{summary.json,rows.jsonl,freeze_rows.jsonl}`,
`results/review_gpu/x16_freeze_image/flags/`.

**Report back:** per entity, L_e for both conditions; the FREEZE tables (transfer / base_kept / other) for
image and text at `entity:+0-+5` and `readout:23-26`, each at `@base`, `@mean`, `@other`; and the flags
object-site vs image-site difference for `entity:+0-+5`.

### X17. Composition off flags at router_k 4 and 16 (R10)

**Question.** Does composition (movers from B + routers from C → B's value for C's question) hold on brands
and celebrities once the router set is not the dip at k = 8 (brands 39.1 / 15.8 / 32.0 at k = 4 / 8 / 16)?
Decides whether composition returns to the main text.

**Run:** `x17` -- `circuit_compose --entity brands|celebrities --movers common10 --router_trace
results/paper/x2b_attr_trace_<e>.json --router_k 4|16 --n_items 32` (same seed and items as X13's k = 8).

**Self-checks:** 1. `clean` matches X13's clean arm row for row (same items). 2. `compose_random` stays near 0.

**Outputs:** `results/review_gpu/x17_compose/<entity>_rk{4,16}/`.

**Report back:** `compose` and `compose_random` at k = 4, 8 (X13), 16 per entity, with the router lists.

### X18. X14 refit with own-answer candidates (R11)

**Question.** Is the site-dependent selectivity (attribute-selective at MLPs 23-26, whole-entity at the
movers; E3 on flags) a fact past flags? X14 could not say: its candidates were the stored lowercase labels,
which the model never emits first (R7: 0% on celebrities).

**Run:** `x18` -- `readout_jacobian --entity celebrities --attributes nationality occupation native_language
--gold own --phase all`, at the movers (default site) and at `mlp_hidden 23-26 --max_rank 128`. `--gold own`
generates each fit unit's clean answer (cached in `own_answers.json`), cuts it to the answer phrase, and reads
it at its divergence point: the deepest prefix it shares with another value is teacher-forced (`' the United'`,
`' a'`) and the candidates are the next tokens of every value sharing it.

**Self-checks:**
1. `own_readout.json`: most items get a readout per template (expect nationality and occupation to need a
   1-token forced prefix for 8% / ~60% of items, as R7 predicted).
2. The fit log's clean divergence-point accuracy is high (> 80%): the model's own answer IS its argmax.
3. The geometry is two-fold item-held-out as before; the eval phase is the unchanged VADE-scored code.

**Outputs:** `results/review_gpu/x18_readout_own/celebrities_{heads,mlp23-26}/` (`geometry.json`,
`eval_summary.json`, `own_readout.json`, `own_answers.json`; `readout_fit.pt` is gitignored -- package it).

**Report back:** per site the held-out cross / isolated-reach table and the eval phase's cause / iso / final
for the `readout`, `isolated` and `random` edits, next to X14's numbers and flags' E3.

### X19. Necessity as a function of where the entity enters (R12)

**Question.** Restoring common10 at the answer position sends 90.6% back to base when the image is patched at
L21, but a question-token route carries the answer when it is patched at L16 (review C3). Is necessity a
smooth function of the patch layer (a backup route that needs time to form)?

**Run:** `x19` -- for language and calling_code: `head_trace --patch_layer L --blocks 21 22 23 --positions
full_image --n_rows 64 --skip_knockout` for L = 14, 16, 18, 20 (L21 reuses the committed trace), then
`head_decode_trace --trace <it> --heads common10 --head_ks 10 --random_repeats 5 --limit 32`. Same 32 rows at
every L (same seed and n_rows).

**Self-checks:** 1. `image_patch` full-match is high at every L (if it falls at L14, say so: necessity there
is then out of range). 2. `all_downstream_continuous` == `image_patch` (identity flag in the rows).

**Outputs:** `results/review_gpu/x19_necessity/{traces/,<attr>_L<L>/}`.

**Report back:** per attribute and L: `image_patch`, `necessity_custom10_continuous` base_full_match, the five
`necessity_random10_r*_continuous` values (min/max), and `sufficiency_custom10_continuous`.

### X20. Same-pairs route knockout restricted to the 10 movers (R13)

**Question.** P27's "movers" arm cut every head of blocks 21-23 (84 heads), not the movers (review C4). On the
SAME pairs: the readout→image cut through the 10 movers only, the question→image cut, both, the all-heads
version, and a block-matched random 10.

**Run:** `x20` -- `route_knockout --q_layers 16` with knockouts `ro_movers=readout:21-23#movers`,
`ro_blocks=readout:21-23`, `ro_random=readout:21-23#<RAND10_A>`, `q_all=question:0-27`, each `ro_*` again
`+question:0-27`, and `ro_movers_obj` / `ro_movers_bg` (object vs background keys, movers only). `#heads`
limits that part's cut to those heads (`EdgeKnockout(heads=...)`). RAND10_A =
`21.7,21.18,22.1,22.11,22.21,22.25,23.5,23.13,23.18,23.23` (2/4/4 per block, no mover,
`random.Random(20261208)`).

**Self-checks:** 1. both `[check] ... NO keys vs clean` lines < 1e-2. 2. A@V reconstruction printed in the
bf16 floor (~1e-3), as in P27.

**Outputs:** `results/review_gpu/x20_route_movers/`.

**Report back:** the 2x2 (readout cut: none / movers / all heads / random) x (question cut: off / on), each
with img_patch transfer, base_kept and other; plus the object / background split.

### X21. Prompt-order control: name first (R14)

**Question.** The text prompt names the entity AFTER the instruction, the image prompt shows it BEFORE. Does
moving the name to where the image sits change the handoff curves or the crossmodal interchange?

**Run:** `x21` -- `text_entity_contrast --text_order name_first --phases accuracy curves crossmodal
--n_pairs 128` on flags and celebrities (celebrities is the one not-equivalent crossmodal result, R2).

**Self-checks:** 1. the example prompt printed starts `The country is France. For the country named,`.
2. Text accuracy within a few points of the default order (if it drops a lot, report it: the comparison is then
confounded by accuracy).

**Outputs:** `results/review_gpu/x21_name_first/<entity>/`.

**Report back:** text accuracy; the text entity / readout curves next to the default-order run's
(`results/text_entity_contrast/flags`); the crossmodal install table (movers same / cross / self).

### X22. Cross-modal interchange at the last-token MLPs 23-26 (R15)

**Question.** "Same lookup in both modalities" rests on freezes. Is the MLP 23-26 output itself
interchangeable: text-run MLP outputs into image runs and back?

**Run:** `x22` -- `text_entity_contrast --phases crossmodal --crossmodal_mlp 23-26 --n_pairs 128` on flags,
brands, celebrities. Adds `install:mlp23-26<-{same,cross,cross:self}` next to the existing mover arms on the
same rows.

**Self-checks:** 1. `install:mlp23-26<-cross:self` keeps the base answer (base_kept near clean). 2. the
mover arms reproduce X1/X13 within noise.

**Outputs:** `results/review_gpu/x22_crossmodal_mlp/<entity>/` (`summary.json`, `crossmodal_rows.jsonl`,
`crossmodal_reps.pt`).

**Report back:** per entity and direction: MLP same vs cross vs self, next to movers same vs cross.

### X23. Block-23 sublayer superadditivity, n = 128 (R16)

**Question.** At the last token, attention-only / MLP-only / both read 9.4 / 0 / 75.0 on language at n = 32
(N6). Hold at n = 128 on all four flags attributes?

**Run:** `x23` -- `ceiling_sweep --positions last_token --sites residual attn_output mlp_output
attn_output+mlp_output --layers 21 22 23 24 --n_rows 128` per attribute (L = block L-1).

**Self-checks:** the `residual` row at L24 matches the committed last_token curve within noise.

**Outputs:** `results/review_gpu/x23_block23/<attr>.json`.

**Report back:** the four-site table per attribute and layer (cause, base_kept, other).

### X24. One full-coverage head_trace (R17)

**Question.** Phase 1c's closed identity (all blocks from the patch layer to the last traced: installing
every traced head must reproduce the image patch exactly) has never run with full coverage.

**Run:** `x24` -- `head_trace --patch_layer 21 --blocks 21 22 23 24 25 26 27 --positions full_image
--n_rows 64` on language and calling_code.

**Self-checks:** 1. read-back exact. 2. phase-1c final-residual divergence ~0 with COMPLETE coverage (the log
says which case it is). 3. phase 3's all-traced arm equals the image patch's cause; phase 2's restore-all
arm falls to base. Any miss is a fault -- stop and report it.

**Outputs:** `results/review_gpu/x24_full_coverage/<attr>.json` (+ the log under `logs/.../head_trace_patch21_blocks21-27.log`).

**Report back:** the phase-1c numbers, phase-3 all-traced vs image patch, and the top-10 heads.

### X25. Layer-28 cells and the `seq:before` null (R18)

**Question.** (a) The L28 last-token cells predate the double-norm fix (review C7): rerun them. (b)
`seq:before` read exactly 5/32 at L0-L1 on all three entities (C8): is any single preceding token live?

**Run:** `x25` -- (a) `ceiling_sweep --positions last_token --sites residual --layers 26 27 28 --n_rows 128`
per flags attribute, and `swap_trace` currency at L27-28 (n = 384); (b) `seq:before ring:3 ring:4` at L0-2,
n = 128, on flags/language, brands/hq_country, celebrities/nationality (`--text_match` off flags), then each
of flags' 64 preceding tokens alone (`idx:0` .. `idx:63`) at L0.

**Self-checks:** (a) L28 within a few points of L27 and no `' Tatar'`-style "other" answers. (b) ring:3/4 read
0 as before.

**Outputs:** `results/review_gpu/x25_l28/`; the `seq:before` / `idx:` JSONs land in ceiling_sweep's usual
per-position log directories with the suffix `_x25` (each run prints its paths; package them).

**Report back:** the L26-28 table per attribute; seq:before per entity at n = 128; every `idx:i` above 0 at L0
(index, cause, rows), and whether the live tokens sit next to the object (rows 4-5 of the 12x12 grid).

### X26. Clean-arm hygiene (R19)

**Question.** (a) Garbled clean answers differ between runs (P2 vs X11 share 586/672 texts; C16): is it batched
left padding? (b) The DBM masks on MLPs 23-26 selected 0 neurons because the mask logits never moved at
lr 1e-3 (C11): with mask_lr 1e-2 and two seeds, do they select anything, and do the seeds agree?

**Run:** `x26` -- (a) `vrh_ablation --lists park_vrh --n_random 0 --ablation zero --index_items 0` at
`--batch_size 1` and `16`; (b) `head_das --method dbm --site mlp_hidden --blocks 23-26 --mask_lr 1e-2 --epochs 2`
(otherwise P29's settings) for language and calling_code, seeds 0 and 1.

**Self-checks:** (a) the bs1 run's clean texts are identical across its own arms' clean rows (determinism).

**Outputs:** `results/review_gpu/x26_vrh_clean/{bs1,bs16}/`, `results/review_gpu/x26_dbm_mlr/<attr>_s<seed>/`.

**Report back:** (a) clean accuracy at bs1 vs bs16 and the count of differing clean texts, plus the movers'
drop at each; (b) per run `n_selected` per block, mask logit range, cause / iso / final, and the overlap of
selected neurons between seeds (`methods/mask_overlap.py` on the two `mask_selected.json`).

### X27. Idefics3 two-wave windows (R20)

**Question.** Idefics3's read is two-wave (blocks 16-19 and 24; review C5). Do the two-wave windows beat every
<= 3-block window, and what is k90 on that window?

**Run:** `x27` -- `head_window_sweep --model_id HuggingFaceM4/Idefics3-8B-Llama3 --patch_layer 16 --range 16 24
--max_len 3 --extra_windows 16-19 24 16.17.18.19.24 16.24 --n_rows 64` on the four flags attributes and
brands/hq_country (`--text_match`), then `head_trace --blocks 16 17 18 19 24 --knockout_ks 4 8 10 12 14 16 24
--null_ks 10 12 14 --null_draws 3`. Patch layer 16 = "the layer before the largest single drop", the rule the
review proposes. The late-attention `@mean` arm (N9) already exists: X3's
`results/x3_idefics3/severed/*/summary.json`, arm `heads+attn[25-31]@mean` -- read it, no rerun.

**Self-checks:** 1. stage guard as in X15 (source read >= 85%). 2. phase 3 `k=0` reproduces the unhooked row.

**Outputs:** `results/review_gpu/x27_idefics3_windows/<entity>_<attr>/{windows.json,head_trace_b16-19.24.json}`.

**Report back:** per attribute the best <= 3-block window vs each two-wave window (first_src), and phase 3 at
k = 8/10/12/14/16 with the block-matched null.

### X28. The shared-circuit chain on Idefics3 (R21)

**Question.** Does the Qwen chain (image and text handoffs at the same depth, a shared head set, interchangeable
mover and MLP contents, late-MLP freeze) hold on a Llama-3.1 language model?

**Run:** `x28` -- `text_entity_contrast --model_id HuggingFaceM4/Idefics3-8B-Llama3 --movers
16.9,16.11,16.18,22.20,24.1,24.3 --layers 0..31 --phases accuracy curves heads freeze crossmodal --freeze
readout:16-22 readout:23-31 entity:+0-+5 --freeze_values base mean other --crossmodal_mlp 23-31` on flags. Movers
= heads in >= 3 of the 4 flags top-8s of the committed Idefics3 pipeline traces (X4's consensus rule);
23-31 = circuit_windows' late-MLP span for Idefics3. Image entity site = every image column (the object-only
site is Qwen geometry and is refused on other models).

**Golds (fix of 2026-12-10, after batch 4's smoke failed twice with 0 image rows).** Idefics3 answers flags
image prompts in lowercase (`' luxembourg.'`) and text prompts capitalised, so stored-label token golds made
every image row ineligible. The step now passes `--own_golds --condition_golds`: golds are the model's own clean
answers (VADE's matcher must accept both base and source in BOTH conditions), and each condition is read at its
OWN divergence tokens. Rows need equal divergence-prefix length across conditions (installs cross conditions).
`rows_dropped.modality_mismatch` in summary.json counts the rest. 128 pairs (was 64), since ~40% of pairs survive
at 63% image accuracy. New output dirs `smoke/x28_idefics3_owngolds` and `x28_chain_idefics3_owngolds/flags`; the
failed smokes stay where they are.

**Rerun `x28b` (2026-12-10).** The first chain (`x28_chain_idefics3_owngolds`) scored cross-modal installs
in the RECIPIENT's casing, so a donor-cased answer (' Luxembourg' into an image run that answers ' luxembourg')
read as `other`: MLP 23-31 `cross:self` kept base 100% on calling_code (digits) but 35-42% on capital/language.
`for_cond` now gives each row the other condition's tokens as `src_alt` / `base_alt`, `readout_metrics` counts
either as a hit and records `pick`. Output `x28_chain_idefics3_owngolds_v2/flags`; report from it.

**Self-checks:** 1. image and text accuracy printed and comparable to X3's. 1b. `pair rows` > 100 after drops. 2. `install:movers<-cross:self` and
`install:mlp23-31<-cross:self` keep the base answer.

**Outputs:** `results/review_gpu/x28_chain_idefics3_owngolds/flags/`.

**Report back:** curves (entity / readout per condition, L_e), heads (top-10 per condition, overlap, the
image-movers-into-text install), freeze tables, crossmodal (representation top-1 by layer; mover and MLP
installs same / cross / self). Compare with Qwen's flags run.

### X29. Nested discovery (R22)

**Question.** Common10's window (21-23) was chosen on the test countries. Chosen on the 59 train countries
too, does the window stay 21-23? And against 100 random 10-head sets (not 3-10), is the train-ranked top-10's
transfer still extreme?

**Run:** `x29` -- per flags attribute on the TRAIN split: `ceiling_sweep` (full_image and last_token, layers
0-28, n = 32) → `image_head_pipeline.select_handoff` → `head_window_sweep --range` → `select_window`
(printed and saved as `window.json`). Then, for language and capital, `head_decode_trace --trace
results/tier3/heldout_heads/<a>_train_b21-23.json --split test --head_ks 10 --random_repeats 100
--skip_necessity --limit 32`: P3's train ranking, test rows. The random sets are drawn from the trace's
84 heads in blocks 21-23 (a pool null over the same blocks, not per-block matched).

**Self-checks:** the train-selected patch layer is 21 or 22 (if not, report the curves before reading the
window).

**Outputs:** `results/review_gpu/x29_nested/<attr>/{handoff.json,windows.json,window.json}`,
`results/review_gpu/x29_nested/null_<attr>/`.

**Report back:** train-selected patch layer and window per attribute vs test's 21-23; for the null, the
top-10's continuous full match and the 100 random values' distribution (max, 99th percentile, rank of top-10).

### X30. Composition with answer-axis-ranked routers (R10b)

**Question.** X13/X17 rank routers by `delta_resid` (how much a head's write moves), whose sufficiency
curve dips at k = 8 (brands 39.1 / 15.8 / 32.0, celebrities 49.4 / 23.5 / 68.2 at k = 4 / 8 / 16) --
heads 5-8 hurt. Ranking the SAME phase-1 records by |delta_dla| (the write projected on the answer axis)
picks a different set (4 of 8 shared on both entities). Does composition hold with that set at k = 8?

**Run:** `x30` -- `circuit_compose --entity brands|celebrities --movers common10 --router_trace
results/paper/x2b_attr_trace_<e>.json --router_rank delta_dla --router_k 8 --n_items 32` (same seed and
items as X13/X17). No new trace: the re-ranking is read off the committed trace JSON.

**Self-checks:** 1. The printed router list differs from X13's (brands X13: 19.21 19.27 20.2 20.17 20.18
21.0 21.17 22.25). 2. `clean` matches X13 row for row. 3. `compose_random` near 0.

**Outputs:** `results/review_gpu/x30_compose_dla/<entity>_rk8/`.

**Report back:** the router list; `routers` (C.A) and `compose` (B.A) vs X13 (k = 8, delta_resid) and X17.

### X31. Cross-modal router interchange (R15b)

**Question.** X22 tests whether the late MLPs do the same lookup for image and text. The routers carry WHICH
attribute was asked. Are their values the same in a text run? Install the routers' values from a TEXT run
(C named, asked A, no image) into an IMAGE run (C shown, asked X): does the answer switch to C.A? And do
image movers (from B) plus text routers (from C, asked A) still compose to B.A?

**Run:** `x31` -- `circuit_compose --question_donor text --n_items 32 --arms clean movers routers compose
compose_random` on flags (default movers/routers), brands and celebrities (common10 movers, their own
router traces, k = 8). Base, E and T stay image runs; only Q is text (left-padded, captured at its own last
column; tested against the unpadded capture).

**Self-checks:** 1. `[check] ... read-back worst` < 1e-2 and the self-install check < 1e-2 (first batch).
2. Ref Q (the text donor's own answer) gives C.A on most rows; rows where it does not are ineligible and
counted. 3. `compose_random` near 0.

**Outputs:** `results/review_gpu/x31_compose_textq/<entity>/`.

**Report back:** `routers` C.A and `compose` B.A, eligible-distinct rows, next to the image-donor numbers
(flags: `results/circuit_compose/flags`; brands/celebrities: X13); the fraction of rows ineligible because
the text donor itself answered wrongly.

### X32. Gate for a third language-model family: Pixtral-12B and Gemma-3-12B (batch 5)

**Question.** Do Pixtral-12B (Mistral-Nemo LM) and Gemma-3-12B (Gemma LM) recognise our entities well enough to
run the circuit on, and do the hooks land on the right tensors? X15's first two stages, moved off molab (whose
sandbox was reclaimed twice at ~2 h on Gemma-3-12B, so X15 never returned results).

**Run:** `x32` -- per model, `verify_sites --positions full_image --layer L/2` (Pixtral 20 of 40, Gemma 24 of 48),
then `own_accuracy_prune` on flags (all four attributes) and brands (hq_country). Pixtral first; a failing model is
reported and skipped. Gemma needs `HF_TOKEN` from an account that accepted the Gemma-3 licence.

**Self-checks:** 1. `verify_sites`: every site "all checks passed". 2. the `[flags] accuracy:` line is printed.

**Outputs:** pruned tuples and accuracy under `../VADE/models/<slug>/` (not committed from this repo), logs
`logs/review_gpu/x32_*`.

**Report back:** verify_sites result per model; clean accuracy per attribute, and rows kept after pruning, for
both models next to Qwen's and Idefics3's. Decision rule: run the full chain next on the model with the higher
flags accuracy, preferring Pixtral (causal image attention, like Qwen) when within ~10 points.

### X33. Head discovery on Pixtral-12B and Gemma-3-12B (X15 stages 1-3, batch 5)

**Run:** `x33 <model> <n_layers> <n_heads>` -- X15's `image_head_pipeline` command (flags language + capital,
n = 64, text scoring, block-matched null) on a model that passed X32, then `x15_summary.py`. Skipped when X32 left
no pruned flags tuples for the model. Pixtral (40 x 32) runs at the end of lane 2. Gemma-3 (48 x 16) is deferred to a later batch
(`gemma` step; ~3-4 h, needs X32's Gemma tuples); batch 5 runs only its X32 gate.

**Self-checks:** X15's 3-5 (stage-1 scoring guard, phase 1c read-back, phase 3 k=0 = unhooked).

**Outputs:** `results/x15_cross_model_heads/<slug>/{accuracy,pipeline}/`, `results/x15_cross_model_heads/SUMMARY.md`.

**Report back:** X15's list: handoff blocks and relative depth, chosen window, image-swap cause, k90 with the null
at k90, the top-8 heads; every warning. Compare with Qwen (21-23 of 28, k90 ~10) and Idefics3 (16-19 + 24 of 32).

### Batch 5 (2026-12-10): two lanes on one A100 80 GB

`GPU=a100`; lane 1 = `lane1` (X28 with own golds on Idefics3); lane 2 = `lane2` (X23 on Qwen,
X32, then X33 on Pixtral). X29,
X19, X31 and X24-X26 are deferred: the held-out mover selection already answers most of X29, and the others are
not needed for the claims as worded.

## 4. Report

When the batch is done, write its report: `RUN_REPORT_PAPER.md` (batch 1, written) or
`RUN_REPORT_PAPER_BATCH2.md` (batch 2) or `RUN_REPORT_PAPER_BATCH3.md` (batch 3) or
`RUN_REPORT_REVIEW_GPU.md` (batch 4), with:
- the environment (GPU, torch and transformers versions, commit, MPS on/off);
- per-step status and wall time (each step's `done in N min` line), and which lane ran it;
- GPU usage from `logs/paper/gpu_usage.csv`: per-lane memory peaks, mean power, and whether
  three lanes beat Tier-3's ~1.5x;
- every self-check as pass/fail with its number;
- each experiment's "Report back" items;
- anything unexpected, quoted verbatim from the log.

Then package for the user, including the gitignored `.pt` files:
- batch 1: `results/paper/`, `results/text_entity_contrast/flags_crossmodal/`, `logs/paper/`;
- batch 2: `results/paper/x2b_*`, `results/paper/x2r_*`, `results/paper/smoke2/`, `results/x3_idefics3/`,
  `results/image_head_pipeline_Idefics3-8B-Llama3/`, `logs/image_head_pipeline_Idefics3-8B-Llama3/`,
  `logs/attr_head_trace/{brands,celebrities}/`, `logs/paper/`, and `../VADE/models/Idefics3-8B-Llama3/`;
- batch 3: `results/x4_llava/`, `results/image_head_pipeline_llava-1.5-7b-hf/`,
  `logs/image_head_pipeline_llava-1.5-7b-hf/`, `logs/attr_head_trace/flags/` (X4's new files only),
  `logs/paper/x4_*`, and `../VADE/models/llava-1.5-7b-hf/`;
- batch 4: `results/review_gpu/` (including `readout_fit.pt` and `crossmodal_reps.pt`), `logs/review_gpu/`,
  the new `head_trace_*` / `ceiling_sweep_*_x25*` files under `logs/Qwen2.5-VL-7B-Instruct/` and
  `logs/Idefics3-8B-Llama3/`, and `../VADE/models/Idefics3-8B-Llama3/` if `idefics3_prep` ran.

## 5. Not runnable yet

Nothing. X2b and X3 moved into section 3 on 2026-10-19, once their code and offline tests landed.
