# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Execution repo for the [VADE](https://github.com/Shaveen12/VADE) benchmark (Visual
Attribute DisEntanglement). VADE itself stays a pure benchmark: data, ground truth,
prompt templates, object-token geometry, and a method-agnostic scorer (`eval/score.py`)
that never touches model internals. **This repo holds everything that does touch model
internals**: activation extraction, dictionary learning, feature selection, and the
actual causal intervention, run against VADE's entities (flags/brands/animals; a fourth,
`compounds`, is a known VADE entity name with no data built yet).

Expected checkout layout — every script here defaults `--vade_root` to a sibling
directory, and default output paths assume this repo root:

```
<some root>/
  VADE/            benchmark data (VADE/data/<entity>/...) + scorer (VADE/eval/score.py)
  VADE-evals/      this repo
```

Override with `--vade_root /path/to/VADE` or the `VADE_ROOT` environment variable if a
checkout isn't laid out this way. This repo pins no `requirements.txt`; see the README's
"Reproducing results on a fresh machine" runbook for exact versions the pipeline was
built/verified against (torch 2.13, transformers 5.16, scikit-learn 1.9) if `pip install`
of latest breaks.

## The pipeline (Phase A → C), in order

Each stage's script consumes the previous stage's output file; none re-runs the model
behind an earlier stage.

1. **`methods/sae.py`** (Phase A) — loads Qwen2.5-VL-7B-Instruct, one forward pass per
   entity image, records the residual-stream hidden state at every decoder layer,
   restricted to the object's image-token positions (per-entity token sets defined in
   `<entity>/object_location.json`, e.g. flags' 8-token `flag_only`/24-token
   `flag_ring1`). Writes `methods/activations/<entity>_<model>_all_layers.pt`.
   `--dry_run` validates images/metadata resolve without loading the model (no GPU
   needed) — the fastest sanity check after touching any entity-loading code.
   `--augment_variants N` additionally builds a pixel-perturbation-only augmented pool
   (color jitter/noise/blur, never geometric, so `object_location.json` token positions
   stay valid) for `fit_dictionaries.py` to optionally train on.

2. **`methods/fit_dictionaries.py`** (Phase B step 2) — fits one PCA and/or SAE
   dictionary per (entity, token_set, layer) on Phase A's activations, unsupervised (no
   attribute/entity labels). Fit on *flattened per-position rows* (`features.py`'s
   `flatten_positions`), not pooled per-image vectors, because the intervention script
   later needs to encode a single token position. PCA sweeps cheaply at every layer; SAE
   is data-starved (each entity has only ~84-130 images) so it's deliberately modest
   (dict_size ~2x hidden_dim, not the usual 8x-32x overcomplete) and by default only fit
   at a few representative layers. `--augmented_pool_variants N` folds in Phase A's
   augmented pool to widen the SAE's training set — `select_features.py` is unaffected
   either way, since it always scores against the real (non-augmented) activations.
   Writes to `methods/dictionaries/` (or `--dictionaries_dir`, e.g.
   `methods/dictionaries_kaggle_pool/` for the externally-augmented checkpoints
   described in the README).

3. **`methods/select_features.py`** (Phase B steps 3-4) — mean-pools each image's
   token-set positions into one vector (attributes are whole-entity facts, not local
   features, and positions are correlated — see `features.py`'s `pool_positions`),
   encodes through a fitted dictionary, then runs two-step L1-SVC + `SelectFromModel`
   feature selection swept over (direction, layer, C), independently per attribute:
   - **forward**: broad filter on entity-ID label (1 example/class, never CV'd) → narrow
     to the attribute label (real stratified CV).
   - **inverse**: same, swapped — broad filter on attribute (CV'd) → narrow to entity-ID.

   Each candidate is scored by a cause/iso proxy mirroring `eval/score.py`'s
   `final_score = 1/2(cause + mean(iso))` shape at the feature level; the
   (direction, layer, C) maximizing that score is the attribute's winner, written to
   `methods/selections/<entity>/<token_set>_<dict_method>/winners.json` (plus a full
   `sweep.jsonl`). **Important gotcha**: this default output path does not encode which
   `--dictionaries_dir` was used to fit the dictionary being scored — running against a
   different dictionary set (e.g. `dictionaries_kaggle_pool`) silently overwrites a
   previous run's `winners.json`/`sweep.jsonl` unless you pass a distinct
   `--output_dir`. An attribute can come back "no winner" legitimately: it needs ≥2
   classes with ≥2 members to support a held-out CV split at all (on flags' 84-country
   sample, only `language` qualifies — `capital`/`calling_code` are unique per country
   and `currency` has just one repeated class), which is a property of the dataset, not
   a bug.

4. **`methods/intervene.py`** (Phase B step 5, the actual causal intervention) — for
   every attribute with a winner in `winners.json`: runs the source image through the
   model once, caches its hidden state at the winning layer, then on the base image's
   forward pass patches in the winning dictionary-feature subset
   (`encode(base)`/`encode(source)`, copy over only the winning dims, `decode`) at the
   object's token positions via a forward hook on that layer (a no-op after the initial
   multi-token prefill, since the patch is already baked into the KV cache by then), and
   lets the model generate freely. No training involved. Writes predictions in
   `VADE/eval/score.py`'s format; runs are **append-and-resume** — re-running the same
   command skips `(attribute, row_index)` pairs already present in `--out`, so an
   interrupted run just continues.

5. **`VADE/eval/score.py`** (in the sibling VADE repo, not this one) — method-agnostic
   scorer: takes a predictions JSONL and reports `cause` (did the target attribute flip
   to the source's value) and `iso` (did every *other* attribute stay at the base's
   value) per attribute, plus `final_score = 1/2(cause + mean(iso))`. Writes
   `<predictions-file-stem>_summary.{json,md}` next to the predictions file (or under
   `--out_dir`). This final number is the thing to compare across methods/runs.

`methods/features.py` is the shared module behind steps 2-4: activation
loading/reshaping (`flatten_positions`, `pool_positions`), the interchangeable
`PCADictionary`/`SAEDictionary` classes (same `encode(X)`/`decode(F)`/`save()`/`load()`
contract regardless of which kind downstream code is holding), and the `fit_pca()`/
`fit_sae()` routines. `methods/build_external_flag_pool.py` builds the Kaggle
"country-flags-in-the-wild" augmentation pool referenced in the README's reproduction
runbook.

## methods/dbm/ -- a second, separate pipeline (Differential Binary Masking)

DBM is architecturally unlike PCA/SAE: it has no dictionary/featurizer at
all (`F_A(n) = n`, the raw residual stream) and its "feature selection" is
a gradient-trained sigmoid mask learned end-to-end against the real
generation objective (teacher-forced cross-entropy + an L1 sparsity term
on the mask, temperature-annealed), not an offline classifier probe over
precomputed activations. Because of that, it shares **no code** with
`features.py`/`fit_dictionaries.py`/`select_features.py`/`intervene.py` --
it lives entirely under `methods/dbm/` (`intervention.py`/`train.py`/
`eval.py`/`run_layer.py`/`layer_sweep.py`), built on top of
`methods/common/` + `methods/adapters/`, which were copied **verbatim**
from the sibling VADE repo's own `methods/common`/`methods/adapters` (the
same model/entity-agnostic infra VADE's own DAS implementation uses --
activation-patching hooks, gold-token/teacher-forcing utilities, entity
asset + batch loading, per-entity source-activation caching, one
`ModelAdapter` per model family). `methods/dbm/intervention.py` imports
`pyvene`'s own `SigmoidMaskIntervention` directly (RAVEL's own Appendix B.4
says pyvene was the reference implementation) rather than reimplementing
it, but deliberately does **not** use pyvene's `IntervenableModel` wrapper
-- that machinery is built/tested against text-only HF models with no
documented multimodal support, whereas `methods/common/hooks.py`'s hook
mechanism is already proven against Qwen2.5-VL by VADE's DAS. See the
README's "methods/dbm/" section for usage and exact hyperparameters
(`--l1_coef`/`--temperature_start`/`--temperature_end`, matching RAVEL's
own reported optimum/schedule).

Where artifacts land: entity data/tuples/pruned-tuples and the shared
per-entity source-activation cache are read from (and, for the cache,
written to) `--vade_root` (the sibling VADE repo) -- same as everywhere
else in this project. DBM's own trained checkpoints/predictions/train logs
are NOT written into VADE, though -- they land under this repo's own
`results/`/`logs/` trees instead (mirroring VADE's own `results/`/`logs/`
layout, just rooted here). Nothing under `methods/dbm/`, `methods/common/`,
or `methods/adapters/` has ever been added to `.gitignore` -- worth
revisiting once real runs exist, since VADE gitignores its own
`results/`/`logs/` entirely (pod-specific run artifacts) while this repo's
existing convention is closer to committing predictions/selections
directly (see `methods/interventions/`/`methods/selections/` above).

## methods/ndm/ -- Native Dictionary Masking, DBM's engine at a different site

NDM reuses DBM's trainer verbatim and moves the mask from the residual stream
to a decoder block's **MLP hidden state** (the post-SwiGLU neuron vector
`act_fn(gate_proj(x)) * up_proj(x)`, width `intermediate_size` = 18944 on
Qwen2.5-VL-7B, vs `hidden_size` = 3584). In RAVEL's `F_A` framing: DBM's
featurizer is the identity, DAS's is a learned rotation, PCA/SAE's is a fitted
dictionary, and NDM's is **the model's own MLP** -- nonlinear and
zero-parameter, so there is nothing to fit and no reconstruction error.
Structurally it is `encode -> mask -> decode` like `intervene.py`'s SAE
patching, with `down_proj` as the decoder; because `down_proj` is linear, an
axis-aligned mask in neuron space induces a *non*-axis-aligned intervention in
residual space, which is a different hypothesis class from DBM's. The
motivation is the privileged basis: elementwise nonlinearity + elementwise
gating mean only *permutations* preserve that space's function, so its
coordinates are real objects, whereas any rotation of the residual stream
yields an identical model -- making DBM's chosen dimensions a fact about one
checkpoint's arbitrary axes.

**Code layout -- read this before editing either method.** `methods/dbm/`
is the shared ENGINE; `methods/ndm/` owns only the name, the CLIs and the
results namespace. `dbm/`'s `train_layer`/`eval_layer`/`run_one_layer`/
`run_sweep` all take an optional `site=` that defaults to the residual
stream, so DBM's behavior is unchanged. What actually differs between the
methods is ~40 lines (hook attachment, mask width, source-side capture)
against ~800 lines of already-debugged infrastructure -- the
gradient-accumulation tail flush and the temperature-resume anchor (both
commit 77470b4), checkpoint/resume, progress logging, the predictions format
`score.py` expects. **Do not fork the loop**; add a site or a parameter.

Two NEW files in `methods/common/` (new files, not edits, so the
verbatim-from-VADE ones stay byte-identical): `sites.py` (the
`InterventionSite` abstraction -- `residual` delegates to `hooks.py`'s own
functions) and `site_source_cache.py` (the MLP sites' source cache, keyed by
(site, positions, layer), since MLP internals are absent from
`output_hidden_states`). `adapters/{base,qwen2_5_vl}.py` gained three
additive methods (`intermediate_size`/`get_mlp_block`/
`get_mlp_hidden_module`) so `sites.py` never needs to know Qwen attribute
names.

**Five single sites + one joint site, all addressing the same block**
(`--layer L` = block L-1, so `L` means the same block for every site):
`residual` (3584, DBM's site), `attn_output` and `mlp_output` (3584, one
sublayer's contribution each), `attn_head_output` (3584 = 28 heads x 128,
`o_proj`'s input, privileged per head), `mlp_hidden` (18944, NDM's own site,
default) and the JOINT `attn_output+mlp_output` (both sublayer contributions
patched in ONE pass; `sites.py`'s `JointSite`, width reported as the 7168
sum). Only the two MLP sites are NDM *training* sites (`NDM_SITES`); the
other single sites exist for the diagnostics, though `dbm/train.py`'s engine
accepts any of them. The joint site is diagnostic-ONLY -- training there
would need one mask and one L1 term per part, so `JointSite.forward_patched`
/`lookup_source` raise and `ndm/config.py`'s `--site` choices never offer it.
`ceiling_sweep.py`'s `--sites` DEFAULTS to the FOUR independent ones
(`residual attn_output mlp_output attn_output+mlp_output`) and deliberately
OMITS `attn_head_output`/`mlp_hidden`, which a full swap cannot distinguish
from their post-projection partners -- `common/sites.py`'s
`FULL_SWAP_EQUIVALENT` holds that mapping, and the run prints it under the
summary table so the absent rows are not mistaken for unprobed ones. **The
`mlp_output` row IS `mlp_hidden`'s ceiling**, so the "run ceiling_sweep
before training" rule below is still satisfied by a default run even though
NDM trains on `mlp_hidden`. Pass the omitted sites explicitly to spot-check
the identity (a hook/determinism canary, and the only check
`attn_head_output` has ever had). `resolve_site()` accepts `ALL_SITES`;
`InterventionSite()` still rejects joint names, so training paths fail
loudly. The extras are control arms: `residual` vs
`attn_output`/`mlp_output` isolates locality at matched width, `attn_output`
vs `mlp_output` isolates which sublayer, and the joint site isolates the
accumulated PREFIX. `blocks:N` (parsed, not enumerated, so any N>=1; needs
--layer>=N; `blocks:1` aliases `attn_output+mlp_output`) widens that to N
CONSECUTIVE blocks ending at --layer L, swapping exactly what residual@L has
that residual@(L-N) does not -- so sweeping blocks:1..5 measures HOW DEEP the
redundancy goes. All 2N parts register before ONE source forward and ONE
generate, so a five-block span costs the same model calls as a one-block one. That last one matters because the three are **not
additive**: `residual@L = residual@L-1 + attn_output@L + mlp_output@L`, but a
sublayer swap only INSERTS source evidence while a residual swap also DELETES
the base prefix -- so `residual` legitimately reads 68.8% at a layer where
both its sublayers read 0.0% each. joint ~= residual means the block does the
work; joint ~= 0 means the prefix is necessary and the residual curve is
measuring remaining depth to REPAIR the edit, not information arrival.
**A pre-projection site and its post-projection site are NOT separable by
`ceiling_sweep.py`** -- `down_proj(h_source)` is exactly `mlp_out_source`, so
a FULL swap of either produces the identical residual update; measured, and
`mlp_output == mlp_hidden` / `attn_output == attn_head_output` in every cell
of all three position sweeps. The privileged basis only buys anything for a
SPARSE mask, so that question can only be settled by a trained mask. Note `self_attn` returns a TUPLE, unlike `mlp` -- sites.py's hooks
patch element 0 and pass the rest through.

**Position sets beyond VADE's own** (`methods/common/position_sets.py`, a
WRAPPER around `build_batch` -- `entities.py` stays a verbatim copy): `~<name>`
(complement within the image span), `ring:K[@base]` (K-th Chebyshev band around
the object bbox; `ring:0`==`flag_only`, `ring:0|ring:1`==`flag_ring1`),
`side:left|right|beside|above|below`, `seq:before|after|between` (raster =
sequence = causal order), `tok:-K[:N]` (text window K back from the prompt end;
`tok:-1`==`last_token`), `pre_image[:N]`, `vision_end[:N]`, and `A+B` unions
(may mix image and text specs). `ceiling_sweep.py --positions_list` runs many
specs in one model load, sharing the row sample.

**`seq:before` is the only guaranteed NULL in the whole design, and is worth
running before trusting any other zero.** (Caveat, review 2026-12-02 C8: measured, it is NOT
null -- exactly 5/32 = 15.6% at L0 and L1 on flags, brands and celebrities, while rings 3-4 read 0;
P8 attributes this to the vision encoder mixing the object into earlier tokens. Rerun per-token at
n=128, PAPER_TODO R18, before using it as a null.) Every image in an entity is one fixed
canvas render with only the object's pixels varying, so background tokens that
precede the object in raster order have bit-identical activations in base and
source under causal attention -- patching them is provably a no-op and MUST
score 0%. `seq:after` is its informative twin: those tokens can differ only via
attention to the object, so their ceiling measures how far the object's
information has leaked into the background by a given layer.

**Gotchas.** (1) `--l1_coef`'s default `0.001` is RAVEL's optimum for a
~4096-wide residual stream and is NOT calibrated for 18944 dims -- since
`l1_penalty` is a plain `mask.abs().sum()`, the term is ~5.3x larger at equal
per-dim magnitude. Sweep it and read `mask_stats.json`'s `n_selected`
alongside `final_score`. (2) `--layer 0` is invalid for MLP sites (the
embedding output has no MLP). (2b) **`--layer 28` (== n_layers) with
`site=residual` was WRONG before commit-with-this-note**: hooks.py's
`cache_layer_hidden` returns `out.hidden_states[layer_idx]`, whose LAST entry
is tied to `last_hidden_state` and is POST-final-norm, while
`register_patch_hook(n_layers)` writes PRE-norm at the last block's output --
so the source got normalized twice. `sites.py`'s `_capture_block_output` now
special-cases it (hooks.py stays byte-identical); the residual SOURCE CACHE
still stores the raw post-norm entry and `lookup_source` refuses it, pointing
at `--no_source_cache`. It never failed loudly (RMSNorm is a rescale, so the
direction mostly survives): flags/language @ last_token n=384 reads 100.0% at
layers 24-27 and 95.6% at 28, with the 17 failures matching NEITHER gold
(' Spanish' -> ' Tatar') rather than being truncations. Only `residual`, only
that one row -- the attn/mlp sites capture through module hooks. (3) The site IS encoded in the config tag, so
`mlp_hidden`/`mlp_output` runs don't collide. (4) Run
`methods/ndm/verify_sites.py` before any real run -- a hook on the wrong
tensor trains fine and produces plausible numbers; it also covers `residual`,
so it doubles as a DBM regression check. (5) **Run
`methods/ndm/ceiling_sweep.py` before training a new (site, layer) at all.**
A mask selects a subset of what a full source swap uses, so the full swap is
a hard upper bound on `cause` -- and it costs forwards, not a training run.
Learned the hard way: NDM's first run (flags/language, layer 14, mlp_hidden)
scored cause=2.4%, which looked like a mask-training failure (it was one --
ce_loss flat across all 480 steps), but the full-swap ceiling there was also
~0: swapping ALL 18944 neurons at all 24 object positions did not move the
answer. No temperature/l1/lr tuning could have helped. Notably `mlp_output`
(same width as residual, same locality as mlp_hidden) had the same ~0 ceiling
while `residual` flipped the answer outright -- so at layer 14 the limiting
variable is LOCALITY, not the basis: one block's additive down_proj update
does not carry a whole-entity attribute.

## methods/ndm/swap_trace.py -- what the model says INSTEAD (per-row, not rates)

Same intervention as `ceiling_sweep.py` (full swap, any site, any position
set); different reporting. Classifies every (row, layer) three ways with the
trainer's own `exact_match`: `[HIT]` == source gold (the swap TRANSFERRED),
`[base]` == base gold (did NOTHING), `[other]` == neither (DESTROYED). Writes
a per-row log plus a `_TOKENS` variant showing each answer's actual token
split -- Qwen splits digits one per token ('250' -> ['2','5','0']), so a
half-right numeric answer is invisible in decoded text. Defaults to n_rows=384,
not ceiling_sweep's 32, because one row is 3.1% at 32.

**Why it exists (and why `other` now appears in ceiling_sweep too).**
flags/calling_code @ last_token/residual/layer 24 reads cause=3.4%
base_kept=14.3% -- and the sweep's own verdict line called it dead. It is the
opposite of dead: the missing 82.3% is `other`, a THIRD country's dialing code
(row 383: base GY '592' -> source ET '251', emitted '246'). The site destroys
the answer without transferring the source's. Compare flags/language at the
SAME site/position/layer: cause=100%, base_kept=0%, other=0%. Two rates cannot
distinguish "inert" from "destructive"; only the generated text can.
`ceiling_sweep` now derives and prints `other`, and its no-headroom verdict
says so explicitly when `other` > 25% and points here.

**That split turned out to be a MEASUREMENT ARTIFACT, not a fact about the
model.** Every one of the 316 `[other]` rows at calling_code L24 carries the
SOURCE's first token. Scoring only the first token, the two attributes are
identical: language 100.0% / calling_code 99.7% at L24, 69.5% / 82.8% at L23.
The cause is answer length -- language golds are 366/384 SINGLE-token,
calling-code golds are 0/384 single-token (2-3 digit tokens each). Patching
the last token's residual controls what THAT position predicts, i.e. the first
answer token; every later token is generated against a KV cache that still
belongs to the base, so you get the source's first digit and then
base-context digits, which lands as a third country's code.

**The general rule, which matters beyond flags:** a `last_token` intervention
is STRUCTURALLY unable to steer an answer longer than one token, for every
method, so `cause` there is capped near the single-token fraction of an
attribute's answers (~0 for calling_code and capital). Image-position patches
do not have this problem -- they land in the prefill and are baked into the
KV cache for all downstream positions. It also means teacher-forced CE at
`last_token` trains against tokens the intervention cannot reach.

## methods/dla.py -- direct logit attribution (read-only, exact, one forward pass)

"Which components help make the identification right", answered without
patching, gradients, or approximation. The residual stream is a sum
(`resid_final = embed + sum_b (attn_output[b] + mlp_output[b])`) and the head
is an RMSNorm plus a bias-free linear map whose only nonlinearity is a
per-position SCALAR -- freeze that at the value the real forward pass computed
(from the FULL final residual, never per component) and the answer's logit
splits exactly into one term per component:
`logit(t) = sum_c scale * (component_c . (W_U[t] * final_norm.weight))`.
Two additive adapter primitives carry the model-specific half
(`final_norm_scale`, `logit_direction`, both asserting their assumptions --
an `lm_head` bias or a renamed `variance_epsilon` fails loudly rather than
silently changing the numbers). Sublayer outputs come from
`common/sites.py`'s `register_capture` (made public for this), so DLA reads
the IDENTICAL tensors the interventions patch.

`--direction` chooses what is decomposed: `gold_minus_mean` (default),
`gold`, or `base_minus_source` -- the VADE-specific one, and usually the most
on-point since it is the exact axis `cause` moves along.

**Two self-checks run per row and are asserted, not assumed** (every failure
mode here -- wrong tensor, double-applied final norm, off-by-one over blocks,
head bias -- produces plausible numbers rather than an error): RECONSTRUCTION
(`embed` + every captured sublayer vs the model's own
`hidden_states[n_layers-1]`; note `hidden_states[-1]` is POST-final-norm in
this project's transformers, the same trap `logit_lens.py` documents) and
ADDITIVITY (the terms summed vs the real logit off `out.logits`). Both are
relative errors against `--tolerance` (default 2%); bf16 accumulation over ~57
components puts the honest floor near 1%.

**Read it alongside `ndm/ceiling_sweep.py`, not instead of it.** DLA measures
DIRECT paths to the logit only (a component acting through a later head's
attention pattern is credited to that head), and like every per-component
attribution it is MARGINAL -- one number per component, so it cannot represent
a conjunction. Where an attribute is encoded redundantly across depth (live
`residual` ceiling at a layer whose sublayers all read 0), expect DLA mass
spread thin rather than concentrated; that spreading IS the finding. The two
probes disagreeing is informative, not a bug in either.

`methods/mech_probe.py` runs `dla.score_one_row` off the SAME forward pass as
`logit_lens` and `attention_maps` (its capture hooks are live during that one
pass; `--skip_dla` opts out, `--dla_direction`/`--dla_tolerance` configure it).

## methods/head_trace.py -- tracing the image->text handoff

`ceiling_sweep`'s two position sets BRACKET the handoff without locating it:
on flags/language an image-position residual swap reads 100% through layer 22
then 0% from 23, while `last_token` reads 0% through 21 then 68.8%/100% at
23/24. The crossover IS the read (before it, editing the image propagates;
after it, editing the image is too late and editing the destination is
decisive), so the read sits in blocks ~21-23 -- from the table alone.

Attention is the ONLY cross-position operation in a transformer (MLPs are
position-wise; the residual stream never mixes tokens), so the whole transfer
is some set of (block, head) pairs in that window. head_trace finds them in
two phases, both patching the IMAGE side -- a per-head swap AT THE LAST TOKEN
is a subset of `attn_output` there, which measured ~0, so it is dead on
arrival. PHASE 1 (2 forwards/batch, no generation): capture per-head
`attn_head_output` at the last token clean vs with the image residual patched
to source at `--patch_layer`; rank by `delta_resid` = ||dz_h W_O_h^T|| (what
actually lands in the residual -- `o_proj` weights heads very differently, so
`delta_z` can disagree), with `delta_dla` (dla.py's exact per-head logit term,
differenced, each run with its own frozen scale) as the answer-axis view.
PHASE 2 (NECESSITY): keep the image patched and RESTORE the top-k heads at the
last token to base; cumulative k because single-head knockout cannot see a
conjunction, same reason `blocks:N` exists. PHASE 3 (SUFFICIENCY, the mirror
and the stronger of the two): do NOT patch the image, and INSTALL the patched
values into only the top-k heads -- "is this set enough on its own". Necessity
is exactly the question redundancy breaks, so a flat phase-2 curve proves
little while a steep phase-3 one is localization regardless. Phase 3 reports
its own ceiling (all traced heads patched); what that ceiling SHOULD be depends
entirely on `--blocks`, and conflating the two cases is how a broken run reads
as a finding. With block(s) missing it is a genuine PARTIAL ceiling -- the
untraced blocks' attention still reads the clean image -- so the top-k arms are
normalized against what this intervention can reach. With EVERY block from
`--patch_layer` to the last traced, it is not a ceiling at all but a closed
IDENTITY that must equal the image patch's own cause: the patch is at IMAGE
positions, so the last token's residual entering the first traced block is
bit-identical either way; attention is the only cross-position operation, so
every downstream write at that position is exactly what gets installed; and
MLPs are position-wise, so they recompute correctly from the updated residual.
Anything short of the image patch's cause there is a FAULT, not a ceiling --
and the same identity run backwards means phase 2's restore-everything arm must
fall to base. Its k=0 arm must reproduce the unhooked row exactly and says so
if it does not. Both phases share one
`head_patches` builder and one `run_cause(..., with_image_patch=)`, so the two
curves cannot drift apart in rows, masks, scoring or generation, and
`--n_random`'s null head set is drawn ONCE and used by both.

PHASE 1c (READ-BACK IDENTITY) is the self-test that decides whether phases 2
and 3 mean anything, and the only exact (non-thresholded) check here. It
installs every traced head's patched value at the last token, then reads the
SAME site back through the SAME capture hook, and asserts it returns what was
installed -- if it does not, the patch and the capture are not addressing the
same tensor/column and both later phases are void. It then compares the final
pre-norm residual at the last token against the image-patched run's, which is
the identity above stated numerically, and separates its two failure modes: a
divergence WITH blocks missing is explained by coverage, a divergence with
COMPLETE coverage is a bug. One forward pass on one batch, no generation.
Note `capture_head_outputs` registers patches BEFORE capture hooks for this
reason: PyTorch runs a module's forward pre-hooks in registration order, so a
capture registered first silently reads the tensor the patch is about to
overwrite.

**Measure logits or residuals, not generated text, for any connectivity or
sanity check here.** Generated text is a thresholded readout that absorbs large
perturbations without moving -- `verify_sites` records a FULL `attn_head_output`
swap shifting the logits by 0.25 while leaving both generations identical --
and asserting on it produced a confident "the head patch is not connected" for a
patch that was demonstrably live. It is the same failure as the calling_code
"split" (see `swap_trace.py`), where `exact_match` over multi-token answers hid
a 100% first-token effect.

**Every head_trace result before the BuildBatchCache fix is VOID.** The script
builds two batches per chunk sharing one cache -- the image spec, then
`last_token` -- and `BuildBatchCache` keyed `pos_unpadded` on
(queried, template_id) with no positions_name, so the second build came back
carrying the FIRST spec's image columns. Every head was traced and patched at
image positions while every printed line said "last token", and nothing
downstream noticed: shapes broadcast, telemetry fired, the read-back was exact,
o_proj consumed the patch. It also explains what those runs reported -- flat
phase 2/3 curves (patching attention heads at image positions, which
ceiling_sweep independently measures at 0.0% cause for `attn_output` at every
layer), a 96.9% cause with all heads zeroed, and a phase-1 ranking whose
per-block mass sat in blocks 26-27. The cause numbers themselves were never
wrong: the image patch is a single-spec `residual` swap and still reads
98-100%. Fixed in entities.py (positions get their own cache key); head_trace
now asserts the two batches DISAGREE on positions.

`--patch_layer` MUST be below the handoff (where ceiling_sweep's image column
is still large); the script warns rather than reporting a flat curve. Needs
two batches per chunk (image positions to patch, `last_token` to read) and
ASSERTS they agree on `base_input_ids`/`attention_mask` -- a silent mismatch
would patch one prompt's image and read another's last token with every
downstream number still plausible.

## methods/image_head_pipeline.py -- the flags head localization, for any entity

One command runs the image->text localization done by hand on flags: (1)
`ndm/ceiling_sweep.py --sites residual` at `full_image` and `last_token`, every
layer -> patch_layer = deepest layer of the image curve's top plateau, read_end =
first layer where the last-token curve reaches 90% of its range, handoff = blocks
patch_layer..read_end-1; (2) `methods/head_window_sweep.py` -- every head of a
block window installed at the last token (plus the restore-all mirror and a
shuffled-donor control) for all windows <=3 blocks in that range+2, ONE model
load, off ONE capture; picks the smallest window reaching 95% of the best; (3)
`head_trace.py --blocks <window>`; (4, opt-in) `head_decode_trace.py`. On the
existing flags logs the automatic stage-1 choice reproduces the hand-picked
patch_layer 21 / blocks 21-23 for all four attributes. The last-token curve uses
`1 - base_kept`, not `cause`, and stage 2 ranks windows by FIRST-token transfer
(rows whose golds' first tokens differ) -- both because a last-prompt-column
patch cannot steer past the first answer token. Outputs + SUMMARY.md under
`results/image_head_pipeline/<entity>/`; resumable; reuses existing full-layer
ceiling JSONs from `logs/`. The driver imports no torch, so `--dry_run` works
anywhere.

**Scoring: `--scoring auto` = token for flags, TEXT for every other entity.** Token
scoring (targets.py's `exact_match` over the STORED label's tokens) is correct only
for flags, whose labels are cased as the model writes them. brands/animals/celebrities
store labels lowercase and the model adds articles -- gold `' united states'` vs
generated `' the United States.'` -- so brands/hq_country read matches_base=0.0%
UNHOOKED and other=100% in every ceiling cell. Year attributes are broken either way
under token scoring: `'1995' -> ['Ġ','1','9','9','5']`, cut to 3 tokens = the century,
so ~half of pairs collide. `--text_match` (ceiling_sweep, head_trace,
head_window_sweep; off by default, so flags results are unchanged) uses
`methods/common/text_match.py`, a copy of VADE score.py's casefold/whole-word
matcher; head_window_sweep's first_* then compares position 0 against the model's
OWN unhooked base/source answers, plus div_* at their first differing token.
head_decode_trace (stage 4) still scores tokens. **Pruning checks only the SOURCE on cause rows**
(VADE/models/prune_tuples.py), so the unhooked base match on cause rows is NOT
guaranteed (TOGG -> ' Sweden'; 56% on brands/founded_year). The pipeline's
scoring guard therefore gates on the layer-0 full-image swap (= the model
reading the source image, pruned to be correct): below `--min_source_match`
(0.85) the attribute stops after stage 1 and prints the swap_trace command.

## Past the entity heads: head_vocab_projection.py, head_severed.py, readout_jacobian.py

Three follow-ups to R8-R15 (ATTRIBUTE_HEAD_EXPERIMENTS.md), all defaulting to
`common10`, all built on head_swap_vade's patch/capture/read-back path rather
than a fork of it. Offline tests: `tests/test_head_localization.py`.

- **`head_vocab_projection.py`** (read-only, eager attention, one forward per
  item x question). Each head's exact write `z_h W_O_h^T` through the final norm
  (dla.py's frozen scale, asserted against the model's own logit) and the
  unembedding: rank of the item's NAME token among all names vs rank of each
  attribute's VALUE token, plus a split of the write by source key group
  (system / object / image_background / question / assistant_prefix; A@V is
  asserted to reconstruct o_proj's input). Entity mover vs attribute extractor
  vs question reader. Direct paths only, like dla.py.
- **`head_severed.py`** (ROME's severed tracing). R10's continuous `common10`
  install, with late components frozen at the last column to their CLEAN BASE
  values: `heads+mlp[22-27]`, per-block MLP singles, `heads+attn[24-27]` as the
  mirror, optional `full_image(+mlp)`. Step 0 is exact; later steps replay the
  clean base trajectory step-matched (`--freeze_steps first` freezes step 0
  only), so FIRST-TOKEN columns are the primary readout. Gates: read-back,
  freeze-at-own-values is BIT-EXACT to clean, and freezing to another row's
  values moves the logits. Freezing attention inside the head blocks is refused
  (it would overwrite the install).
- **`readout_jacobian.py`** (`--phase fit|geometry|eval|all`). Tests R13.2:
  sketches each attribute's readout Jacobian (first-answer-token candidate
  logits w.r.t. each block's selected-head columns; one zero leaf per batch row
  so one backward yields a batch of rows, checked against finite differences in
  the tests), then principal angles / cross-energy / shared-subspace energy /
  `reach` of three question-blind edits (`readout` = P_r, `isolated` =
  P_perp(others) P_r, `random`), then VADE-scored generations of those edits via
  `patched_generate(transform=...)`. **The reported geometry is two-fold
  ITEM-HELD-OUT** (fit subspaces on half the items, measure on the other half):
  in-sample numbers are inflated by the subspace fitting its own sketch noise,
  which on a random smoke model read as 30-45x "selectivity" that the held-out
  measurement correctly puts at ~1-4x. In-sample values are kept in
  `geometry.json["in_sample"]` for comparison only. `--das_checkpoint` adds the
  Makelov dormant-subspace control for a head_das.py das_rotated core.

**Flags results (2026-09-24) and the follow-ups they motivated.** The heads are
question-blind entity movers (name-token rank ~1-10/78, queried-value z ==
other-value z); freezing last-token MLPs 22-27 at base drops the install's
transfer to 0.0% on all four attributes while freezing attention 24-27 barely
matters; single MLPs 23-26 each cost 30-100%, attribute-specifically (block 25
is ~all of calling_code/currency, much less of language); and the attributes'
readouts of the heads overlap 50-66% (isolated edit = clean exactly). So the
follow-ups move to the MLPs:

- **`site="mlp_hidden"`** in head_swap_vade's `capture_donor` /
  `patched_generate` / `verify_readback` (default `attn_head_output`, so every
  earlier caller is unchanged): the same continuous patch on down_proj's input.
  A "head" there is a whole block -- `site_units()` returns `[(b, 0), ...]` and
  `unit_dim = intermediate_size`. Beware the name: `patched_generate`'s
  extra_patches loop variable is `extra_site`, NOT `site`, since a shadowed
  `site` silently patched the wrong module.
- **`readout_jacobian.py --site mlp_hidden --blocks 23-26`**: the geometry on
  18944-wide neurons. Edit operators are factored (`EditOp`, never d x d);
  `--fit_path` reuses a fit (e.g. `--max_rank 128` without refitting). Its eval
  `full` arm is the continuous full-swap CEILING for head_das at that site.
- **`head_das.py --site mlp_hidden --blocks 23-26 --method dbm`**: the trained
  mask on those neurons (NDM's hypothesis, with head_das's every-answer-token
  patch and cause+iso objective instead of dbm/train.py's prompt-only one).
  `--method dbm` had NEVER run before this: head_das passed a float to pyvene's
  `set_temperature`, which needs a tensor (fixed). dbm now honours
  `--temperature_start/_end` (a flat 1e-2 is what dbm/train.py found works).
  Writes `mask_selected.json`; `methods/mask_overlap.py` compares the selected
  neurons across attributes against chance.
- **`head_severed.py --freeze_values base mean other`**: freezing at BASE both
  stops a block reacting AND re-writes the base's answer; `@mean` (leave-one-out
  mean over >=4 same-template base items) and `@other` (a third country, whose
  gold is scored too) separate "needed" from "writes the answer".
  Offline tests: `tests/test_mlp_site_followups.py`.

## The question->readout path: methods/attr_head_trace.py, attr_capture.py, attr_directions.py

`methods/attribute_switch_sweep.py` holds the IMAGE fixed and swaps the QUESTION,
which localizes a different circuit from `head_trace.py`'s image->text read: which
heads carry WHICH ATTRIBUTE was asked. Its results are analysed by
`methods/attribute_switch_report.py` and written up in ATTRIBUTE_SWITCH_FINDINGS.md
-- the handoff is blocks 17-21, any attention span covering blocks 19-21 reads
96.6-100%, and eight blocks 20..27 (missing only 19) cap at 79.8%. Report
`donor_first`, not `donor_full`: a `last_token` patch cannot steer past the first
answer token, which the prefill-vs-continuous run measures directly.

The three follow-ups live in ATTRIBUTE_HEAD_EXPERIMENTS.md. `attr_head_trace.py`
IMPORTS head_trace's phase machinery rather than copying it, so the image and
attribute traces stay comparable; `attr_capture.py` writes a crossed
items x attributes grid of clean activations as memmapped .npy;
`attr_directions.py` reads it with no model at all. **Do not fork head_trace's
phases** -- add a patch builder, as attr_head_trace does.

**Other entities (X2b).** `attribute_switch_sweep.ENTITY_SPECS` gives brands and celebrities
their own controlled prompts (one-token field words, `Answer:` prefill; attribute names are
disjoint across entities, so `question(attribute)` infers the entity and no caller changed).
`--entity` now exists on attribute_switch_sweep, attr_head_trace, attr_capture,
circuit_compose and text_entity_contrast; flags resolves to exactly its old defaults and its
configs omit `entity`. Non-flags golds are the model's OWN clean answers, kept where VADE's
matcher accepts them (`own_gold`/`own_correct`; records carry `own_correct`, which
summarize_switch and attribute_switch_report use for eligibility). circuit_compose and
text_entity_contrast refuse to run a non-flags entity without its own `--movers`
(/`--router_trace`). `attribute_switch_report.py --window` picks attr_head_trace's
patch_layer/blocks from a sweep by a fixed rule that reproduces flags' 15 / 15-22. Brand
names ending in '.' ('Apple Inc.') get no second period in the text prompt: '..' is one
token. Tests: `tests/test_x2b_entities.py`.

`head_cross.py --gold own` is the same idea for the cross-question test. Golds are the model's
own unhooked answers per (item, question), kept where VADE's matcher accepts them. A patched
generation is classified by normalized exact match, and rows needing an invalid answer are
`excluded`. The per-base-question CONTENT SHIFT table counts INFORMATIVE rows only, i.e. those
where base and donor answer Q1 differently. `--q1_attributes` restricts the base question;
the donor still asks everything. The default `--gold label` leaves flags runs unchanged.
Batch 1's brands/celebrities cross runs used `label`, and their self cell read 81%
(RUN_REPORT_PAPER.md §4).

The cached sweep engine now shares a prompt-prefix KV cache across every arm of a
row (the prompt variants agree on 205 of 219 tokens, image included) and defaults
to `--attn_impl sdpa`; both change run identity, so earlier partial runs need a
new `--out_dir`.

## Tier-1 circuit experiments: image_enrichment, circuit_compose, route_knockout, text_entity_contrast

Four scripts testing the "see -> move -> recall" account (movers 21-23 carry the
entity, routers 19-21 carry the asked attribute, last-token MLPs 23-26 look it up),
all on `methods/circuit_common.py` and the CONTROLLED prompts of
attribute_switch_sweep.py (prefill `Answer:` does not fix the answer type; every
flag/attribute tokenizes to one length, so image batches are unpadded). Launcher:
`scripts/run_tier1.sh` (`smoke`, `e1`..`e6`, `all`). Offline tests:
`tests/test_tier1_circuit.py`.

- **Readout = divergence point** (E5/E6): the shared gold prefix is appended and
  the base vs source token where the golds first differ is compared. Required, not
  optional: every calling code tokenizes as `['Ġ', digit, ...]`, so first-token
  scoring counts 'Ġ' as a transfer on 100% of rows.
- **`image_enrichment.py` (E1)**: logit lens at image tokens (name rank vs value
  rank) and leave-one-COUNTRY-out probes for repeated values (language, EUR, calling
  zone), read against LAYER 0 (visual similarity alone predicts some of it) and a
  permutation null (LOO accuracy is biased BELOW chance on small balanced data).
  Probes standardize per feature and take max-over-C, with the null taking the same
  max; standardize-then-PCA was tried and discards low-variance attribute
  directions. Folds in E0b: image-token activations identical across questions
  (batched and batch-1). Vocab ranks EXCLUDE rows whose first token also stands for
  a different name/value (ties would score rank 1) -- which drops calling_code
  entirely, so its only test here is the probe.
- **`circuit_compose.py` (E4)**: movers from (image B, asked X) + routers from
  (image C, asked A) into (C, X) -> B.A? Continuous, full-prefix recompute with
  donors re-run on the RECIPIENT's generated prefix. Router 21.5 overlaps the movers;
  `router_heads` gives it to the movers and takes the next-ranked router.
- **`route_knockout.py` (E5)**: Salazar et al.'s direct vs text-mediated routes.
  `EdgeKnockout` is an exact batched correction `out += W_O((A' - A)V)`, needs eager
  + output_attentions, asserts A@V == o_proj input, and matches head_token_ablation's
  `AttentionEdges` to 1e-5 (tested). `qpatch@L+ko:readout_all` cuts readout->image
  in EVERY block, not just >= L, so no direct read of the base image survives.
- **`text_entity_contrast.py` (E6)**: same pairs with the country NAMED (no image);
  entity site = name's last token (`--text_entity_site all`: every name token, pairs
  restricted to equal-length names). Phases accuracy/curves/heads/freeze. L_e = the
  deepest entity-plateau layer that still PRECEDES the readout curve's onset -- the
  deepest plateau layer alone lands inside the handoff on flags (plateau to ~L22,
  movers from block 21); a warning fires if L_e still excludes a mover block. Freeze
  spans are clipped to blocks >= L_e (earlier ones never see the patch; freezing them
  at `mean` is pure damage).

## Tier-2 generality experiments: head_overlap, vrh_ablation, InternVL adapter

Launcher `scripts/run_tier2.sh` (`smoke`, `e7`..`e11`, `e8_3b`, `e8_internvl`, `all`);
offline tests `tests/test_tier2.py`.

- **`head_overlap.py` (E7 stats, E10; CPU only)**: top-k of every head_trace JSON
  (image_head_pipeline outputs + flags' blocks 21-23 traces) against each other, against
  common10/router8, and against `methods/published_heads.json` (Park et al.'s Visual
  Retrieval Heads, Lietzow et al.'s promoting/suppressing heads -- copied verbatim from the
  arXiv TeX, provenance per list). Two nulls: `pool` (redraw within the trace's own block
  window) and `block` (keep per-block counts -- the one that rules out "both lists just live
  in block 23"). flags/common10 vs flags/* rows are marked `(derived)`: common10 was BUILT
  from those traces. A list whose index base the paper does not state is emitted twice
  (`@1based`). `--compare_pipeline_root` compares the same entity/attribute across two
  same-shape models (InternVL3-8B vs Qwen2.5-VL-7B are both a 28x28 Qwen2.5-7B stack).
- **`head_severed.py --gold own`**: brands/celebrities/animals store lowercase labels, so
  `src 1st` against the stored label reads ~0 on every arm. `own` scores against the
  model's own unhooked base/source/third answers at their DIVERGENCE point (`own_hit`),
  costing one extra source generation per batch. Default `label` is unchanged for flags.
- **`vrh_ablation.py` (E9)**: zeroes Park's VRHs (o_proj input, every position/step) on
  flags; reports VADE-matched recall and the movers' direct-write name rank, against
  block-matched random sets and zero:common10. Its INDEX CHECK re-measures Park's own score
  (attention mass from generated box tokens onto flag_only) in this code first -- a list
  whose heads are not near the top percentile here is mis-indexed, not a null result.
- **`adapters/internvl.py` (E8)**: `OpenGVLab/InternVL3-8B-hf`, one 448px tile
  (crop_to_patches=False), 256 tokens of 21 canvas px. VADE has its own thinner
  `adapters/internvl3.py` (no MLP/head sites, no unembed/DLA, no attn_implementation);
  this one is a superset, registered for any `*internvl*-hf` id. Object sets come from
  VADE's per-model override (`object_location.json` -> `models.InternVL3-8B-hf`, the
  smallest whole-cell 16x16 box CONTAINING the object after the 336->448 resize -- a
  cover, not pixel-exact), synced into `common/entities.py`'s `_model_location_override`.
  Without an override, `shares_object_grid = False` makes entities.py refuse object sets;
  `position_sets` grid specs (`ring:`/`side:`/`seq:`/`~set`) are ALWAYS refused for it,
  since they read the top-level Qwen grid. Non-default models get
  `results/image_head_pipeline_<slug>/` and `logs/image_head_pipeline_<slug>/`
  automatically, and need `--n_layers/--n_heads` (3B: 36/16). E8 also needs VADE's
  `run_accuracy_sweep.py` + `prune_tuples.py` for that model first (the launcher does it).
- **VADE renamed every object set to `entity_only` / `entity_ring1`** (VADE a3609de;
  flags was `flag_only`/`flag_ring1`, brands `logo_only`/`logo_ring1`). The Qwen token
  indices are IDENTICAL (checked per entity) and images are unchanged, so earlier results
  stand. `common/entities.py`'s `POSITION_ALIASES` / `canonical_position_name` keep the old
  names resolving everywhere (defaults, `~flag_ring1`, `sae.py --token_sets`, logs paths),
  so nothing that says `flag_ring1` needs editing. New commands should use the new names.

## A key finding worth knowing before trusting proxy scores (see RESULTS.md)

The Phase B feature-selection proxy (a classifier reading the target attribute off
dictionary-encoded features) can score much higher `cause` than the real Phase C
generation-time intervention actually achieves (e.g. flags: proxy ~0.74-0.76 vs. real
2.2%-19.2% flip rate). Linear separability of a feature for a classifier does not mean
patching it in reliably steers what the model generates — treat `select_features.py`'s
`sweep.jsonl` scores as a candidate filter, not a prediction of real intervention
accuracy; only `intervene.py` + `eval/score.py`'s numbers are the real result.

## Commands

```bash
pip install torch torchvision "transformers>=4.49" accelerate scikit-learn pillow numpy tqdm huggingface_hub

# Phase A
python methods/sae.py --entity flags --dry_run          # validate paths/images, no GPU/model
python methods/sae.py --entity flags --limit 3          # smoke test
python methods/sae.py --entity flags                    # full extraction
python methods/sae.py --entity brands --dry_run
python methods/sae.py --entity animals --dry_run

# Phase B
python methods/fit_dictionaries.py --entity flags --method pca
python methods/fit_dictionaries.py --entity flags --method sae
python methods/select_features.py --entity flags --token_set flag_only --dict_method pca
python methods/select_features.py --entity flags --token_set flag_only --dict_method sae

# Phase C
python methods/intervene.py --entity flags --token_set flag_only --dict_method sae \
    --out methods/interventions/flags_flag_only_sae_predictions.jsonl

# Scoring (in the sibling VADE repo)
python ../VADE/eval/score.py --predictions methods/interventions/flags_flag_only_sae_predictions.jsonl \
    --entity flags --attribute all

# Read-only probes (no training, no intervention) -- all three off ONE forward pass
python methods/mech_probe.py --entity flags --attribute language --dry_run
python methods/mech_probe.py --entity flags --attribute language
python methods/dla.py --entity flags --attribute language --direction base_minus_source
python methods/head_trace.py --entity flags --attribute language --patch_layer 21 --positions flag_ring1
python methods/image_head_pipeline.py --entity brands animals celebrities --dry_run   # image->text heads, all stages
python methods/image_head_pipeline.py --entity brands animals celebrities
python methods/ndm/swap_trace.py --entity flags --attribute calling_code --positions last_token \
    --site residual --layers 19 20 21 22 23 24 25 26 27 28      # what did it say INSTEAD

# Past the entity heads (common10 by default)
python methods/head_vocab_projection.py --dry_run
python methods/head_vocab_projection.py                          # 84 items x 4 questions, read-only
python methods/head_severed.py --n_pairs 64                      # ROME-style severed test
python methods/readout_jacobian.py --phase all                   # readout geometry + VADE-scored edits
python methods/readout_jacobian.py --phase eval --max_rank 128 \
    --fit_path results/readout_jacobian/flags/readout_fit.pt --out_dir results/readout_jacobian/flags_rank128
python methods/readout_jacobian.py --phase all --site mlp_hidden --blocks 23-26 --max_rank 128
python methods/head_severed.py --freeze_values base mean other --freeze_mlp_span 23-26 \
    --freeze_mlp_singles 23 24 25 26 --freeze_attn_span ''
python methods/head_das.py --attribute calling_code --method dbm --site mlp_hidden --blocks 23-26 \
    --l1_coef 1e-4 --temperature_start 1e-2 --temperature_end 1e-2 --train_rows 4000 --eval_rows 4000
python methods/mask_overlap.py results/head_das/flags/*_dbm_*_mlp23-26/mask_selected.json

# NDM (Native Dictionary Masking) -- MLP-hidden site, shares dbm/'s engine
python methods/ndm/verify_sites.py --entity flags --attribute language --layer 16   # 1. is the hook right
python methods/ndm/ceiling_sweep.py --entity flags --attribute language \
    --layers 2 6 10 14 18 22 26 --sites mlp_hidden mlp_output residual              # 2. is there headroom
python methods/ndm/run_layer.py --entity flags --attribute language --layer 16 \
    --positions flag_ring1 --site mlp_hidden
python methods/ndm/layer_sweep.py --entity flags --attribute language \
    --layers 8 10 14 16 20 22 --positions flag_ring1 --site mlp_hidden
```

There is no build step, lint config, or test suite in this repo — it's a pipeline of
standalone scripts run directly with `python`, each stage feeding the next via files on
disk. `--dry_run` (Phase A) and `--limit N` (Phase A/C smoke tests) are the fast,
GPU-cheap way to validate a change before spending real GPU time on a full run.

`torchvision` is a required dependency of `sae.py` even though only images are used —
Qwen2.5-VL's `AutoProcessor` eagerly builds a video processor too, and that needs
torchvision present regardless. `methods/activations/`, `methods/dictionaries*/`
(large `.pt` checkpoints, one set fetched separately via `rclone` from Google Drive per
the README — GitHub's 100MB/file limit), `methods/external_data/`, `*.pt`, `*.npz` are
all gitignored.

## Tier-3 follow-ups: scripts/run_tier3.sh, FOLLOWUP_PLAN.md

`FOLLOWUP_PLAN.md` designs P1-P34 (the open questions in `CLAIM_CANDIDATES.md`), in priority
order; `scripts/run_tier3.sh` runs them (`smoke`, `session1..3`, `p1`..`p33`), always into
`results/tier3/`. New flags (all default to the old behaviour; tests in `tests/test_tier3_*.py`):
`vrh_ablation --n_random_movers`; `head_trace` puts a non-test `--split` in its tag;
`head_swap_vade --tuples_dir --alphas` (+ any entity's attributes); `text_entity_contrast
--mover_subsets` (writes `heads_rows.jsonl`); `head_decode_trace --heads`; `attr_head_trace
--rank_from --donor_attributes`; `attr_steer --direction_layer --continuous --attn_impl
--direction_scope`; `attribute_switch_sweep` scopes `field` / `tok:-K` and `--attention_sets`;
`attr_capture --prompts vade --template_index`; `head_das --init_from` (and `--mask_lr` now
reaches dbm's `mask`); `head_severed --freeze_mlp_span` takes several comma-list spans;
`position_sets` `idx:i,j,...`; animals `ATTRIBUTE_KEYWORDS`; `ceiling_sweep --out_suffix`;
`route_knockout` `name=queries:a-b[@image|@object|@background][+...]` (stacked parts are ONE
`EdgeKnockout.union` -- separate knockouts on a shared query row double-subtract),
`--install_heads`, `--entity brands|celebrities` (own-answer golds). `methods/cpu_followups.py`
holds the CPU-only re-analyses (`--out_dir` for new inputs, never the committed report).
**DBM's anomaly (Z1) is not the 518cf31 cache bug** -- DBM never shares a cache across position
specs; P1 decides it.

## X4: LLaVA-1.5-7B (a Vicuna / Llama-2 LM), scripts/run_x4_llava.sh

`methods/adapters/llava.py`, registered for `llava-1.5` / `llava-v1.5` `-hf` ids only (1.6/NeXT tile
with anyres; OneVision's LM is Qwen2):
- **Text stack:** `model.model.language_model.{layers,norm}`; `model.lm_head` untied and bias-free;
  32x32 heads of 128 (7B).
- **Image tokens:** CLIP ViT-L/14-336 gives 576 tokens in a 24x24 raster grid (CLS dropped,
  `vision_feature_select_strategy="default"`, asserted). VADE's 336px canvas is the native size, so
  there is no resize, no tiling and no processor kwargs, and each token covers exactly 14 canvas px.
- **Image block:** the processor expands `<image>` into 576 copies, with no wrapper tokens.
- **BOS:** the chat template (`USER: <image>\n{q} ASSISTANT: {prefill}`) does NOT write BOS.
  `_add_special` adds the tokenizer's only when the rendered text lacks it, and `_check_bos` asserts
  exactly one. `circuit_common.text_prompt` calls the adapter's `_add_special` if it has one, so
  LLaVA's text-entity runs get the same single BOS; adapters without it tokenize exactly as before.
- **Assistant header:** `assistant_start_col` finds `ASSISTANT:` as the largest column whose
  decoded suffix starts with it. SentencePiece splits the word over several tokens.
- `shares_object_grid = False`.

The launcher mirrors X3's, plus what X3 taught:
- `--n_rows_ceiling 128`;
- `--own_golds` routers at 16 countries;
- `X4_PATCH/X4_BLOCKS/X4_ROUTER_PATCH/X4_ROUTER_BLOCKS` overrides, so a hand-picked window is
  recorded in the command;
- `X4_SCORING`;
- no `--out` with `--positions_list` in smoke;
- a `crossmodal` step (X1 on LLaVA's consensus movers: heads in >= 3 of the 4 flags top-8s);
- `VADE_PROMPT_STYLE=what_is` (`X4_PROMPT_STYLE`) plus a prompt gate in `gate`. On images, LLaVA answers
  the default controlled wording with the country NAME (X9). `attribute_switch_sweep.PROMPT_STYLES`
  holds the candidates, and `methods/prompt_style_check.py` measures them. The env var is read at
  import and sets `question()`, `PREFILL` and `circuit_common.text_question`; when it is unset, every
  prompt is byte-identical to before (`tests/test_prompt_styles.py`). Only styles with one prefill
  and a paraphrase can be selected.

Tests: `tests/test_llava_adapter.py`. Its real-processor tests skip unless `llava-hf/llava-1.5-7b-hf`
is cached.

## X3: Idefics3-8B-Llama3 (a Llama-3.1 LM), scripts/run_x3_idefics3.sh

`methods/adapters/idefics3.py` (registered for any `*idefics3*` id): text stack
`model.model.text_model.{layers,norm}`, `model.lm_head` untied and bias-free, 32x32 heads of 128.
One 364px tile (`do_image_splitting=False`, also set on the processor at load) -> 169 tokens in
a 13x13 grid wrapped as `<fake><global-img><image>x169<fake>`; `<global-img>` is NOT a vocab
token (4 text tokens), so `_expand` calls the processor's own `replace_image_token`.
`shares_object_grid = False`. **BOS trap:** the chat template emits `<|begin_of_text|>` and the
default `processor(text=...)` call adds another; every tokenizer call here passes
`add_special_tokens=False` and `_check_bos` asserts exactly one. `extra` = `pixel_values`
[B,1,3,364,364] + bool `pixel_attention_mask`.

Generic non-Qwen routing: `head_swap_vade.prompt_inputs` / `build_batch(..., adapter=)` keep Qwen
on the old `apply_chat_template` path (bit-identical) and use `adapter.build_inputs` otherwise;
`attr_head_trace` concatenates `extra` generically; `ModelAdapter.assistant_start_col` (ChatML
default in base.py, overridden for Idefics3) replaces head_vocab_projection's `<|im_start|>`;
`attribute_switch_sweep --execution cached` refuses non-Qwen models. `adapters/qwen2_5_vl.py` is
deliberately untouched: attribute_switch_sweep hashes it into its run identity.
`attr_head_trace`'s default log/JSON tag gains `__<model slug>` for non-default models (its log
is opened in append mode, and the tag otherwise ignores the model).

`methods/circuit_windows.py` (CPU) derives a new model's `attr_head_trace` window
(`router --switch_dir`), `head_severed` heads + freeze spans (`severed --trace`) and a
relative-depth table (`depth --root R:N`). Its rules reproduce Qwen's hand-picked
15 / 15-22 and 22-27 / 23-26 / 24-27 from Qwen's own numbers (tested); never pass Qwen's
blocks to another model. `methods/vade_accuracy_sweep.py --processor_kwargs '{"do_image_splitting":
false}'` makes pruning see the same single tile. It runs VADE's `models/run_accuracy_sweep.py`
UNMODIFIED: it loads the module by path, swaps its `run_batch` and calls its `main()`. VADE's code
is never edited from this repo (tests: `tests/test_vade_accuracy_sweep.py`). Offline tests: `tests/test_idefics3_adapter.py`
(tiny random Idefics3 + the real tokenizer when cached).

## X15: Gemma-3 and Pixtral-12B adapters, notebooks/x15_cross_model_heads.py

`methods/adapters/gemma3.py` (`google/gemma-3-{4b,12b,27b}-it`) and `methods/adapters/pixtral.py`
(`mistral-community/pixtral-12b`, a LlavaForConditionalGeneration). Both have
`n_heads * head_dim != hidden_size` (Gemma-3-12B 16 x 256 = 4096 vs 3840; Pixtral 32 x 128 = 4096 vs 5120),
so **`adapter.head_dim(model)`, never `hidden // n_heads`**, and o_proj's input (the
`attn_head_output` site, every head patch's z) is `n_heads * head_dim` wide. The base-class default
reproduces the old value, so Qwen/Llama adapters are unchanged; head_trace / head_window_sweep /
head_swap_vade use it, the older role-check scripts (head_severed, vrh_ablation, head_vocab_projection,
circuit_common, mlp_lookup, ...) still compute `hidden // n_heads` and must be switched before they
run on these models.
- **Gemma-3 post-sublayer norms.** `h += post_attention_layernorm(attn(...))`, same for the MLP, so the
  residual contribution is the post-norm tensor: `get_attn_output_module` / `get_mlp_output_module`
  (new base methods, default = the attention / MLP module) return the norms, and `common/sites.py`'s
  `attn_output` / `mlp_output` and dla.py's components use them. `get_attn_block` stays the attention
  module (callers reach `.v_proj`, attention weights). `head_residual_writes` gives exact per-head
  writes with the post-norm's scale frozen at the full sum; head_trace's phase-1 ranking and phase-1c
  consistency check use it when an adapter overrides it. RMSNorm gain is `1 + weight` with `.eps`;
  no final-logit softcap (asserted).
- **Gemma-3 bidirectional image attention** needs `token_type_ids`, which nothing here passes: the
  adapter's `prepare_model` installs a forward pre-hook AND wraps `prepare_inputs_for_generation`
  (the checkpoint's `hybrid` cache builds the mask before forward). Tested against a no-cache
  full-recompute reference. Consequence: `seq:before` is NOT a null on Gemma. `image_token_id` is
  `<image_soft_token>` (262144), not `processor.image_token_id` (`<start_of_image>`).
- **Pixtral row breaks.** 21 x 21 `[IMG]` tokens with `[IMG_BREAK]` after each row: the image block
  is not contiguous. `common/entities.object_token_positions` accepts exactly that layout (one-token
  gap per row) and indexes by image-token rank, so flat index = row * 21 + col still.
- **Computed object boxes.** `ModelAdapter.object_location_override` (default None) lets both
  adapters supply `entity_ring1` = smallest whole-cell box containing `object_bbox_px`
  (InternVL3's convention, `adapters/base.containing_box_override`); VADE's own `models.<slug>`
  entry wins if one exists.
- `VADE_DEVICE=cpu` (these two adapters only) loads on CPU for smoke runs of the real CLIs on a tiny
  random checkpoint built with the real processor.

`methods/own_accuracy_prune.py` is VADE's accuracy sweep + prune_tuples rule through
`adapter.build_inputs` (VADE's scripts are not in the molab bucket), writing VADE's layout under
`<vade_root>/models/<slug>/`. `head_trace --null_ks K.. --null_draws N` adds block-matched random head
sets (top-k's per-block counts) to phase 3; `image_head_pipeline` passes them through.
`methods/x15_summary.py` reduces the pipeline outputs to k90 (smallest top-k install reaching 90% of the
image swap) with the null at k90. Tests: `tests/test_{gemma3,pixtral}_adapter.py`,
`tests/test_own_accuracy_prune.py`, `tests/test_x15_summary.py`.

## Review follow-ups (2026-12-08): scripts/run_review_gpu.sh, PAPER_RUNBOOK X16-X31

The GPU half of PAPER_TODO §10 (R9-R22). One launcher (`smoke`, `session1`, `session2`, `idefics3`,
`x16`..`x31`; `DRY=1` validates every command without a model), outputs under `results/review_gpu/`.
New options, all defaulting to the old behaviour (tests: `tests/test_review_followups.py`):
- `text_entity_contrast --image_entity_site object|ring1` (R9): image entity columns = the object's own
  tokens (Qwen geometry; asserts the image-token count, so other models refuse it).
  `--freeze_values ... other`: a third entity's clean values (another batch row whose base AND answer are
  neither of the pair's; @other covers only rows with such a donor, so compare arms on matched rows). Freeze records now go to `freeze_rows.jsonl`. `--text_order name_first` (R14):
  `circuit_common.text_question(..., order)` / `Model.text_order` open the text prompt with the name.
  `--crossmodal_mlp A-B` (R15): crossmodal also interchanges those blocks' last-token MLP outputs.
  The added options are left out of summary.json's config at their defaults.
- `readout_jacobian --gold own` (R11): fit units read at each item's own-answer DIVERGENCE POINT
  (`divergence_points`: force the deepest prefix shared with another value; candidates = the next
  tokens of every value with that prefix). Clean answers cached in `own_answers.json`.
- `circuit_compose --router_rank delta_dla` (R10b, X30): routers = the trace's phase-1 heads by |delta_dla|;
  `--question_donor text` (R15b, X31): the question donor Q is the text prompt naming C (left-packed,
  captured at its own last column), so routers are interchanged image<-text. Both omitted from
  summary.json's config at their defaults. Launcher steps x30 (session1) / x31 (session2).
- `text_entity_contrast --own_golds --condition_golds` (X28 fix): flags with the model's own answers as golds,
  and each condition (image / text) scored at its OWN divergence tokens (`condition_rows` stores the text golds
  under `r["text"]`; `for_cond(rows, cond)` swaps them in for every readout and prefix append). For Idefics3,
  which answers images in lowercase and text capitalised. Both default off; summary.json omits them then.
- `route_knockout` part suffix `#movers` / `#B.H,...` (R13): `EdgeKnockout(heads=...)` cuts only those
  heads' edges. The head list rides inside the part's group string (`split_group`), so parts stay
  3-tuples and every earlier spec parses identically.
