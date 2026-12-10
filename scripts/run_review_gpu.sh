#!/usr/bin/env bash
# GPU follow-ups from the 2026-12-02 raw-data review (PAPER_TODO §10b/§10c, R9-R22), as
# PAPER_RUNBOOK.md X16-X31. One function per X-step; every output under results/review_gpu/.
#
#   bash scripts/run_review_gpu.sh smoke                  # every new code path at tiny size (~20 min)
#   bash scripts/run_review_gpu.sh session1               # P0 Qwen steps: x16 x17 x30 x18 x21 x22 (+ x20)
#   bash scripts/run_review_gpu.sh session2               # P1/P2 Qwen steps: x31 x19 x23 x24 x25 x26 x29
#   bash scripts/run_review_gpu.sh idefics3               # x27 x28 (Idefics3-8B-Llama3; prunes first if needed)
#   bash scripts/run_review_gpu.sh lane1                  # batch 5: x28 (Idefics3 chain)
#   bash scripts/run_review_gpu.sh lane2                  # batch 5: x23, x32 (Pixtral / Gemma-3 gate), x33 on Pixtral
#   bash scripts/run_review_gpu.sh x16 x20                # any steps by name
#
# DRY=1 bash scripts/run_review_gpu.sh <steps>: validate every command (--dry_run where the script has
# one, print the rest); no model is loaded.
# Run inside tmux. PY overrides the interpreter. Logs: logs/review_gpu/<step>_<stamp>.log.
# GPU=a100 (any 80 GB+ card, incl. molab's RTX Pro 6000) raises batch sizes only.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
VADE=${VADE_ROOT:-../VADE}
export VADE_ROOT=$VADE
STAMP=$(date +%Y%m%d_%H%M%S)
R=results/review_gpu
mkdir -p logs/review_gpu "$R"

BS_TEC= BS_CC= BS_JAC= BS_RK= BS_CEIL= BS_VRH= BS_DAS= BS_PIPE=
if [ "${GPU:-}" = a100 ]; then
  # head_trace / head_window_sweep keep their defaults: their shuffled-donor controls roll rows
  # WITHIN a batch (run_tier2.sh). vrh_ablation's clean-arm check (x26) sets its own sizes.
  BS_TEC=64 BS_CC=64 BS_JAC=64 BS_RK=64 BS_CEIL=64 BS_DAS=32 BS_PIPE=32
  echo "GPU=a100 batch profile: tec=$BS_TEC compose=$BS_CC jacobian=$BS_JAC route=$BS_RK ceiling=$BS_CEIL das=$BS_DAS"
fi
bs() { [ -n "$1" ] && echo "--batch_size $1"; return 0; }

DRY_OK="text_entity_contrast.py circuit_compose.py readout_jacobian.py route_knockout.py head_decode_trace.py vrh_ablation.py head_das.py own_accuracy_prune.py"
run() {  # run <step> <command...>; DRY=1: scripts with --dry_run run it, the rest are only printed
  local step=$1; shift
  if [ -n "${DRY:-}" ]; then
    local script need="" prev="" x; script=$(basename "$2")
    for x in "$@"; do [ "$prev" = "--trace" ] && [ ! -f "$x" ] && need=$x; prev=$x; done
    if [ -n "$need" ]; then
      echo "=== [dry $step] needs $need from the step before it (not checked)"
    elif [[ " $DRY_OK " == *" $script "* ]]; then
      echo "=== [dry $step] $*"; "$@" --dry_run > "logs/review_gpu/dry_${STAMP}.log" 2>&1 \
        && echo "    ok" || { echo "    FAILED:"; tail -5 "logs/review_gpu/dry_${STAMP}.log"; }
    else
      echo "=== [print $step] $*"
    fi
    return 0
  fi
  local log="logs/review_gpu/${step}_${STAMP}.log"
  local prev="" x
  for x in "$@"; do   # several scripts open --out without creating its directory
    [ "$prev" = "--out" ] && mkdir -p "$(dirname "$x")"
    prev=$x
  done
  echo "=== [$step] $* ==="
  local t0=$SECONDS
  "$@" 2>&1 | tee -a "$log"
  echo "    -> [$step] done in $(( (SECONDS - t0) / 60 )) min ($log)"
}

COMMON10=21.1,21.5,22.13,22.15,22.17,22.19,23.3,23.4,23.6,23.17
# Block-matched to common10 (2 / 4 / 4 heads in blocks 21 / 22 / 23, never a mover), drawn once
# with random.Random(20261208); PAPER_RUNBOOK X20 records the draw.
RAND10_A=21.7,21.18,22.1,22.11,22.21,22.25,23.5,23.13,23.18,23.23
ATTRS="language capital currency calling_code"
FLAGS_TRACE='logs/Qwen2.5-VL-7B-Instruct/flags/ndm/{a}/L1_0.0_T0-0_LR0_MLR0_CLIP1_full_image_attn_head_output_pruned/head_trace_patch21_blocks21-23.json'
trace_of() { echo "${FLAGS_TRACE//\{a\}/$1}"; }
# Idefics3-8B-Llama3 (X3): heads in >= 3 of the 4 flags top-8s of the committed pipeline traces
# (run_x4_llava.sh's consensus rule), and head_severed's late-MLP span from circuit_windows.
IM=HuggingFaceM4/Idefics3-8B-Llama3
ISLUG=Idefics3-8B-Llama3
IDF_MOVERS=16.9,16.11,16.18,22.20,24.1,24.3
IDF_LAYERS=$(seq -s ' ' 0 31)

# ================================================================ session 1 (P0)

x16() {  # R9: upstream image-vs-text freeze with the OBJECT's tokens as the image entity site
  local e mv
  for e in flags brands celebrities; do
    mv=(); [ "$e" = flags ] || mv=(--movers $COMMON10)
    run "x16_freeze_object_$e" $PY methods/text_entity_contrast.py --entity $e ${mv[@]+"${mv[@]}"} --phases curves freeze \
        --image_entity_site object --freeze_values base mean other $(bs "$BS_TEC") \
        --out_dir $R/x16_freeze_object/$e
  done
  # The old all-144-token site, same run, with the new `other` arm, for a same-code comparison.
  run x16_freeze_image_flags $PY methods/text_entity_contrast.py --entity flags --phases curves freeze \
      --freeze_values base mean other $(bs "$BS_TEC") --out_dir $R/x16_freeze_image/flags
}

x17() {  # R10: composition off flags at router_k 4 and 16 (k=8 is X13)
  local e k
  for e in brands celebrities; do
    for k in 4 16; do
      run "x17_compose_${e}_rk$k" $PY methods/circuit_compose.py --entity $e --movers $COMMON10 \
          --router_trace results/paper/x2b_attr_trace_$e.json --router_k $k --n_items 32 \
          --arms clean movers routers compose compose_random $(bs "$BS_CC") --out_dir $R/x17_compose/${e}_rk$k
    done
  done
}

x30() {  # R10b: composition with routers ranked on the ANSWER axis (|delta_dla|), not delta_resid
  # The delta_resid ranking's sufficiency curve dips at k=8 (heads 5-8 hurt); the DLA ranking shares
  # only 4 of its top-8 routers. Same rows/seed as X13 (k=8, delta_resid) and X17 (k=4/16).
  local e
  for e in brands celebrities; do
    run "x30_compose_dla_$e" $PY methods/circuit_compose.py --entity $e --movers $COMMON10 \
        --router_trace results/paper/x2b_attr_trace_$e.json --router_rank delta_dla --router_k 8 --n_items 32 --arms clean movers routers compose compose_random $(bs "$BS_CC") \
        --out_dir $R/x30_compose_dla/${e}_rk8
  done
}

x18() {  # R11: X14 refit, celebrities, own-answer divergence-point candidates, heads vs MLPs 23-26
  local att=(--attributes nationality occupation native_language)   # years: X14 left them out too
  run x18_readout_own_heads $PY methods/readout_jacobian.py --entity celebrities "${att[@]}" --gold own \
      --phase all $(bs "$BS_JAC") --out_dir $R/x18_readout_own/celebrities_heads
  run x18_readout_own_mlp $PY methods/readout_jacobian.py --entity celebrities "${att[@]}" --gold own \
      --phase all --site mlp_hidden --blocks 23-26 --max_rank 128 $(bs "$BS_JAC") \
      --out_dir $R/x18_readout_own/celebrities_mlp23-26
}

x20() {  # R13: same-pairs 2x2 route knockout, readout cut restricted to the 10 movers
  run x20_route_movers $PY methods/route_knockout.py --knockouts \
      "ro_movers=readout:21-23#movers" "ro_blocks=readout:21-23" "ro_random=readout:21-23#$RAND10_A" \
      "q_all=question:0-27" \
      "ro_movers_noq=readout:21-23#movers+question:0-27" "ro_blocks_noq=readout:21-23+question:0-27" \
      "ro_random_noq=readout:21-23#$RAND10_A+question:0-27" \
      "ro_movers_obj=readout:21-23@object#movers" "ro_movers_bg=readout:21-23@background#movers" \
      --q_layers 16 $(bs "$BS_RK") --out_dir $R/x20_route_movers
}

x21() {  # R14: text prompt with the name FIRST (where the image sits); curves + crossmodal
  local e mv
  for e in flags celebrities; do
    mv=(); [ "$e" = flags ] || mv=(--movers $COMMON10)
    run "x21_name_first_$e" $PY methods/text_entity_contrast.py --entity $e ${mv[@]+"${mv[@]}"} --text_order name_first \
        --phases accuracy curves crossmodal --n_pairs 128 $(bs "$BS_TEC") --out_dir $R/x21_name_first/$e
  done
}

x22() {  # R15: cross-modal interchange at the last-token MLPs 23-26 (+ the mover install, same rows)
  local e mv
  for e in flags brands celebrities; do
    mv=(); [ "$e" = flags ] || mv=(--movers $COMMON10)
    run "x22_crossmodal_mlp_$e" $PY methods/text_entity_contrast.py --entity $e ${mv[@]+"${mv[@]}"} --phases crossmodal \
        --crossmodal_mlp 23-26 --n_pairs 128 $(bs "$BS_TEC") --out_dir $R/x22_crossmodal_mlp/$e
  done
}

# ================================================================ session 2 (P1/P2)

x31() {  # R15b: cross-modal ROUTER interchange -- routers from a TEXT run (C named, asked A) into an
         # IMAGE run (C shown, asked X): C.X -> C.A? And image movers + text routers -> B.A?
  local e mv
  for e in flags brands celebrities; do
    mv=(); [ "$e" = flags ] || mv=(--movers $COMMON10 --router_trace results/paper/x2b_attr_trace_$e.json)
    run "x31_compose_textq_$e" $PY methods/circuit_compose.py --entity $e ${mv[@]+"${mv[@]}"} --question_donor text \
        --n_items 32 --arms clean movers routers compose compose_random $(bs "$BS_CC") \
        --out_dir $R/x31_compose_textq/$e
  done
}

x19() {  # R12: necessity of common10 as a function of where the entity enters (image patch layer)
  local a L T
  for a in language calling_code; do
    for L in 14 16 18 20 21; do
      if [ "$L" = 21 ]; then T=$(trace_of $a); else
        T=$R/x19_necessity/traces/${a}_patch$L.json
        [ -f "$T" ] || run "x19_trace_${a}_L$L" $PY methods/head_trace.py --entity flags --attribute $a \
            --patch_layer $L --positions full_image --blocks 21 22 23 --n_rows 64 --skip_knockout --out "$T"
      fi
      run "x19_decode_${a}_L$L" $PY methods/head_decode_trace.py --trace "$T" --heads $COMMON10 --head_ks 10 \
          --random_repeats 5 --limit 32 --out_dir $R/x19_necessity/${a}_L$L
    done
  done
}

x23() {  # R16: block-23 sublayer superadditivity at the last token, n=128
  local a
  for a in $ATTRS; do
    run "x23_block23_$a" $PY methods/ndm/ceiling_sweep.py --entity flags --attribute $a --positions last_token \
        --sites residual attn_output mlp_output attn_output+mlp_output --layers 21 22 23 24 --n_rows 128 \
        $(bs "$BS_CEIL") --out $R/x23_block23/$a.json
  done
}

x24() {  # R17: one full-coverage head_trace (phase-1c closed identity), blocks 21-27
  local a
  for a in language calling_code; do
    run "x24_full_coverage_$a" $PY methods/head_trace.py --entity flags --attribute $a --patch_layer 21 \
        --positions full_image --blocks 21 22 23 24 25 26 27 --n_rows 64 --out $R/x24_full_coverage/$a.json
  done
}

x25() {  # R18: layer-28 cells on post-fix code; seq:before per token at L0
  local a e at i spec
  for a in $ATTRS; do
    run "x25_l28_$a" $PY methods/ndm/ceiling_sweep.py --entity flags --attribute $a --positions last_token \
        --sites residual --layers 26 27 28 --n_rows 128 $(bs "$BS_CEIL") --out $R/x25_l28/$a.json
  done
  run x25_l28_currency_trace $PY methods/ndm/swap_trace.py --entity flags --attribute currency --positions last_token \
      --site residual --layers 27 28 --n_rows 384 --out_dir $R/x25_l28/swap_trace
  for e in flags brands celebrities; do
    case $e in flags) at=language;; brands) at=hq_country;; celebrities) at=nationality;; esac
    local tm=(); [ "$e" = flags ] || tm=(--text_match)
    run "x25_seqbefore_$e" $PY methods/ndm/ceiling_sweep.py --entity $e --attribute $at ${tm[@]+"${tm[@]}"} --sites residual \
        --positions_list seq:before ring:3 ring:4 --layers 0 1 2 --n_rows 128 $(bs "$BS_CEIL") --out_suffix _x25
  done
  spec=(); for i in $(seq 0 63); do spec+=("idx:$i"); done     # flags: flat 0-63 precede the object (64)
  run x25_seqbefore_pertoken_flags $PY methods/ndm/ceiling_sweep.py --entity flags --attribute language \
      --sites residual --positions_list "${spec[@]}" --layers 0 --n_rows 128 $(bs "$BS_CEIL") --out_suffix _x25
}

x26() {  # R19: clean-arm hygiene (vrh at batch 1 vs 16) and DBM masks at MLPs 23-26 with a real mask_lr
  run x26_vrh_bs1 $PY methods/vrh_ablation.py --lists park_vrh --n_random 0 --ablation zero --index_items 0 \
      --batch_size 1 --out_dir $R/x26_vrh_clean/bs1
  run x26_vrh_bs16 $PY methods/vrh_ablation.py --lists park_vrh --n_random 0 --ablation zero --index_items 0 \
      --batch_size 16 --out_dir $R/x26_vrh_clean/bs16
  local a s
  for a in language calling_code; do
    for s in 0 1; do
      run "x26_dbm_${a}_s$s" $PY methods/head_das.py --attribute $a --method dbm --site mlp_hidden --blocks 23-26 \
          --l1_coef 1e-4 --temperature_start 1e-2 --temperature_end 1e-2 --mask_lr 1e-2 --epochs 2 \
          --train_rows 4000 --eval_rows 4000 --batch_size ${BS_DAS:-32} --grad_accum_steps 2 --seed $s \
          --out_dir $R/x26_dbm_mlr/${a}_s$s
    done
  done
}

x29() {  # R22: nested discovery -- choose the WINDOW on the 59 train countries too; 100-draw null
  local a d=$R/x29_nested
  for a in $ATTRS; do
    run "x29_ceiling_img_$a" $PY methods/ndm/ceiling_sweep.py --entity flags --attribute $a --split train \
        --sites residual --positions full_image --layers $(seq -s ' ' 0 28) --n_rows 32 $(bs "$BS_CEIL") \
        --out $d/$a/ceiling_full_image.json
    run "x29_ceiling_last_$a" $PY methods/ndm/ceiling_sweep.py --entity flags --attribute $a --split train \
        --sites residual --positions last_token --layers $(seq -s ' ' 0 28) --n_rows 32 $(bs "$BS_CEIL") \
        --out $d/$a/ceiling_last_token.json
    [ -n "${DRY:-}" ] && { echo "    (dry: window selection needs the ceiling JSONs)"; continue; }
    local sel
    sel=$($PY - "$d/$a" <<'EOF'
import json, sys
sys.path.insert(0, ".")
from methods.image_head_pipeline import select_handoff
d = sys.argv[1]
h = select_handoff(json.load(open(f"{d}/ceiling_full_image.json")), json.load(open(f"{d}/ceiling_last_token.json")), 28)
json.dump({k: v for k, v in h.items() if "curve" not in k}, open(f"{d}/handoff.json", "w"), indent=1)
print(h["patch_layer"], *h["window_range"])
EOF
)
    local P LO HI
    read -r P LO HI <<<"$sel"
    echo "x29 $a (train): patch_layer=$P window_range=$LO-$HI"
    run "x29_windows_$a" $PY methods/head_window_sweep.py --entity flags --attribute $a --split train \
        --patch_layer $P --range $LO $HI --max_len 3 --n_rows 64 --out $d/$a/windows.json
    $PY - "$d/$a" <<'EOF' | tee -a "logs/review_gpu/x29_select_${STAMP}.log"
import json, sys
sys.path.insert(0, ".")
from methods.image_head_pipeline import select_window
d = sys.argv[1]
w = select_window(json.load(open(f"{d}/windows.json")))
json.dump(w, open(f"{d}/window.json", "w"), indent=1)
print(f"x29 {d.rsplit('/', 1)[-1]}: train-selected window {w['label']} (test-selected was 21-23)")
EOF
  done
  # The null: P3's train-ranked top-10 vs 100 random 10-sets from the same blocks, on test rows.
  for a in language capital; do
    run "x29_null_$a" $PY methods/head_decode_trace.py --trace results/tier3/heldout_heads/${a}_train_b21-23.json \
        --split test --head_ks 10 --random_repeats 100 --skip_necessity --limit 32 --out_dir $d/null_$a
  done
}

# ================================================================ Idefics3 (X3's model)

idefics3_prep() {  # pruned tuples for Idefics3 (skipped when ../VADE/models/<slug>/ already has them)
  if [ -z "${DRY:-}" ] && [ -f "$VADE/models/$ISLUG/flags/tuples/language/test.jsonl" ] && \
     [ -f "$VADE/models/$ISLUG/brands/tuples/hq_country/test.jsonl" ]; then
    echo "idefics3_prep: pruned tuples present"; return 0
  fi
  run idefics3_prune_flags $PY methods/own_accuracy_prune.py --model_id $IM --entities flags --attributes $ATTRS
  run idefics3_prune_brands $PY methods/own_accuracy_prune.py --model_id $IM --entities brands --attributes hq_country
}

x27() {  # R20: Idefics3 two-wave windows; phase 3 at k = 10/12/14 on the two-wave window
  idefics3_prep
  local a d=$R/x27_idefics3_windows
  for a in $ATTRS hq_country; do
    local e=flags tm=(); [ "$a" = hq_country ] && { e=brands; tm=(--text_match); }
    run "x27_windows_$a" $PY methods/head_window_sweep.py --model_id $IM --entity $e --attribute $a ${tm[@]+"${tm[@]}"} \
        --patch_layer 16 --range 16 24 --max_len 3 --extra_windows 16-19 24 16.17.18.19.24 16.24 --n_rows 64 \
        --out $d/${e}_$a/windows.json
    run "x27_trace_$a" $PY methods/head_trace.py --model_id $IM --entity $e --attribute $a ${tm[@]+"${tm[@]}"} \
        --patch_layer 16 --positions full_image --blocks 16 17 18 19 24 --n_rows 64 \
        --knockout_ks 4 8 10 12 14 16 24 --null_ks 10 12 14 --null_draws 3 --control_k 8 12 \
        --out $d/${e}_$a/head_trace_b16-19.24.json
  done
}

x28() {  # R21: the shared-circuit chain on Idefics3 -- handoff curves both modalities, head install,
         # image<->text interchange (movers + late MLPs), late-MLP freeze
  idefics3_prep
  # Golds: Idefics3 answers flags IMAGE prompts in lowercase (' luxembourg.') and TEXT prompts capitalised,
  # so the stored-label token golds made every image row ineligible (the 2026-12-09 smoke: 0 image rows,
  # `entity-site curve never transfers`). --own_golds scores against the model's own answers and
  # --condition_golds lets each condition keep its own answer tokens. New output dirs: the failed smokes
  # under smoke/x28_idefics3* are kept as they are.
  local G=(--own_golds --condition_golds)
  run x28_smoke_idefics3 $PY methods/text_entity_contrast.py --model_id $IM --entity flags --movers $IDF_MOVERS \
      "${G[@]}" --attributes language --layers 4 16 --phases accuracy curves heads freeze crossmodal \
      --freeze readout:23-31 --freeze_values base mean other --crossmodal_mlp 23-31 --n_pairs 16 \
      --out_dir $R/smoke/x28_idefics3_owngolds
  run x28_chain_idefics3 $PY methods/text_entity_contrast.py --model_id $IM --entity flags --movers $IDF_MOVERS \
      "${G[@]}" --layers $IDF_LAYERS --phases accuracy curves heads freeze crossmodal \
      --freeze readout:16-22 readout:23-31 entity:+0-+5 --freeze_values base mean other \
      --crossmodal_mlp 23-31 --n_pairs 128 $(bs "$BS_TEC") --out_dir $R/x28_chain_idefics3_owngolds/flags
}

# ================================================================ smoke

smoke() {  # every changed path at tiny size; outputs under $R/smoke (delete freely)
  local S=$R/smoke
  run smoke_x16 $PY methods/text_entity_contrast.py --entity flags --attributes language --phases curves freeze \
      --layers 4 14 20 --image_entity_site object --freeze readout:23-26 entity:+0-+2 \
      --freeze_values base mean other --n_pairs 6 --out_dir $S/x16
  run smoke_x17 $PY methods/circuit_compose.py --entity brands --movers $COMMON10 \
      --router_trace results/paper/x2b_attr_trace_brands.json --router_k 4 --n_items 2 \
      --arms clean movers routers compose compose_random --out_dir $S/x17
  run smoke_x31 $PY methods/circuit_compose.py --entity flags --question_donor text --n_items 2 \
      --arms clean routers compose --out_dir $S/x31
  run smoke_x18 $PY methods/readout_jacobian.py --entity celebrities --attributes nationality occupation --gold own \
      --phase all --site mlp_hidden --blocks 23-26 --max_rank 16 --items_limit 6 --probes 1 --limit_pairs 3 \
      --out_dir $S/x18
  run smoke_x20 $PY methods/route_knockout.py --attributes language --n_pairs 4 --q_layers 16 --knockouts \
      "ro_movers=readout:21-23#movers" "ro_movers_noq=readout:21-23#movers+question:0-27" \
      "ro_random=readout:21-23#$RAND10_A" --out_dir $S/x20
  run smoke_x21_x22 $PY methods/text_entity_contrast.py --entity flags --attributes language --text_order name_first \
      --phases curves crossmodal --layers 4 14 20 --crossmodal_mlp 23-26 --n_pairs 6 --out_dir $S/x21_x22
  run smoke_x19 $PY methods/head_trace.py --entity flags --attribute language --patch_layer 16 \
      --positions full_image --blocks 21 22 23 --n_rows 4 --skip_knockout --out $S/x19_trace.json
  run smoke_x19_decode $PY methods/head_decode_trace.py --trace $S/x19_trace.json --heads $COMMON10 --head_ks 10 \
      --random_repeats 1 --limit 2 --out_dir $S/x19_decode
  run smoke_x25 $PY methods/ndm/ceiling_sweep.py --entity flags --attribute language --sites residual \
      --positions_list seq:before idx:0 idx:63 --layers 0 --n_rows 4 --out_suffix _x25smoke
}

x28b() {  # X28 rerun with casing-agnostic cross-modal scoring (readout_metrics src_alt/base_alt, records
          # carry `pick`). Batch 5's first chain scored a donor-cased answer (' Luxembourg' into an image run
          # that answers ' luxembourg') as `other`. Same command otherwise; new dir, the first run is kept.
  idefics3_prep
  run x28b_chain_idefics3 $PY methods/text_entity_contrast.py --model_id $IM --entity flags --movers $IDF_MOVERS \
      --own_golds --condition_golds --layers $IDF_LAYERS --phases accuracy curves heads freeze crossmodal \
      --freeze readout:16-22 readout:23-31 entity:+0-+5 --freeze_values base mean other \
      --crossmodal_mlp 23-31 --n_pairs 128 $(bs "$BS_TEC") --out_dir $R/x28_chain_idefics3_owngolds_v2/flags
}

x32() {  # batch 5: the gate for a third language-model family (X15's first two stages, off molab).
         # Per model: verify_sites (are the hooks on the right tensors) and own_accuracy_prune (does it
         # recognise our entities; writes pruned tuples under ../VADE/models/<slug>/, which every later
         # step needs). Pixtral first (not gated); Gemma-3 needs HF_TOKEN from an account that accepted
         # its licence. A failure is reported and the lane moves on to the next model.
  local m L
  for m in mistral-community/pixtral-12b:20 google/gemma-3-12b-it:24; do
    L=${m##*:}; m=${m%:*}
    local slug; slug=$(basename "$m")
    { run "x32_verify_$slug" $PY methods/ndm/verify_sites.py --model_id $m --entity flags --attribute language \
          --layer $L --positions full_image &&
      run "x32_prune_flags_$slug" $PY methods/own_accuracy_prune.py --model_id $m --entities flags \
          --attributes $ATTRS $(bs "$BS_PIPE") &&
      run "x32_prune_brands_$slug" $PY methods/own_accuracy_prune.py --model_id $m --entities brands \
          --attributes hq_country $(bs "$BS_PIPE"); } || echo "    !! x32: $m FAILED -- see its log; continuing"
    if [ -z "${DRY:-}" ]; then   # accuracy into the repo, where x15_summary reads it (never overwritten)
      mkdir -p "results/x15_cross_model_heads/$slug/accuracy"
      cp -n "$VADE/models/$slug/stats/"*_accuracy.json "$VADE/models/$slug/stats/"*_prune_summary.json \
         "results/x15_cross_model_heads/$slug/accuracy/" 2>/dev/null || true
    fi
  done
}

x33() {  # batch 5: X15's head discovery (image_head_pipeline stages 1-3, block-matched null) on a model
         # that passed x32. Usage: x33 <model_id> <n_layers> <n_heads>. Skipped (not failed) when x32 left
         # no pruned flags tuples for it, so the lane goes on. Outputs as PAPER_RUNBOOK X15.
  local m=$1 L=$2 H=$3 slug; slug=$(basename "$1")
  if [ -z "${DRY:-}" ] && [ ! -f "$VADE/models/$slug/flags/tuples/language/test.jsonl" ]; then
    echo "    !! x33: no pruned flags tuples for $slug (x32 failed or not run) -- skipped"; return 0
  fi
  run "x33_pipeline_$slug" $PY methods/image_head_pipeline.py --model_id $m --entity flags \
      --attributes language capital --n_layers $L --n_heads $H --n_rows_ceiling 64 --n_rows 64 --scoring text \
      --knockout_ks 1 2 3 4 6 8 12 16 24 32 48 64 96 --null_ks 1 2 3 4 6 8 12 16 24 32 48 64 96 --null_draws 3 \
      --control_k 1 2 4 8 16 --out_root results/x15_cross_model_heads/$slug/pipeline \
    || echo "    !! x33: $slug pipeline FAILED -- see its log; continuing"
  run "x33_summary_$slug" $PY methods/x15_summary.py || echo "    !! x33: x15_summary FAILED; continuing"
}

[ $# -gt 0 ] || { echo "usage: $0 smoke|session1|session2|followup|lane1|lane2|gemma|idefics3|x16..x32 ..."; exit 1; }
for step in "$@"; do
  case $step in
    session1) x16; x17; x30; x18; x20; x21; x22 ;;
    session2) x31; x19; x23; x24; x25; x26; x29 ;;
    followup) x31; x29; x19; x23 ;;         # batch 5: the session-2 steps that close claims (PAPER_RUNBOOK)
    idefics3) x27; x28 ;;
    lane1) x28 ;;                           # batch 5 (PAPER_RUNBOOK §Batch 5)
    gemma) x33 google/gemma-3-12b-it 48 16 ;;   # deferred from batch 5: X33 on Gemma-3 (needs x32's tuples)
    lane2) x23; x32; x33 mistral-community/pixtral-12b 40 32 ;;
    smoke|x16|x17|x18|x19|x20|x21|x22|x23|x24|x25|x26|x27|x28|x28b|x29|x30|x31|x32|idefics3_prep) $step ;;
    *) echo "unknown step: $step"; exit 1 ;;
  esac
done
