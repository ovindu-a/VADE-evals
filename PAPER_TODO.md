# Paper TODO: experiments for the final paper

How to use this file:
- Each item is an experiment, check or write-up step that the paper needs.
- When an item is done, tick it and strike it through: `- [x] ~~item~~`. Then add one line saying
  where the result is and what it showed.
- Add new items under the claim they serve. Never delete an item; strike it out instead.
- IDs (A3, P6, ...) refer to CLAIM_CANDIDATES.md and FOLLOWUP_PLAN.md.
- Priority: **[P0]** needed for submission, **[P1]** strongly expected by reviewers, **[P2]** nice to have.
- GPU commands for queued experiments live in `PAPER_RUNBOOK.md` (X-numbers), run as one batch.

Working story: **see → move → recall.** Movers (blocks 21-23) carry the whole entity. Routers (blocks
19-21) carry which attribute was asked. Last-token MLPs 23-26 look the fact up. The contrast with
text-LLM recall (Geva et al. 2023) is that the entity is moved first and the fact is recalled at the
answer position, not enriched at the subject.

---

## 0. Generality (biggest reviewer risk)

- [ ] **[P0]** Replicate movers, routers and the MLP lookup on a model whose language model is not
  Qwen (Gemma-3, Llama-3.2-Vision or Idefics3). Cover flags plus one other entity. InternVL3 shares
  Qwen2.5-7B's language model, so it does not count as generalization.
  - Chosen: **Idefics3-8B-Llama3** (Llama-3.1 LM; every architecture assumption holds).
    Llama-3.2-Vision is ruled out: its images enter by cross-attention, so there are no image
    positions. Gemma-3 is second choice (head_dim ≠ hidden/heads, post-sublayer norms).
  - [x] ~~Adapter + generic non-Qwen fixes~~ (2026-10-19) `methods/adapters/idefics3.py`;
    `head_swap_vade` / `attr_head_trace` / `head_vocab_projection` build prompts through the adapter
    (Qwen kept on its old path, so its inputs are unchanged); `--execution cached` is refused for
    non-Qwen models; `methods/vade_accuracy_sweep.py --processor_kwargs` (runs VADE's sweep unmodified). `tests/test_idefics3_adapter.py`
    (26 tests) passed off-pod on CPU torch 2.13 / transformers 5.16 with the real tokenizer, but
    without the 8B weights.
  - [x] ~~**X3** on Idefics3 (2026-10-19, RUN_REPORT_PAPER_BATCH2.md §4)~~:
    - **Movers:** a six-head consensus (16.9, 16.11, 16.18, 22.20, 24.1, 24.3) is shared across
      the five top-8s (p = 0.0005). The read is DISTRIBUTED over blocks 16-24: no window of ≤3
      blocks exceeds 4.7%, against Qwen's 21-23.
    - **Routers** exist and are redundant (all 192 heads needed for the shuffled-donor
      confirmation). They sit at blocks 12-17, depth 0.38-0.50, BEFORE the movers; on Qwen the
      two overlap.
    - **MLP lookup replicates on flags:** freezing MLPs 23-31 at base gives 0-4%, and freezing
      them @other writes that other country's value (63-79%). Brands is weak throughout.
    - **The 8-head install is weaker** (17-74% vs ~90% on Qwen).
  - [ ] **[P0]** X3's windows were CHOSEN BY HAND (mover patch 16 / blocks 16-24, router 12 /
    12-17). Both automatic rules misfired on noisy 32-row ceilings. Reviewers will ask, so:
    rerun stage 1 at n=128 (`--n_rows`) and make the plateau rules robust (smoothing, or a
    minimum run length), then check they reproduce the hand-picked windows.
  - [ ] **[P1]** Fix `run_x3_idefics3.sh smoke`: it passes `--out` together with
    `--positions_list` to ceiling_sweep. Document `--own_golds` (the pod's batch-2 change) in
    CLAUDE.md.
  - [ ] **[P0] X4: LLaVA-1.5-7B** (queued as batch 3, PAPER_RUNBOOK.md §3,
    `scripts/run_x4_llava.sh`). It is the reference VLM of the papers this work is positioned
    against, and a second non-Qwen language model (Vicuna / Llama-2). The run covers movers, routers,
    the MLP lookup, and X1's crossmodal swap on LLaVA's own consensus movers. Built in from X3:
    - n=128 stage-1 curves;
    - `--own_golds` routers;
    - recorded window overrides;
    - the smoke bug fixed.

    The adapter is `methods/adapters/llava.py`, with `tests/test_llava_adapter.py`: all 19 tests pass
    off-pod, including the 6 against the real tokenizer and processor (2026-10-21, no weights). The
    7B weights have never been loaded.
  - [x] ~~**X8: first LLaVA window search on molab**~~ (2026-10-23; notebook
    `notebooks/x8_llava_window.py` on the `molab` branch, run as `nb_oCxqTU2wvQwisbjXTb8qpr`).
    Setup: flags capital and language, 64 rows, unpruned tuples, text scoring. LLaVA's source accuracy
    on these rows is 39.1% (capital) and 65.6% (language).
    - **Stage 1 (residual swap):**
      - the image swap holds its full value through layer 16, then falls over layers 17-21;
      - the last-token swap rises over layers 18-25;
      - they cross around blocks 18-21;
      - the rule's handoff is 17-24 for capital (depth 0.53-0.78) and 14-26 for language. Language's
        patch layer of 14 is a one-row dip; its plateau really runs to 16.
    - **Stage 2 (all heads of a window installed at the last token, first-token transfer):**
      - **No compact window.** The best ≤3-block window carries only part of the transfer:
        | | best ≤3-block window | 17-24 | 17-26 | 17-31 (full coverage = image patch) |
        |---|---|---|---|---|
        | capital | 19-21: 12.7% | 46.0% | 57.1% | 76.2% |
        | language | 18-20: 39.7% | — | — (14-26: 84.5%) | 94.8% |
      - The full-coverage identity check passed on both.
    - **Reading:** like Idefics3 and unlike Qwen (21-23), LLaVA's image→text read is distributed. It
      starts around block 17, and blocks 25-31 still add about 20 points for capital: the entity keeps
      arriving late.
    - **Consequence for X4:** set `X4_BLOCKS` to a wide window (e.g. 17-26) for head_trace rather than
      expecting the ≤3-block rule to find one. Repeat at 128 rows on pruned tuples to confirm.
  - [x] ~~**X9: LLaVA logit-lens top-20 at the last prompt column**~~ (2026-10-23; notebook
    `notebooks/x9_llava_toptokens.py`, molab `nb_qCPZaox8HiqHevKKP3GmeS`). X7's `toptokens` phase
    (`mlp_lookup.py --phase toptokens --write_blocks 14..31`) on 8 flags x 4 questions, image vs
    country named in text, using the CONTROLLED prompts (`... of this country. ASSISTANT: Answer:`).
    - **On image prompts, LLaVA answers the country NAME to every question.** The 32 image rows give
      9 distinct answers ('Japan', 'Brazil', ...). The text-named prompts answer the asked value
      (Mexico City, MXN, Spanish, +254, ...), with one miss (Kenya / language -> 'Kenya').
    - **Lens, image:**
      - layers 16-18 hold noise;
      - the country name enters the top-20 at L19-21 and is rank 1 from about L20-26 (Japan rank 1 at
        L20; Egypt rank 4 at L22, rank 1 from L26);
      - question words ('capital', 'Capital', 'currency') appear at L22-24;
      - the asked value climbs from about L22 and peaks at L26-30: rank 1-2 for Tokyo L28, J(PY) L30,
        Japanese L28, Arab(ic) L26-28, C(airo) L32 rank 3;
      - it then loses to the name at the final layer.
    - **Lens, text:**
      - the name is rank 1 from L20-22;
      - question words appear earlier (L18);
      - the value reaches rank 1 at L28-32 (Japanese L28, C(airo) L30, E(GP) L32) and wins.
    - **Reading:** the entity arrives at the last column at L19-21. That matches X8's handoff (blocks
      18-21) and dates the read independently of patching. The value lookup happens late (L22-30),
      as on Qwen's MLPs 23-26 (scaled: 0.72-0.94 of depth vs 0.82-0.96). With an image, the name stays
      the strongest token and the model just names the country.
    - ~~**Consequence for X4:** the controlled `Answer:` prompts are invalid on LLaVA images.~~
      **Fixed (2026-10-23).**
      - `attribute_switch_sweep.PROMPT_STYLES` and `methods/prompt_style_check.py` were measured on
        all 84 flags on molab (X9 part B, `nb_QKxnszVdjcDx2jHtCmbwR1`). Image accuracy / name answers,
        capital / currency / language / calling:
        | style | image | text |
        |---|---|---|
        | default | 1/55, 0/51, 1/50, 0/55 | 79-95% |
        | **what_is** | 52/0, 40/1, 52/0, 37/0 | 76-95% |
        | answer_is | 23/35, 18/27, 29/24, 0/46 | 83-96% |
        | field_prefill | 56/0, 42/0, 61/0, 46/0 | 83-98% |
        | no_instruction | 56, 46, 67, 46 (not aligned) | 85-99% |
      - **Chose `what_is`:** "What is the {field} of this country?" with the same `Answer:` prefill.
        It keeps Qwen's design: the field appears only in the question, there is one differing column
        per attribute pair, and the paraphrase arm aligns. `field_prefill` is about 5 points better,
        but its prefill differs per attribute, which would put the field next to the answer and
        change what the routers see.
      - It is selected by `VADE_PROMPT_STYLE`; unset reproduces every earlier prompt (tested).
        `run_x4_llava.sh` exports it (`X4_PROMPT_STYLE`), and `gate` now includes a prompt gate.
      - **Re-checked with X9 under `what_is`** (`nb_K93aMdmYyukBbHWj2royvG`): image prompts answer
        Tokyo, JPY, Japanese, +81, Brasilia, ... The name still arrives at L19-21; the asked value
        overtakes it around L28 and is lens top-1 from L29 to 32.
    - Write-share tables are dominated by 'other'. LLaVA splits values into single-letter first
      tokens ('C', 'E', 'J'), so the class shares are noisy. MLPs 28-30 promote
      same-attribute-other-country tokens at 11-23% on image prompts, probably those letters.
  - [x] ~~**X10: once the entity is in the residual, do the MLPs write the value alone? (molab pilot)**~~
    (2026-10-23; `methods/attn_cutoff.py`, `notebooks/x10_attn_cutoff.py`, molab
    `nb_91y6DUATxjKP2rJn9R5CzG`).
    - **Setup:**
      - 16 flags × 4 attributes; prompt styles: default for Qwen and InternVL, `what_is` for LLaVA;
      - scored on rows the clean model gets right: Qwen 60/64, InternVL 41/64, LLaVA 33/64;
      - from block L on, the answer position is cut off at the last prompt token AND every generated
        token, so the whole answer must come from that position's own residual;
      - arms:
        - `attn_self`: attend only to itself; tested equal to a real attention mask;
        - `attn_zero`: the attention output is removed;
        - `mlp_zero`: control, the MLP output is removed instead.
    - **Answer kept, % correct:**
      | cut from | Qwen self / zero / mlp | InternVL self / zero / mlp | LLaVA self / zero / mlp |
      |---|---|---|---|
      | ≤ L16 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / ≤3 / ≤9 |
      | L18 | 0 / 0 / 0 | 0 / 0 / 2 | 0 / 30 / 9 |
      | L20 | 5 / 3 / 0 | 2 / 0 / 7 | 0 / 58 / 9 |
      | L22 | 50 / 13 / 0 | 71 / 15 / 12 | 0 / 79 / 21 |
      | L24 | **82** / 65 / **2** | **88** / 51 / **24** | 0 / 79 / 33 |
      | L26 | 88 / 80 / 43 | 95 / 42 / 63 | 6 / 82 / 46 |
      | L28 | — | — | 30 / 91 / 58 |
      | L30 | — | — | 70 / 94 / 85 |
    - **Logit lens** (median rank of the asked value at the answer position):
      - with attention cut, the value still climbs to rank 1 and tracks the clean curve:
        - Qwen, `attn_self@24`: 563 → 879 → 10 → 2 → 1 over L24-28 (clean: 563 → 50 → 6 → 2 → 1);
        - InternVL, `attn_self@22`: 1262 → 57 → 2 → 1;
        - LLaVA, `attn_zero@22`: 20 → 9 → … → 2, matching clean;
      - with the MLPs removed, the value stalls at rank 5-6 (Qwen `mlp_zero@24`, InternVL
        `mlp_zero@24`).
    - **Reading:**
      - **Qwen and InternVL (the same Qwen2.5-7B language model):** the answer position needs to read
        other positions only up to about block 22-23, the mover blocks 21-23. From L24 the value is
        written from the residual alone: 82-88% correct with attention cut, vs 2-24% with the MLPs
        cut. This is the "move, then look up in the MLPs" split, shown directly.
      - **LLaVA:** attention can go from about L20-22 (`attn_zero`: 58% at L20, 79% at L22), just
        after the name arrives (L19-21, X9). Removing its MLPs hurts less (21-58% kept), so the lookup
        is more spread out, as X8 also suggested.
    - **Caveat on `attn_self` for LLaVA:** it fails until L28. Forcing all attention weight onto the
      position itself is off-distribution for Llama-2, which normally parks most weight on an
      attention sink. `attn_zero` is the valid arm there. Both arms remove all information from
      other positions, so the better of the two is a lower bound on what the residual suffices for.
    - **Follow-ups:**
      - a sink-preserving arm (attend to the first token + itself);
      - 84 flags at step 1 around L18-26;
      - brands / celebrities;
      - Qwen's lens never shows the English NAME at median rank ≤ 10 at the answer position, unlike
        InternVL (L25) and LLaVA (L23).
        - **Checked, 2026-10-23:** re-read X7's saved top-20 tokens (8 flags × 4 questions).
        - **Chinese is part of the picture, but it hides no earlier arrival.**
          - L20-22 are 61-83% CJK tokens. These are noise: generic words such as 官方网站 "official
            website", 发展前景 "development prospects", 换句话 "in other words", and 快三, a lottery
            game.
          - At L23-26 the Chinese tokens turn semantic. They name the answer TYPE with
            Chinese-default prototypes: 英语/汉语/普通话/中文 (English / Chinese / Mandarin), 首都/京城
            (capital), 北京/华盛顿/拉萨 (Beijing / Washington / Lhasa), 人民币 (RMB), 本国 ("this
            country").
          - The country names also appear in Chinese: 墨西哥, 巴西, 西班牙, 德国, 印度, 埃及, 日本.
        - **Timing** (image prompts, 32 per layer; name in the top-20 in English / Chinese / either):
          | layer | English | Chinese | either | English name, median full-vocab rank |
          |---|---|---|---|---|
          | L23 | 0 | 0 | 0 | 11,800 |
          | L24 | 4 | 6 | 7 | 1,626 |
          | L25 | 11 | 17 | 20 | 85 |
          | L26 | 16 | 13 | 19 | 23 |
          | L28 | 20 | 5 | 21 | 12 |

          Text prompts are similar (L28: English 25/32, median rank 8).
        - **Reading:**
          - the name arrives at L24-25, right after the movers (21-23);
          - it shows up in Chinese first, peaking at L25, then switches to English;
          - it STAYS through L28, ranked behind the asked value.
        - **Why X10 said "never":** its threshold, a median English rank of 10 or better at one layer,
          is a near miss. Qwen's median reaches 12 at L28, against 1 for LLaVA. It also ignored the
          Chinese form. This agrees with the "Synthetic model" session's X7 table (median rank 11,800
          → 1,627 → 85 → 23 → 13 over L23-28), which was computed from the same data.
  - [ ] **[P1]** Brands routers on Idefics3. This is now possible, since X2b's per-entity prompts
    have landed, but it is not in batch 2: X3's `routers` step is flags-only. Needs `--own_golds`
    (Idefics3 answers in lowercase).
  - [ ] **[P2]** VADE `object_location.json` override for Idefics3's 13 × 13 grid. Only needed for
    object-set experiments (E11-style ring / side / seq positions); X3 uses `full_image` and
    `last_token` only.
- [ ] **[P0]** Run the full story on brands and celebrities, not just head localization:
  cross-question mover patching, router tracing, MLP 23-26 freezing (`head_severed --gold own`).
  - Already done: head localization, `head_severed` on hq_country / nationality /
    native_language, `head_vocab_projection`.
  - [x] ~~**X2** (2026-10-19): continuous mover install, cross-question patching, MLP freezing
    on founded_year / industry / occupation / birth_year~~ (RUN_REPORT_PAPER.md §4):
    - **Install:** flags' common10 transfers the entity facts at 96.0% (brands hq_country) and
      89-91% (celebrities nationality / native_language), above each entity's own top-8.
      Random heads 0-2%.
    - **Years:** last-token MLPs 22-27 write the answer. Frozen @base kills the install;
      @other lands on the third item's year 97-98%. The lookup replicates.
    - **Category attributes** (industry, occupation) barely move with the movers (0-14%), like
      the animals traits in P14. Occupation's `full_image` at L19 is also only 5.5%, so its
      information may leave the image earlier.
  - [x] ~~**X2r**, cross-question with common10 and own golds (2026-10-19,
    RUN_REPORT_PAPER_BATCH2.md §3.5)~~:
    - **Same question:** 70-86% (flags 81%).
    - **Another question:** 37-47%, and the shift (−21 to −34) survives step0.
    - **The shift depends on WHAT the donor was asked** (split by donor question, from the rows):
      - donor asked another entity fact (nationality ↔ native_language): 62-77% ≈ same, NO shift;
      - donor asked a year: 44-58%;
      - donor asked a category (industry, occupation): 16-34%, with the base answer kept 59-77%.
    - **B's answer to Q2 is 0% in every cell**, so the heads never carry the donor's extracted
      answer.
    - **Reading:** the movers carry entity identity, not attribute content, but how much entity
      they carry is gated by the TYPE of question. Category questions recruit little entity
      through these heads, consistent with category attributes taking another route (P14, X2).
      Flags' four attributes are all entity facts, which is why flags showed no such gating.
  - [ ] **[P1]** Gating follow-up: (a) the same per-donor-question split on flags (R11 rows, all
    entity facts, so the prediction is flat); (b) the mover heads' norm / name-rank write under
    category vs fact donor questions (head_vocab_projection on brands / celebrities by question).
  - [x] ~~**X2b**, routers, composition and text contrast on brands / celebrities (2026-10-19,
    RUN_REPORT_PAPER_BATCH2.md §3.2-3.4)~~:
    - **Routers replicate.** The question→last-token crossover falls in blocks 17-19 (flags 17-21),
      and the window rule gives 15 / 15-22 (= flags) and 16 / 16-22. Five of flags' router8
      recur in each entity's top-8, and four (21.0, 20.17, 20.18, 19.21) are in all three. BUT the
      top-8 alone transfers only 16-24%, against flags' 87%: off flags the routing is redundant,
      and the shuffled-donor confirmation needs all heads.
    - **Composition does NOT replicate with each entity's own heads:** compose B.A is 0% (brands)
      and 15.6% (celebrities, partial n=64), against flags' 78.8%. The whole window still
      composes, at 82-88%. Confound: the movers arm used each entity's top-8, which installs
      only 25-42%.
    - **Text contrast:** image and text runs share 7-8 of their top-10 heads. The entity arrives
      at the SAME depth when shown or named (L_e 12-13 in both). Freezing the readout 22-27
      kills the transfer in both conditions.
    - **Crossmodal:** cross ≈ same on both entities (modality-invariant payload, as X1), but at
      30-47% transfer. Same confound: the entity top-8, not common10.
  - [ ] **[P0]** Rerun X2b's compose and crossmodal with `--movers common10` (and router top-16).
    The two negative / weak X2b results used the weak entity top-8 movers, while common10
    installs at 89-96% on these entities.
- [ ] **[P1]** Relative-depth (~0.8) claim: Qwen2.5-VL-32B stage 1 (P34, F1). Otherwise weaken the
  claim to "late, block window per model".
- [ ] **[P1]** 3B two-step handoff: separate windows plus a continuous install for calling_code
  (P18, F2, F3).
- [ ] **[P2]** Per-model recognition accuracy, to attribute differences to the vision encoder (F4).

## 1. Movers carry the entity

- [x] ~~Held-out mover selection (P3, A3)~~ Selected on 59 countries, evaluated on 25: the selected
  set is identical to common10; transfer 72-98%, random 0-2%. `results/tier3/heldout_heads/`,
  `results/tier3/head_swap_vade_heldout/`
- [x] ~~Matched random null for zeroing the movers (P2)~~ −51 points vs ≤1.3 for random.
  `results/tier3/vrh_mover_random/`
- [x] ~~Replication of head_cross on new pairs (P5, Z4)~~ Every cell is within the CI.
  `results/tier3/head_cross_seed1/`
- [x] ~~Logit-level conjunction test (P9, A1)~~ `results/tier3/mover_subsets/`
- [ ] **[P1]** Write up P9's verdict: is the movers' effect superadditive (a true conjunction) or
  additive below a threshold? Compare singles, pairs and leave-one-out `ld` in `summary.json`.
- [x] ~~Continuous restore for calling_code (P11, A2)~~ Prefill 6.2% → continuous 95.3%. The
  multi-token artefact, not a second route. `results/tier3/decode_calling_code_k10/`
- [x] ~~Object vs background key knockout (P27, A9)~~ Object keys 94.4%, background 90.6%, all
  mover keys 45.1% (question route cut). `results/tier3/route_ko_groups/`
- [ ] **[P1]** Regional entity code: dose (α) install and continent probe (P28, A8).
- [ ] **[P1]** Settle the P5 caveat: under `--align matched`, the −16pp "donor asked a different
  question" shift is not yet attributable to content.

## 2. Image and text share the circuit

- [x] ~~Early entity-position freeze for text vs image (P22)~~ Text depends on early entity MLPs
  (0.9%), images much less (32.3%). `results/tier3/text_Le4_freeze/`
- [x] ~~**[P0]** Image-vs-text convergence (X1, `text_entity_contrast.py --phases crossmodal`)~~
  (RUN_REPORT_PAPER.md §3, 2026-10-19):
  - **Causal:** the movers' payload is modality-invariant. Text-run mover values installed into
    image runs transfer 91.7%, the same as image→image (91.7%); image→text is 88.8% vs 90.9%.
    The self donor keeps the base 99-100%, random heads 0%, and norm-matching changes nothing.
  - **Representation:** at the last token the image run matches the text run of the same
    country from layer 20 (centered top-1 32% at L19 → 92% at L20 → 100% from L23). Each mover's
    output alone identifies the country across modalities at 92-100%.
- [ ] **[P1]** X1 follow-ups:
  - **(a)** The answer position is cross-modally identifiable at L20-21, before the movers'
    blocks write, yet a last-token swap there does not transfer (ceiling_sweep). Report it as
    another decodable-not-causal case (G3), not as "convergence at L20".
  - **(b)** The entity site reads 80-99% centered from L1 (image tokens vs the name token). That
    is surprising: run a permutation null and check whether the vision encoder's output already
    lies in name-token space (consistent with D1/E1).
  - **(c)** Ridge (held-out, 42 candidates) is well below centered cosine at the entity site
    (20-60%). Find out why before quoting either number.
- [ ] **[P1]** Same-heads claim with a text-run head trace on brands/celebrities, not just flags.

## 3. Category vs entity attributes

- [x] ~~common10 installed on animals (P14, A10)~~ native_continent 49.6%; body_covering,
  habitat, reproduction and taxonomic_class 1-7%. `results/tier3/head_swap_animals/`
- [ ] **[P1]** Stage-1 curves at n=128 for the category-attribute timing (P16, D5).
- [ ] **[P1]** Animals text-position ceilings, looking for the two-hop route (P17, D6).
- [ ] **[P1]** Write a precise definition of "category attribute" (shared by a class and readable
  from appearance) vs "entity fact", and list which VADE attributes fall in each.

## 4. Routers carry the queried attribute

- [x] ~~Held-out routers and routers traced to block 27 (P6, B1)~~
  `results/tier3/attr_heads/`
- [x] ~~Reconcile router8 with P6's "top-32"~~ This is a ranking shift caused by late blocks. Router8
  holds: 87.3% held-out first-token sufficiency, 96% removed by restoring it. Write "8 heads", first
  token. `results/tier3/attr_heads/RECONCILE_ROUTER8.md`
- [x] ~~Per-attribute routers (P19, B8)~~ Every attribute's top-8 shares 7-8 heads with router8.
- [x] ~~Is block 19 a keystone? (P25, B7)~~ No; reword ATTRIBUTE_SWITCH_FINDINGS §2.
- [x] ~~Code rotation made causal (P12, B4)~~ The layer-17 direction does 0% at L22; L22's own
  direction gives 95.8%.
- [x] ~~Composition with router_k 16 (P20, B9)~~ The answer-format failure shrinks only slightly.
- [ ] **[P1]** Steering robustness: seeds, every-step application, sdpa vs eager (P24, B3).
- [ ] **[P1]** Attribute capture on VADE templates, for the prompt-format confound (P32, B5).
- [ ] **[P2]** Per-country steering directions (P33, C7).

## 5. Late MLPs do the lookup

- [x] ~~MLP 23-26 leave-one-out, MLP 25/27 at third-country values, new seed (P10)~~ The lookup is
  distributed over 23-26; MLP 25 is needed for calling_code; MLP 27 formats but does not decide.
  `results/tier3/severed_loo_n128_s1/`
- [x] ~~Gate=0.5 control for the trained DBM masks (P4)~~ Trained masks beat it by 18-43 final
  points. `results/tier3/head_das_gate0.5/`
- [ ] **[P1]** Readout rank sweep at the MLPs (P13, C5).
- [ ] **[P2]** Brands: cut late attention to the image during the install (P15, C6).

## 6. Payoff: mechanism → better disentangling edit (VADE)

- [ ] **[P0]** Headline comparison on VADE final score: the readout edit at MLPs 23-26 vs DAS, DBM,
  SAE and PCA at image positions, on every entity, at matched training budget.
- [ ] **[P0]** DAS at a matched training budget (P29, G4, Z6).
- [ ] **[P1]** Dictionary controls: random features, fixed layer (P30, G1, G2).

## 7. Methodological findings (side contributions)

- [x] ~~DBM above the full-swap ceiling (P1, Z1)~~ The eval path is sound: a learned blend beats the
  full swap at image positions. `results/tier3/dbm_identity/`
- [x] ~~Does the vision encoder spread the object into earlier tokens? (P8, D4)~~ `seq:before`
  reads 15.6%, so the encoder is not null before the object.
- [ ] **[P1]** Cached-decoding engine: P26 `--verify_cached` failed (max |dlogit| 0.23 sdpa). Either
  loosen the tolerance with a justification or fix the engine before citing attribute-switch numbers
  that used it.
- [ ] **[P2]** Token-edge knockout at n=64 (P31, Z12).
- [ ] **[P2]** Currency with 10 random draws (P21, E2).

## 8. Writing and positioning

- [ ] **[P0]** Related work and positioning: Geva et al. 2023 (dissecting recall), Neo et al.
  ICLR 2025, Zhang et al. (cross-modal information flow), Nikankin et al. 2025 (same task, different
  circuits), Park et al. (visual retrieval heads), Lietzow et al. Verify each one's exact claims.
- [ ] **[P0]** Cut to 3-4 headline claims; move the rest to the appendix.
- [ ] **[P1]** Fix stale numbers in docs before quoting them: Z2, Z3 (name-rank null 52.4), Z5, Z7,
  Z8, Z9 (CLAIM_CANDIDATES.md §Z).
- [ ] **[P1]** Report confidence intervals clustered by country throughout.
