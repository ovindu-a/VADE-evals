# X7 full run: flags, Qwen2.5-VL-7B (molab, RTX Pro 6000), 2026-10-22

**Source.**
- Notebook: `notebooks/x7_mlp_lookup.py`, forked to molab as `nb_ttGR2Z45naawZW66JNSxUc`.
- Command: `mlp_lookup.py --phase all`, default settings.
- Numbers are transcribed from the run's printed log. The raw `summary.json`, `compose_rows.jsonl` and
  `.npy` files are still on the molab machine (`/tmp/x7/VADE-evals/results/mlp_lookup/flags_full/`) and were
  not downloaded.

**Setup.**
- Grid: 84 flags x 4 attributes = 336 cells. Clean accuracy over the grid is 92.6%.
- Compose: 384 rows, each with four distinct gold first tokens, all four cells answered correctly by the clean model.
- Readout: first answer token.

## Compose (first answer token, % of 384 rows)

| layer | arm | expect | B.A | C.X | B.X | C.A | other |
|---|---|---|---|---|---|---|---|
| 22 | clean | C.X | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| 22 | actual | B.A | 6.5 | 0.8 | 0.0 | 72.4 | 20.3 |
| 22 | additive | B.A | 4.7 | 0.8 | 0.0 | 73.4 | 21.1 |
| 22 | swap_entity | B.X | 0.0 | 93.8 | 1.3 | 0.0 | 4.9 |
| 22 | swap_question | C.A | 0.5 | 1.3 | 0.0 | 81.8 | 16.4 |
| 22 | random_offset | C.X | 0.0 | 97.4 | 0.3 | 0.0 | 2.3 |
| 23 | clean | C.X | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| 23 | actual | B.A | 44.3 | 0.8 | 0.0 | 29.2 | 25.8 |
| 23 | additive | B.A | 41.7 | 1.0 | 0.0 | 32.8 | 24.5 |
| 23 | swap_entity | B.X | 0.0 | 52.3 | 37.8 | 0.3 | 9.6 |
| 23 | swap_question | C.A | 0.5 | 0.8 | 0.0 | 82.0 | 16.7 |
| 23 | random_offset | C.X | 0.0 | 93.0 | 0.0 | 0.0 | 7.0 |
| 24 | clean | C.X | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| 24 | actual | B.A | **74.5** | 1.0 | 0.0 | 5.7 | 18.8 |
| 24 | additive | B.A | **72.7** | 0.8 | 0.0 | 7.3 | 19.3 |
| 24 | swap_entity | B.X | 0.0 | 25.0 | 70.6 | 0.0 | 4.4 |
| 24 | swap_question | C.A | 0.5 | 1.6 | 0.0 | 80.2 | 17.7 |
| 24 | random_offset | C.X | 0.0 | 86.7 | 0.5 | 0.0 | 12.8 |
| 25 | clean | C.X | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| 25 | actual | B.A | **77.1** | 1.3 | 0.0 | 4.4 | 17.2 |
| 25 | additive | B.A | **71.9** | 2.1 | 0.0 | 4.9 | 21.1 |
| 25 | swap_entity | B.X | 0.0 | 27.3 | 69.5 | 0.0 | 3.1 |
| 25 | swap_question | C.A | 1.0 | 1.8 | 0.0 | 76.3 | 20.8 |
| 25 | random_offset | C.X | 0.0 | 84.4 | 0.3 | 0.3 | 15.1 |
| 26 | clean | C.X | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| 26 | actual | B.A | 76.0 | 8.3 | 0.0 | 3.6 | 12.0 |
| 26 | additive | B.A | 59.1 | 8.6 | 0.0 | 7.3 | 25.0 |
| 26 | swap_entity | B.X | 1.3 | 48.7 | 37.5 | 0.0 | 12.5 |
| 26 | swap_question | C.A | 1.3 | 13.0 | 0.0 | 59.9 | 25.8 |
| 26 | random_offset | C.X | 0.0 | 81.2 | 1.0 | 0.0 | 17.7 |
| 27 | clean | C.X | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 |
| 27 | actual | B.A | 74.0 | 10.4 | 0.0 | 4.2 | 11.5 |
| 27 | additive | B.A | 34.6 | 10.4 | 3.4 | 4.9 | 46.6 |
| 27 | swap_entity | B.X | 2.1 | 65.6 | 13.3 | 0.0 | 19.0 |
| 27 | swap_question | C.A | 1.6 | 26.0 | 0.0 | 33.3 | 39.1 |
| 27 | random_offset | C.X | 0.0 | 84.4 | 0.0 | 0.3 | 15.4 |

## Two-way variance shares at the last prompt column (item / attribute / interaction)

**Residual, layer L:**

| L | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| item | .098 | .121 | .173 | .098 | .126 | .153 | .343 | .426 | .341 | .315 | .296 |
| attr | .881 | .854 | .800 | .878 | .848 | .814 | .605 | .479 | .481 | .432 | .468 |
| inter | .021 | .024 | .027 | .024 | .027 | .033 | .052 | .095 | .178 | .253 | .237 |

**MLP neurons | MLP output, block b, with the class counts of the top-200 neurons:**

| block | neurons item / attr / inter | output item / attr / inter | top-200 classes item / attr / inter |
|---|---|---|---|
| 21 | .078 / .883 / .039 | .071 / .895 / .034 | 17 / 183 / 0 |
| 22 | .106 / .843 / .052 | .099 / .853 / .048 | 39 / 161 / 0 |
| 23 | .440 / .474 / .086 | .425 / .495 / .080 | 116 / 79 / 5 |
| 24 | .508 / .285 / .208 | .511 / .291 / .198 | 109 / 76 / 15 |
| 25 | .254 / .458 / .288 | .254 / .460 / .286 | 85 / 46 / 69 |
| 26 | .255 / .324 / .421 | .252 / .327 / .421 | 15 / 113 / 72 |
| 27 | .217 / .570 / .214 | .209 / .584 / .207 | 32 / 164 / 4 |

## Value test

The test takes each block's top-200 interaction neurons. It measures how much of their variance across countries is explained by the
attribute's value (eta^2) when that attribute is asked, and subtracts the same quantity when another attribute is asked.
The p-values come from 200 permutations, so the smallest possible p is 0.005.

| block | language (49 items, 8 values) | currency (EUR vs other) | calling zone (7 values) |
|---|---|---|---|
| 21 | +0.019 (null95 .009, p .005) | +0.000 (p .507) | -0.012 (p 1.0) |
| 22 | -0.004 (p .751) | +0.011 (null95 .002, p .005) | +0.018 (null95 .006, p .005) |
| 23 | +0.032 (null95 .008, p .005) | (not transcribed) | +0.013 (null95 .005, p .005) |
| 24 | +0.032 (null95 .010, p .005) | +0.005 (null95 .001, p .005) | +0.030 (null95 .004, p .005) |
| 25 | +0.059 (null95 .010, p .005) | +0.005 (null95 .002, p .005) | +0.030 (null95 .004, p .005) |
| 26 | +0.081 (null95 .014, p .005) | +0.018 (null95 .003, p .005) | +0.031 (null95 .005, p .005) |
| 27 | +0.149 (null95 .016, p .005) | -0.001 (p .731) | +0.032 (null95 .008, p .005) |

## Reading

1. **At layers 24-25 the late blocks compute the fact from a sum.**
   - At these layers the movers' blocks have finished but MLPs 24-26 have not yet run.
   - The `additive` vector (B's mean + A's mean, built without any (B, A) run) gives B's answer to A 72.7% / 71.9%
     of the time. The real (B, A) residual gives 74.5% / 77.1%.
   - A random offset of the same norm leaves C.X at 84-87%, and never produces B.A.
2. **The entity and the question can be edited independently there.**
   - Swapping only the entity component gives B.X (70.6% / 69.5%).
   - Swapping only the question component gives C.A (80.2% / 76.3%).
3. **The timing matches the circuit.**
   - At L22 the entity component has no effect. `swap_entity` keeps C.X at 93.8%, and `actual` / `additive` give
     C.A at 72-73%. The movers in blocks 22-23 still read image C and overwrite the installed entity.
   - The question component already works at L22 (81.8% C.A), because the routers (blocks 19-21) have finished.
4. **Additivity ends where the conjunction is built.**
   - The residual's interaction share is ≤3.3% through L23, which reproduces R13.1's ≤3.4%.
   - It then rises: 5.2% at L24, 9.5% at L25, 17.8% at L26 and 25.3% at L27.
   - In step with that, `additive` falls from 72% to 59% to 35% at L25-27, and the swaps stop working.
   - Interaction neurons are almost absent before block 24 (0-5 of the top 200). They peak at blocks 25-26
     (69 and 72 of the top 200, with interaction shares of 0.29 and 0.42), then drop again at block 27 (4).
   - This matches MLPs 25-26 as the lookup and MLP 27 as formatting (P10).
5. **Lookup neurons are partly keyed by the answer value.**
   - Language-value grouping under the language question, minus the same grouping under other questions, rises
     with depth: +0.03 at blocks 23-24, +0.06 at 25, +0.08 at 26, +0.15 at 27. Every one exceeds its permutation 95%.
   - The calling zone is flat at about +0.03 from block 24.
   - EUR is weak, at +0.005 to +0.018.
   - The effect sizes are modest. Most of the interaction is country-specific, not shared by countries with
     the same value.

**Caveats.**
- These are first-token readouts. The `other` share is ~17-21% even for `actual` at L24-25, so it is the same
  ceiling for every arm.
- One model, one entity (flags), controlled prompts.
