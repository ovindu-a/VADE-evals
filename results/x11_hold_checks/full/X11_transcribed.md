# X11 full (molab nb_5V4NrZQhqxgCfjrjk4dizs, commit 2955355, 2026-10-29) -- transcribed from the notebook log
84 flags x 4 attributes x 2 VADE templates = 672 generations per arm; 10 block-matched random draws (seed 0 / movers seed 1).

| arm | acc | capital | currency | language | calling_code | mover rank | rank=1 |
|---|---|---|---|---|---|---|---|
| clean | 89.0 | 91.1 | 77.4 | 93.5 | 94.0 | 1.60 | 93.9 |
| zero:park_vrh | 81.2 | 83.9 | 56.5 | 91.1 | 93.5 | 2.50 | 91.4 |
| zero:common10 | 38.2 | 39.9 | 23.2 | 77.4 | 12.5 | - | - |
| zero:common10:random0-9 | 88.1-90.2 | 90.5-91.1 | 73.8-82.1 | 92.3-94.6 | 93.5-94.6 | 1.59-1.69 | 93.2-94.0 |
| mean:common10 | 26.8 | 23.2 | 31.5 | 48.8 | 3.6 | - | - |
| mean:common10:random0-9 | 88.4-89.9 | 89.9-91.1 | 76.8-80.4 | 92.9-94.0 | 93.5-94.6 | 1.59-1.61 | 93.6-94.0 |

Per-draw rows (acc): zero r0..r9 = 89.4 89.7 90.2 88.1 89.3 88.8 90.2 88.7 89.6 88.4; mean r0..r9 = 89.9 89.4 89.3 88.8 88.4 89.3 89.0 88.5 89.4 89.3.

# X12 full (attention cut-off at the answer position; Qwen2.5-VL-7B; layer step 2) -- transcribed
% of rows the clean model answers correctly that stay correct, by cut-from layer L.

## flags (84 x 4 = 336 prompts; clean accuracy 92.6%)
| L | attn_self | attn_zero | mlp_zero |
|---|---|---|---|
| 20 | 2.9 | 1.9 | 0.0 |
| 22 | 50.2 | 15.1 | 0.0 |
| 24 | 79.4 (cap 95 curr 72 lang 93 call 56) | 66.9 (71/60/58/78) | 2.3 (5/0/4/0) |
| 26 | 89.1 (100/89/95/72) | 79.7 (79/81/68/90) | 43.7 (44/7/50/73) |
Clean lens: asked-value median rank 1 from L28; the English name never reaches median rank <= 10.

## celebrities (84 x 4 = 336 prompts; clean accuracy 81.5%)
| L | attn_self | attn_zero | mlp_zero |
|---|---|---|---|
| 20 | 24.8 | 0.0 | 5.1 |
| 22 | 53.3 | 9.9 | 10.6 |
| 24 | 72.3 (nat 99 occ 79 birth 11 lang 89) | 59.5 (60/38/88/61) | 24.5 (42/10/0/44) |
| 26 | 74.5 (99/86/4/94) | 74.1 (67/59/96/80) | 54.7 (79/10/45/91) |
Clean lens: asked value median rank 1 from L27.

## brands (rerun with 7d8504d; 128 brands x 3 attributes, AIRBUS skipped for industry; clean accuracy 79.6%)
| L | attn_self | attn_zero | mlp_zero |
|---|---|---|---|
| 20 | 16.7 | 1.3 | 0.7 |
| 22 | 55.1 | 16.7 | 13.4 |
| 24 | 79.0 (hq 98 found 36 indu 87) | 37.0 (35/11/58) | 31.1 (31/0/53) |
| 26 | 91.8 (100/76/93) | 63.9 (41/77/80) | 64.9 (85/52/50) |
Clean lens: name median rank <= 10 from L28; asked value median rank 1 from L27.
Determinism: the rerun's flags clean accuracy (92.6%) and lens ranks match the first run exactly.

# X13 crossmodal, brands (common10; divergence-token readout; 3 attributes pooled)
| recipient | n | movers<-same | movers<-cross | normmatch | cross:self | random10 |
|---|---|---|---|---|---|---|
| image | 176 | 52.8 [45-60] | 52.3 [45-60] | 52.3 | 0.0 | 0.6 |
| text | 178 | 51.1 [44-58] | 52.2 [45-59] | 52.8 | 0.0 | 0.0 |
(previous X2b run with the brands top-8 movers: 30-47%)

# X13 crossmodal, celebrities (common10; divergence-token readout; 4 attributes pooled)
| recipient | n | movers<-same | movers<-cross | normmatch | cross:self | random10 |
|---|---|---|---|---|---|---|
| image | 238 | 50.0 [44-56] | 52.5 [46-59] | 49.2 | 0.0 | 0.0 |
| text | 240 | 52.9 [47-59] | 52.5 [46-59] | 50.8 | 0.0 | 0.0 |

# X13 compose, brands (common10 movers + top-8 routers from x2b_attr_trace_brands; 32 items, 192 rows)
Eligible rows with four distinct golds n=48:
| arm | C.X | B.X | C.A | B.A | other |
|---|---|---|---|---|---|
| clean | 100.0 | 0 | 0 | 0 | 0 |
| movers | 45.8 | 39.6 | 0 | 0 | 14.6 |
| routers | 77.1 | 0 | 12.5 | 0 | 10.4 |
| compose | 39.6 | 27.1 | 4.2 | **0.0** | 29.2 |
| compose_random | 100.0 | 0 | 0 | 0 | 0 |
| target_window (blocks 19-23, ceiling) | 0 | 0 | 6.2 | 83.3 | 10.4 |
(previous X2b with the brands top-8 movers: 0/112)

# X13 compose, celebrities (common10 movers + top-8 routers; 32 items, 384 rows)
Eligible rows with four distinct golds n=114:
| arm | C.X | B.X | C.A | B.A | other |
|---|---|---|---|---|---|
| clean | 100.0 | 0 | 0 | 0 | 0 |
| movers | 38.6 | 47.4 | 0 | 0 | 14.0 |
| routers | 74.6 | 0 | 21.1 | 0 | 4.4 |
| compose | 38.6 | 18.4 | 6.1 | **12.3** | 24.6 |
| compose_random | 99.1 | 0 | 0 | 0 | 0.9 |
| target_window (ceiling) | 0 | 0 | 0 | 82.5 | 17.5 |
(previous X2b with the celebrities top-8 movers: 15.6%, n=64 partial)

# X14 readout_jacobian on celebrities (fit on 59 train items, eval on test tuples; attributes nationality/occupation/native_language)
cause / iso (%). "full" = continuous full swap at that site; readout = swap the readout subspace; isolated = readout minus the other attributes' readouts.

## head site (common10)
| target | clean | full | readout | isolated | random |
|---|---|---|---|---|---|
| nationality | 1.9/87.7 | 61.9/40.7 | 57.8/53.3 | 1.9/85.8 | 1.9/85.6 |
| occupation | 0.0/69.7 | 0.0/13.1 | 0.0/66.4 | 0.0/70.1 | 0.0/69.8 |
| native_language | 0.8/79.7 | 85.0/38.0 | 82.5/53.1 | 2.5/77.4 | 3.1/79.1 |

## MLP 23-26 (mlp_hidden, max_rank 128)
| target | clean | full | readout | isolated | random |
|---|---|---|---|---|---|
| nationality | 1.9/87.7 | 59.2/25.6 | 4.7/84.6 | 1.9/85.9 | 1.9/89.4 |
| occupation | 0.0/69.7 | 23.7/7.5 | 5.0/69.6 | 2.7/69.5 | 0.0/72.0 |
| native_language | 0.8/79.7 | 78.1/21.4 | 11.4/78.7 | 5.6/79.5 | 1.1/78.9 |
Geometry (MLP): isolated reach selectivity nationality 9.98, occupation 64.21, native_language 10.52; random ~1.
