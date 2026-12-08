# Audit D: routers, attribute switch, composition, gate (raw rows)

All numbers recomputed from raw rows with scratch scripts (python3/json). No repo files modified.

## D1. Flags composition (results/circuit_compose/flags/rows.jsonl, 768 rows, 548 eligible)

Recomputed eligible: compose B.A 432/548 = 78.8% (matches summary), other 17.7%, B.X 2.4%, C.A 0.9%.
Movers B.X 91.8%, routers C.A 85.6%, target_window 92.2%, target_circuit 80.3%, compose_random C.X 99.1%.

### Per attribute pair (X = asked on recipient/mover question, A = routed attribute); compose B.A on eligible
| X -> A | n | compose B.A | routers-alone C.A |
|---|---|---|---|
| calling_code->capital | 52 | 100% | 98.1% |
| currency->capital | 48 | 100% | 95.8% |
| language->capital | 48 | 100% | 97.9% |
| capital->language | 48 | 95.8% | 89.6% |
| language->currency | 40 | 90.0% | 95.0% |
| currency->calling_code | 43 | 83.7% | 90.7% |
| capital->calling_code | 52 | 75.0% | 92.3% |
| capital->currency | 48 | 75.0% | 93.8% |
| language->calling_code | 43 | 72.1% | 93.0% |
| calling_code->currency | 43 | 58.1% | 90.7% |
| currency->language | 40 | 47.5% | 40.0% |
| calling_code->language | 43 | 37.2% | 39.5% |

The 78.8% headline averages a range of 37%-100%. Composing INTO capital is perfect (3/3 pairs at 100%).
Composing into language from a code-format question (currency, calling_code) is <50%, and there the
ROUTERS ALONE already fail (40% / 39.5%): router8 does not carry "language" when the base question is
code-formatted. Conditional: P(compose ok | routers arm ok) = 395/469 = 84.2%; P(compose ok | routers fail)
= 37/79 = 46.8%; P(compose ok | movers fail) = 36/45 = 80.0% (mover failure does not predict compose failure).

### What the 17.7% "other" actually is (97 eligible rows)
- 29: currency asked, a wrong 3-letter code (e.g. B=ES gold EUR -> ' ESP' (peseta/ISO country), B=LA LAK -> ' KIP'
  (the currency's name, semantically correct), TZ TZS -> ' TSH', UY UYU -> ' USD', ET ETB -> ' BBD', LY LYD -> ' BHD').
- 28: language asked, output is a 2-3 letter code (' ITA', ' ESP', ' DE', ' ES', ' ENG', ' GR', ' UKR', ' TH'): the right
  ENTITY (B) in the code FORMAT of the base question. Exactly the routers-fail pairs above.
- 23: calling code asked, output = B's gold followed by extra digits (' 392' for 39, ' 511' for 51, ' 520' for 52,
  ' 644' for 64, ' 300' for 30, ' 539' for 53, ' 570' for 57, ' 844' for 84). Whole-word matcher scores these as other.
- 9 other numbers; 8 misc incl. ' 阿拉伯语' (Arabic, in Chinese: correct entity+attribute, wrong output language),
  ' Fiji', ' Luganda', ' Chichewa', ' Portuguese', ' es' x2.

### Calling-code termination failure (new, not reported)
Split by digit length of B.A gold (eligible rows, A=calling_code); (n, not-B.A, of which = B gold + extra digits):
- compose: 2-digit B.A: 24/54 fail (23 are gold+extra digits); 3-digit B.A: 8/84 fail (0 extra-digit).
- target_window (every head of blocks 19-23 from the target run, the "ceiling"): 2-digit 28/54 fail (28 extra-digit); 3-digit 7/84.
- target_circuit: 2-digit 20/54 (19 extra-digit); 3-digit 16/84.
So the 2-digit-code failures are not a circuit failure: even the full-window ceiling emits the right first digits and does not
STOP. EOS/length is decided outside the patched heads/blocks (base context asked a non-numeric question). Counting
"B gold + extra digits" as transfer raises compose to (432+23)/548 = 83.0%. This also means target_window is not a clean
ceiling for calling_code.

## D2. Why composition fails off flags (brands/celebrities rows)

Files: results/paper/x2b_compose_brands/rows.jsonl (376 rows, 112 eligible; brand-traced 8 movers),
results/paper/x2b_compose_celebrities/rows.jsonl (256 rows, PARTIAL run: summary_partial256.json has no config/movers/routers),
results/x11_hold_checks/full/raw/x13_compose_{brands,celebrities}/rows.jsonl (192/384 rows, 48/114 eligible; flags common10 movers + entity-traced router8).

Eligible-row arm outcomes (recomputed):
| run | movers B.X | routers C.A | routers C.X (no switch) | compose B.A | target_circuit B.A | target_window B.A |
|---|---|---|---|---|---|---|
| flags | 91.8% | 85.6% | 3.3% | 78.8% | 80.3% | 92.2% |
| x2b brands | 25.0% | 8.9% | 82.1% | 0/112 = 0% | 0.9% | 82.1% |
| x13 brands | 39.6% | 12.5% | 77.1% | 0/48 = 0% | (not run) | 83.3% |
| x2b celebs (partial) | 42.2% | 21.9% | 68.8% | 15.6% | 17.2% | 87.5% |
| x13 celebs | 47.4% | 21.1% | 74.6% | 12.3% (14/114) | (not run) | 82.5% |

Hypothesis (concrete, from rows): composition off flags fails because the ROUTER SET does not switch the question
(routers-alone leaves the base question's answer C.X in 69-82% of eligible rows), and secondarily because movers transfer
only 25-47%. It is NOT the window: target_window (all 140 heads of blocks 19-23 from the target run) gives 82-88% B.A on both
entities, so the information passes through those blocks; and target_circuit (the named 18 heads all from ONE consistent target
run) is ~equal to compose (brands 0.9%, celebs 17.2%), so cross-run mixing is not the problem either. The named heads are
simply not sufficient for these entities.

Per-pair, ALL composition success off flags comes from one attribute pair family on celebrities:
- x13 celebs: native_language->nationality 9/9 = 100%, nationality->native_language 5/9 = 56%; every other one of the 10 pairs 0%.
  14/14 successes are in these two pairs. Same in x2b celebs: 6/6 and 3/5; the only other success is 1/7 native_language->occupation.
- Those two attributes share answer FORMAT and much of the value space (nationality "French"/language "French"; demonym vs language
  name), and the routers arm alone also works only there (100% and 83-89% C.A). So the 12-16% headline for celebrities is
  essentially "nationality<->native_language", the one pair where a weak/partial question switch plus a format-compatible base
  question suffices. Composition into or out of occupation/birth_year: 0/all, every row.
- brands: 0 successes in all 6 pairs in both runs; routers arm C.A max 40% (hq_country->founded_year), 0% for 3 pairs.
- What failures output: brands industry<-hq_country (x13) 11/11 = B.X (B's HQ country: movers worked, question did not switch);
  industry->X rows 22/23 and 11/11 = C.X (nothing moved); founded_year base rows -> 'other' (years). Celebs occupation-base rows:
  C.X in 13/13, 11/11, 11/11 (complete no-op); nationality->occupation 11/11 = B.X.

### Root cause candidate: router8 sits at a TROUGH of a non-monotone sufficiency curve off flags
From the attr_head_trace JSONs the routers were taken from (phase 3 = install top-k heads, first-token donor rate):
- flags (logs/attr_head_trace/flags/..._n84.json, n=1008): k=1 0.4%, 2 4.6%, 4 59.3%, 8 87.0%, 16 94.2%, 32 95.0% (monotone).
- brands (results/paper/x2b_attr_trace_brands.json, n=494): k=4 39.1%, k=8 15.8%, k=16 32.0%, all-224 98.4%.
- celebs (x2b_attr_trace_celebrities.json, n=682): k=4 49.4%, k=8 23.5%, k=16 68.2%, all-196 99.7%.
Phase-2 knockout is non-monotone too (brands k=4 leaves 42.9%, k=8 77.1%, k=16 46.2%; celebs 35.0 / 66.6 / 18.5%).
Adding ranks 5-8 HALVES sufficiency on both new entities. circuit_compose was run with router_k=8, i.e. exactly at the trough
(15.8% / 23.5% sufficiency in the trace itself), so a 9-22% routers arm in compose is predicted. The rank is by delta_resid
(magnitude), which picks heads that write large but opposing contributions. Follow-up: rerun x13 compose with router_k=4 and 16,
or rank by phase-3 marginal gain / delta_dla instead of delta_resid. Cheap and decisive.
Also: rows_dropped_model_wrong = 270 (brands, 35% of 764) and 326 (celebs, 32%) in those traces.

### Phase-4 shuffled-donor control anomaly (brands)
x2b_attr_trace_brands phase4 top-8: shuffled `donor` 48.6% vs UNshuffled first 15.8%, with base_kept 76.9%. Rolled values transferring
3x better than the row's own values is not "real transfer". Likely explanation (uncertain, not verified row-level because per-row
records are not saved): run_cause's roll scores against the rolled row's source_gold without excluding rows where that gold equals
the receiving row's BASE gold; rows are grouped by item, so a rolled neighbour often asks a donor question equal to this row's base
question, and an inert patch (kept 76.9%) then scores as "donor". The control is not conditioned on rolled-donor-gold != own-base-gold.
On flags kept is ~10% so it matters less, but the same contamination applies (flags top-8 donor 90.1% vs own 0.5%).

## D3. router_k=16 rerun (results/tier3/compose_rk16) and the CPU failure analysis
Same 768 rows/keys; movers and clean texts bit-identical to the k=8 run (768/768). routers = 16 heads incl. 17.24, 18.21, 19.20,
20.22, 21.19, 21.21 -> the "window" arms now span blocks 17-23 (target_window texts differ on 50/768 rows; not comparable to k=8's window).
Eligible: routers C.A 92.2% (k=8: 85.6%), compose B.A 452/548 = 82.5% (k=8: 78.8%), target_circuit 85.9%.
The gain is ENTIRELY the language pairs: calling_code->language 37.2% -> 76.7%, currency->language 47.5% -> 80.0%
(routers-alone 39.5%->74.4%, 40.0%->67.5%). Code-format outputs for language fall 28 -> 9. Calling-code pairs did not improve
(capital->calling_code 75.0% -> 67.3%); 2-digit-gold termination failures persist (compose 25 "gold+extra digits", target_window 22).
So on flags too, router8 is under-sized for routing INTO language; this belongs next to the 78.8% headline.

results/tier3/cpu_followups_rk16/REPORT.md lumps 69 of the 'other' rows as "unmapped (e.g. code/abbrev for B)"; it misses
that ~25 of them are B's calling code with appended digits (a termination failure, scorable as a transfer at the first tokens), and
several are semantically correct answers in another format (' KIP' for LAK, ' Zambian kwacha' for ZMW, ' 阿拉伯语' = Arabic,
' Addis' (capital truncated)). The cpu report's same_format other = 1.0% vs different_format 18.8% is correct but its taxonomy is not.

## D4. Attribute switch sweep and the cached engine (P26)

Which runs use the cached engine (config.json "execution"): EVERY run the findings docs rely on --
results/attribute_switch/{text_full_cached_b64, attention_18_24_64_cached_b96, text_continuous_cached_b2} (impl a3c6a29c),
results/tier3/{switch_field_scopes, switch_attention_sets} (impl 0075d1d3), results/paper/x2b_switch_{brands,celebrities} (impl 9541e871).
attribute_switch_report.py --window (which picked attr_head_trace's patch_layer/blocks, hence the router8 window) reads these.
Only results/attribute_switch/text_full (16 rows, 2 countries, older impl 49d98396), text_smoke, text_baselines and
results/tier3/pair_serial_sdpa are serial.

P26 logs (logs/tier3/p26_verify_20261018_114147.log, p26_verify_eager_20261018_114259.log): both CRASHED at the first
patched arm (row 0, last_token/attention/L22/prefill/switch, token 0). sdpa+shared prefix: max_abs 0.2266, mean_abs 0.0426;
eager + no_share_prefix: max_abs 0.5625, mean_abs 0.0960 (WORSE, so prefix sharing is not the cause). argmax agreed in both
(64871 ' Luxembourg'), tolerance atol=rtol=0.02. Because the assertion aborts, only ONE arm was ever checked; the
switch_verify_* rows.jsonl hold just the two clean arms.

Text-level evidence I computed instead (paired, identical keys):
- pair_serial_sdpa vs pair_cached_b1_sdpa: 1776 (row,arm) pairs, generated text differs on 9 (0.51%), first-token score on 2.
  vs pair_cached_b64_sdpa: 7 texts, 1 first-token score. b1 vs b64: 8 texts differ. All differences are in mid-handoff arms
  (L18-L24, e.g. row 8 last_token/residual/L22: serial ' 244' vs cached ' 1'; row 7 earlier_text/attention_blocks:3/L20 ' Portuguese' vs ' OAU').
- text_full (serial, older impl) vs text_full_cached_b64 on the 48,896 common (row, arm) keys: text differs 2,619 (5.4%),
  donor first-token label differs 399 (0.82%), full-match 469; pooled first rate 21.05% vs 21.45%. Text differences peak at
  L19-L21 (146-164 each) and also L4-L7 (120-172). Confounded by implementation change, so this is an upper bound on engine drift.
Verdict: the cached engine is fine for pooled rates (<1pp) but borderline cells at the handoff layers (exactly the cells the
"block 19 keystone" / span table is built from) can move by single rows; with n=84 one row is 1.2pp. The 0.23 logit drift is not
validated by any passing check; the verification as written can never pass in bf16 at 0.02.

Control floor: the 2.4% (2/84) donor_first under `self`/`paraphrase` is NOT chance: it is exactly rows 1 and 6 (LU capital<->language,
' Luxembourg' vs ' Luxembourgish'), flagged first_token_collision=True in the clean rows (each hit 1,074 times = every arm). Those
two rows are kept as eligible, so every donor_first cell in ATTRIBUTE_SWITCH_FINDINGS carries a +2.4pp floor from this collision.

### NEW: the headline cached engine does not reproduce the clean answer on 5 prompts (self no-op arms)
I compared every `.../self` arm's generated text with the same row's `clean` text (self = install the base's own values: must be
bit-identical to clean).
- results/attribute_switch/text_full_cached_b64 (impl a3c6a29c, attn_impl unset; the run ATTRIBUTE_SWITCH_FINDINGS is built on):
  12,867 of 103,104 self arms (12.5%) differ from clean, on 15 rows = 5 base prompts x 3 donor attributes. In each case 1,067 of
  1,074 self arms agree with EACH OTHER and disagree with clean; the 7 that match clean are all L28 arms (the layer-28 special case,
  which takes a different code path):
  - MU currency: clean ' MGF', every cached arm ' RSD' (rows 15-17; ineligible either way)
  - AU language: clean ' English\n\n addCriterion\nThe image provided is the flag' (no EOS), cached ' English' (rows 30-32)
  - HU calling_code: clean ' 366' (wrong; scored full_match=True by token-prefix scoring since gold 36 = ['Ġ','3','6']), cached ' 36' (rows 45-47)
  - QA currency: clean ' QAR', the 7 L28 arms ' Qat' (rows 51-53)
  - QA calling_code: clean ' 97\n\n addCriterion...', cached ' 97' (rows 57-59)
  results/attribute_switch/attention_18_24_64_cached_b96 (same impl): 1,008 self arms differ, rows 15-17, 30-32, 57-59, 126, ...
  The reported `self` control (base_kept 0.9998) is scored against GOLD, not against the clean text, so this is invisible in the docs.
- Newer impl 0075d1d3 (sdpa; switch_field_scopes, switch_attention_sets): 0 self mismatches; x2b_switch_brands (9541e871): 0.
- x2b_switch_celebrities (9541e871): 447 self arms differ, all ELVIS_PRESLEY nationality (rows 120-122): clean ' United States',
  149/164 self arms ' USA' -> scored `neither`; this is the whole 1.9% "neither" under `self` in its report.json controls.
Implication: P26 verified (and failed) impl 0075d1d3 with sdpa; the ATTRIBUTE_SWITCH_FINDINGS tables (handoff 17-21, block-19
keystone, span table, router window 15/15-22) come from impl a3c6a29c, which demonstrably takes a different numerical path from the
serial clean run on ~16% of rows. Effect on first-token rates is probably small (the divergences mostly preserve the first token),
but it is unverified, and the "addCriterion" clean outputs suggest the SERIAL clean path is the odd one (EOS lost), which would
also affect eligibility.

## D5. Router heads: per-donor traces (P19), held-out (P6 A/B), shuffle control

results/tier3/attr_heads/donor_*.json, phase-3 first-token sufficiency of top-k (k=4 / 8 / 16 / all):
- capital 84.9 / 98.8 / 98.8 / 98.8; calling_code 85.7 / 99.6 / 99.6 / 100; currency 50.4 / 87.3 / 88.9 / 90.5;
  language 13.1 / **40.5** / 84.9 / 91.7. Restore-top-8 necessity is fine for all four (0.8-9.1% left).
  Language needs ~16 heads: the same deficit that makes compose fail on ->language pairs (D1) and that router_k=16 fixes (D3).
  The RECONCILE_ROUTER8 caveat 3 states the 40.5%; it is not connected there to the composition failures, and router8 is not
  "the" router set for language.
- Held-out: sel_A top-8 == router8 exactly; eval_B_rankA k=8 87.3%, k=16 94.2%, random-8 0.4% (confirms RECONCILE).

### The phase-4 "!! artefact" verdicts in P19 are mislabelled, and they are informative
logs/tier3/p19_donor_{capital,currency,calling_code}_*.log print "!! the answer did NOT follow the donor ... Phase 3's curve is an
artefact". In those runs the donor ATTRIBUTE is constant, so rolling rows swaps in another ITEM's router values for the same question.
top-8 shuffled own = 98.8% (capital), 87.3% (currency), 99.6% (calling_code), i.e. equal to the unshuffled rate: router8 values are
item-invariant -- they carry WHICH attribute, not the entity. That is the cleanest evidence in the repo that router8 is a pure question
router, and the script's automatic verdict calls it an artefact. With ALL 224 heads, own drops to 70.6-88.1% (entity content enters
from mover-like heads in 21-22). `donor` (= rolled row's gold) is 57-99.6% in those runs, which can only happen if neighbouring rows
are mostly the same item: this confirms that phase 4's `donor` rate is contaminated by batch ordering (same item, same gold), the
mechanism behind the brands top-8 anomaly (shuffled donor 48.6% > unshuffled 15.8%) in D2.
Language is the exception: top-8 shuffled own 38.9% ~ unshuffled 40.5%, consistent with router8 being under-complete for language.

## D6. attr_steer (results/tier3/attr_steer, logs/attr_steer/flags)
- Clean base_kept is 90.6% (174/192) on these rows, not ~100%: 9.4% of base rows are wrong before steering, and `first` is
  not conditioned on that.
- dir22_at22 (mean-difference direction from L22 added at L22): first 40.6 / 95.8 / 90.1 / 44.3% at alpha 0.5/1/2/4 (non-monotone,
  overshoot at 4); full only 58.9% at alpha 1. Random direction: 0.0%.
- dir17_at22: 0.0% at every alpha with base_kept 88.5-91.7%. Direction norms at L17 are 9.2-11.8 vs 60-86 at L22, so alpha=4 gives
  ~37-47, comparable to dir22's alpha 0.5 (~30-43) which reads 40.6%. The L17 direction is therefore a genuine null at matched
  magnitude, not a scale artefact (approximate; per-attribute norms differ).
- L14-28 sweep log: random directions at L24-L28 drop base_kept to 67-78% (fragile layers), so "kept" falls there regardless of
  attribute content; attribute arms there should be read against those nulls (the log says so; docs should too).

## D7. attr_capture: per-head variance decomposition I computed (cheap, numpy on the memmap)
results/attr_capture/flags/blocks15-27_n84/acts_attn_head_output.npy, shape (336, 13, 1, 3584) = 84 items x 4 questions,
item-major; last token; per head (128-dim slice), share of variance explained by item mean vs question mean:
- router8 heads 19.21, 19.27, 20.17, 20.18, 21.0, 21.4, 21.25: question share 0.96-0.99, item 0.00-0.02.
- 21.5: item 0.49 / question 0.36. 21.5 is in the traced top-8 (sel_A, eval_B, P19, RECONCILE's "router8") AND in common10.
  circuit_compose therefore runs a DIFFERENT router set (19.23 substituted; summary.json routers list) from the router8 whose 87.0% /
  87.3% held-out sufficiency is quoted. The quoted router8 number includes a head that is half entity-mover.
- movers: 21.1 0.93 item, 23.4 0.97, 23.3 0.92, 22.17 0.87, 22.19 0.86, 22.13 0.82, 23.17 0.73, 23.6 0.72, 22.15 0.66 item.
- rk16 extra routers (17.24, 18.21, 19.20, 19.23, 20.22, 21.19, 21.21): question 0.92-0.98 -- equally clean routers that router8 omits.
- gate5: 16.1 0.91, 16.14 0.88, 16.17 0.83, 16.20 0.98 question share; 17.21 mixed (0.50 item / 0.45 question). The "entity gate" heads
  look like question readers at the answer column (agrees with X6's attention table), not entity heads.
- Brands-trace routers applied to flags activations: 22.25 is item-dominated (0.53 item / 0.26 question): the brands router8 contains a
  mover-like head.
- Caveat: median question share over all 364 heads in 15-27 is 0.64 (90th pct 0.92), since the four prompts differ only in the question
  word; question share alone is not a router criterion. index.jsonl has no correctness field: the capture grid includes rows the model
  answers wrongly.

## D8. Gate (X5/X6): raw outputs NOT in the repo
results/gate_knockout/flags_full/RESULTS.md and results/gate_heads_probe/{flags,celebrities}_full/RESULTS.md say numbers were "copied
from the notebook's printed tables"; summary.json / rows.jsonl / swaps.jsonl live only in molab sessions. Nothing here can be recomputed.
Peculiarities visible in the copied tables:
- Non-monotone knockout: ko:gate5 (5 heads in blocks 16-17) gives 81.7% refusals on identify-known, but knocking out ALL heads of blocks
  16-17 (ko:16-17, a superset) gives only 29.6%. A superset knockout being 2.8x weaker implies other 16-17 heads push the other way
  (toward "known"); worth one run of ko:16-17 minus gate5.
- ko:24-25 (39.4%) and ko:12-13 (14.1%) also induce refusals: refusals are not specific to the gate blocks (doc says this).
- ko:19-20 (router blocks) is the only arm that hurts facts (84.2% image / 95.3% text) with 0 refusals: consistent with routing living in 19-21.
- n=71 of 84 for identify-known (13 flags not "known + correct" clean); celebrities X6 n=36 only; X5 never run on celebrities/brands.
- Celebrities clean known-unknown logit gap +0.354 vs flags +1.920 -- the celebrities effect size may be mostly threshold proximity.

## D9. Other notes
- ATTRIBUTE_SWITCH_FINDINGS' span table mixes a complete run (text_full_cached_b64, 8 countries, 84 eligible) with a PARTIAL one
  (attention_18_24_64_cached_b96, 147/768 rows, 118 eligible); the continuous-vs-prefill table is also partial (71/96). Neither was
  resumed (row counts unchanged in results/).
- Off-flags compose eligibility is low: brands 112/376 (30%), celebs x13 114/384 (30%) vs flags 548/768 (71%). Main ineligibility
  reasons off flags: the mover-donor (E) or target (T) reference not matching its own label (brands: E/T alone 57+57, both 20).
- x2b_compose_celebrities/summary_partial256.json has no config/movers/routers: the head sets of that run are not recorded with it.
- Not audited in depth (time): switch_field_scopes / switch_attention_sets per-row tables (only checked self-control integrity:
  0 self mismatches, 9 and 3 paraphrase mismatches), text_entity_contrast and crossmodal x2b runs, X3/X4 switch runs.

## Ranked summary
1. Composition off flags fails at the ROUTERS, not the movers or the window: routers-alone leaves C.X in 69-82% of eligible rows;
   target_window composes 82-88%; target_circuit (same heads, one consistent run) ~= compose. router_k=8 sits in a trough of a
   non-monotone sufficiency curve on brands (k4 39.1%, k8 15.8%, k16 32.0%) and celebs (49.4 / 23.5 / 68.2%). Rerun with k=4/16 or a
   sufficiency-based ranking.
2. Celebrities' 12-16% compose is entirely nationality<->native_language (14/14 successes in x13); every other pair 0%.
3. Flags 78.8% hides 37-100% by pair; ->language from code questions <50% because router8 under-routes language (P19 language top-8
   40.5%, k16 84.9%); router_k=16 lifts these to 77-80% and overall compose to 82.5%.
4. The 17.7% "other": ~29 wrong currency codes, ~28 right-entity code-format languages, ~23 calling codes with appended digits (a
   termination failure that also hits target_window: 28/54 two-digit codes), plus semantically-correct misses (KIP, 阿拉伯语).
5. The cached engine used for every attribute-switch headline (impl a3c6a29c) disagrees with the serial clean run on 15/96 rows
   (self no-op arms differ from clean on 12.5% of self arms); P26 checked a newer impl and crashed after one arm (0.23 / 0.56 max |dlogit|).
   Paired serial-vs-cached text differences are 0.5% (P26 pair runs); first-token label flips 0.1-0.8%.
6. The 2.4% control floor is a Luxembourg/Luxembourgish first-token collision on 2 rows, kept as eligible.
7. P19's "!! artefact" verdicts are mislabelled and actually show router values are item-invariant (strong support for "routers carry
   which attribute"); phase-4 `donor` rates are contaminated by same-item batch neighbours.
8. 21.5 is both a router8 head and a common10 mover (variance 0.49 item / 0.36 question); compose uses a different router set than the
   quoted router8 numbers.
9. Gate raw data is absent from the repo; ko:gate5 (81.7% refusals) > ko:16-17 superset (29.6%) is an unexplained non-monotonicity.
