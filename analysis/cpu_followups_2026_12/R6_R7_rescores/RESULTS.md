# R6 / R7 CPU re-scores (PAPER_TODO §10a)

Everything here is recomputed from files already in the repo. No model, no GPU, nothing downloaded.
Reproduce from the repo root with `/usr/local/bin/python3 analysis/cpu_followups_2026_12/R6_R7_rescores/build_results.py`.
It runs the four scripts below, writes `outputs/*.json`, and merges them into `results.json`. Two runs give
byte-identical output (fixed seeds).

| item | script | inputs |
|---|---|---|
| R6a | `r6a_swap_trace_geography.py` | `logs/adhoc_probes/flags_language_last_token_residual_n384_layers19-28.log`, `logs/adhoc_probes/calling_code_last_token_residual_n384_layers19-28.log` (flags), `maps/*.json` |
| R6b | `r6b_x2r_paired.py` | `results/paper/x2r_cross_{brands,celebrities}/*.jsonl` |
| R6c | `r6c_cv_py_case.py` | P3 `results/tier3/head_swap_vade_heldout/`, R10 `results/head_swap_vade/flags/{clean,full_image,heads_common10}.jsonl`, P11 `results/tier3/decode_calling_code_k10/rows.jsonl`, VADE test tuples |
| R7 | `r7_first_token_collisions.py` | VADE ground truth and templates, the cached Qwen2.5-VL-7B `tokenizer.json`, and the clean arms listed in §R7 |

Maps (`maps/`):
- `countries.json`: UN M49 region and subregion for each country. The subregion is the M49 intermediate region
  where one exists, otherwise the M49 sub-region. Each country also has a short official/national language list
  (the restcountries `languages` field that VADE's flags labels came from, plus a few documented national
  languages: Twi, Kimbundu, Wolof, Mauritian Creole, Cape Verdean Creole, Bemba/Nyanja). The file covers the 84
  flags countries plus every country that a calling-code answer names.
- `languages.json`: Glottolog 5 top-level family plus a WALS-genus-level branch. Creoles follow Ethnologue and get
  family "Creole" with their lexifier.
- `calling_codes.json`: ITU-T E.164 code to country. Spare codes (214, 259, 294, 539, and 876, which is a NANP area
  code) count as unmapped.

---

## R6a. Coarse-to-fine arrival in swap_trace (flags, last_token, residual, full swap, n = 384)

Only two n = 384 per-row swap_trace logs exist: flags/language and flags/calling_code. Both have ISO codes for base
and source on every row, so the analysis below covers both attributes and no others.

**Method.** At each layer from 21 to 24, I take the rows tagged `[other]` and split them into four groups:
- **source/base format misses**: the parsed answer IS the source or base gold, but the token match missed it
  (e.g. `'**Spanish**'`);
- **own_base**: the answer equals the model's own unhooked answer (e.g. AR → "Spanish", whose label is Guaraní).
  This is a base answer, not a third answer;
- **third**: a genuinely different answer. Only these are scored against the source (and, for contrast, the base).

The null shuffles the parsed answers across the analysed rows within each layer (10,000 permutations,
p one-sided, minimum 1e-4). For calling codes there is a second null that shuffles only among rows sharing the
source code's first digit. The first digit is the ITU world zone, which is geographic by construction, and the
model emits one digit per token.

### Language

| layer | [other] | own_base | base-lang format miss | third (distinct sources) | vs SOURCE: same branch | same subregion | lang. spoken in source country | same family |
|---|---|---|---|---|---|---|---|---|
| 21 | 20 | 17 | 2 | 1 (1) | – | – | – | – |
| 22 | 28 | 15 | 7 | 6 (5) | 16.7 (null 5.6, p .34) | 16.7 (5.6, .34) | 16.7 (5.6, .34) | 33.3 (16.7, .20) |
| 23 | 35 | 2 | 2 | 31 (5) | **80.6** (46.9, 1e-4) | **96.8** (46.6, 1e-4) | **64.5** (35.0, 1e-4) | 80.6 (78.0, .19) |
| 24 | 0 | – | – | – | – | – | – | – |

- **L21–22**: almost all `[other]` answers come from the BASE. They are the model's own non-label answer (AR →
  Spanish, ZM → "Zambian English", GH → Twi, MU → Mauritian Creole) or, at L22, a language of the base country
  (UG base → Swahili, 4 of 6 third answers; spoken in the base country 83.3% vs null 49.9%, p = .066).
- **L23**: the 31 third answers are BY → Russian (16), UA → Russian (4), UG → Swahili (4), IS → Danish (4) /
  Swedish (1) / Kimbundu (1), and TH → Indonesian (1). For every row except one, the next layer (L24) gives the
  source's exact language.
- **Caveat 1.** 20 of the 31 L23 answers (BY → Russian, UG → Swahili) name a language that IS official in the
  source country, so they are arguably correct answers rather than "coarse" ones.
- **Caveat 2.** Excluding them leaves 11 rows from 3 sources (IS, UA, TH). Same branch is then 81.8% (null 38.0,
  p = .0011), same subregion 90.9% (38.8, p = .0005), same region 90.9% (78.6, p = .09).
- **Caveat 3.** The third answers are not close to the BASE: same subregion 3.2% (null 5.7%).

### Calling code

| layer | [other] | own_base | unmapped | third | first digit = source's | same subregion vs SOURCE: unstratified | stratified by first digit | same region: unstratified | stratified | same subregion vs BASE |
|---|---|---|---|---|---|---|---|---|---|---|
| 21 | 17 | 9 | 0 | 8 | 4/8 | 25.0 (6.3, p .078) | 25.0 (24.8, .77) | 50.0 (18.8, .041) | 50.0 (50.0, 1.0) | 25.0 (11.0) |
| 22 | 48 | 8 | 0 | 40 | 32/40 | 20.0 (7.7, .006) | 20.0 (28.5, .97) | 70.0 (25.4, 1e-4) | 70.0 (72.5, 1.0) | 20.0 (7.7, .003) |
| 23 | 263 | 5 | 4 | 254 | 246/254 | 33.9 (7.0, 1e-4) | 33.9 (33.4, .45) | 87.4 (23.6, 1e-4) | 87.4 (88.3, .89) | 5.1 (7.4) |
| 24 | 316 | 3 | 6 | 307 | **307/307** | 32.9 (7.1, 1e-4) | 32.9 (34.2, .74) | 90.6 (24.2, 1e-4) | 90.6 (90.8, .73) | 3.9 (7.2) |

The same holds for "shares a language with the source" (L24: 30.6%, unstratified null 13.5%, stratified null
32.1%) and for "same primary-language family" (54.7%; 38.0% and 53.7%). Typical L24 answers: DK(45) → 49 / 41 / 47,
NZ(64) → 61, LA(856) / BD(880) / KP(850) / KH(855) → 86, PK(92) → 90, PA(507) → 52.

**Verdict R6a.**
- **Language, L23: partly supported.** The L23 wrong answers sit in the source's subregion and branch far above
  chance, never near the base, and resolve to the exact source one layer later. That is the coarse-to-fine
  pattern. But the support rests on 5 source countries. Two-thirds of the rows are a second official language of
  the source (Russian for Belarus, Swahili for Uganda), so "coarse" and "the other correct answer" cannot be
  separated here. The clean residue is n = 11 rows from IS, UA and TH. The L21–22 "other" rows are base-side and
  should not be cited as source information.
- **Calling code: not supported beyond the first digit.** Wrong codes are strongly regional against an
  unconstrained null. Once the null keeps the source's first digit, the excess disappears at every layer
  (stratified p ≥ .45 at L23–24). The regional signal is exactly the ITU zone carried by the source's first token
  (307/307 at L24). This is the single-column, first-token mechanism, not evidence that region arrives before
  identity.

---

## R6b. X2r gating split on PAIRED rows (head_cross --gold own)

**Method.**
- A unit is (base A, donor B, Q1).
- A row counts if it is not `excluded` and is informative, meaning A's and B's own answers to Q1 differ. This is
  head_cross.informative with `--gold own`.
- PAIRED keeps only the units that are valid in every donor-question arm for that Q1.
- Rates are % of rows giving B's answer to Q1.
- CIs are 95% cluster-bootstrap intervals (2,000 draws), clustered by base item; resampling by donor item gives
  CIs within ±3 pp of these (both are in the JSON).
- Δ is paired against the same-question arm.

The unpaired column reproduces PAPER_CLAIM_AUDIT §1.3 exactly: every cell matches in both rate and n.

**common10, matched alignment** (main result):

| entity / Q1 | donor asked | unpaired (audit §1.3) | **paired** [95% CI] | Δ vs same, pp [95% CI] |
|---|---|---|---|---|
| brands / hq_country (47 paired units of 256) | same | 85.9 (n=163) | **87.2** [76.1, 95.8] | – |
| | a year | 57.7 (n=78) | **70.2** [56.2, 83.8] | −17.0 [−29.5, −4.8] |
| | a category | 34.3 (n=105) | **23.4** [11.1, 36.2] | −63.8 [−78.6, −48.8] |
| celebrities / nationality (34 of 128) | same | 73.4 (n=79) | **79.4** [65.6, 91.2] | – |
| | another entity fact (native_language) | 61.9 (n=63) | **70.6** [53.8, 85.2] | −8.8 [−19.4, 0.0] |
| | a year | 43.6 (n=39) | **47.1** [31.4, 64.5] | −32.4 [−48.4, −17.2] |
| | a category | 16.4 (n=73) | **11.8** [2.7, 23.5] | −67.6 [−80.6, −52.9] |
| celebrities / native_language (27 of 128) | same | 70.5 (n=61) | **74.1** [56.0, 89.3] | – |
| | another entity fact (nationality) | 76.7 (n=43) | **81.5** [65.5, 92.9] | +7.4 [0.0, 17.2] |
| | a year | 52.6 (n=38) | **55.6** [34.6, 75.9] | −18.5 [−34.4, −4.2] |
| | a category | 21.4 (n=56) | **22.2** [6.2, 42.3] | −51.9 [−72.0, −30.8] |

- **step0** (common10, falsifier alignment) on the same paired units:
  - brands: 80.9 / 68.1 / 21.3;
  - celebrities/nationality: 73.5 / 70.6 / 41.2 / 11.8;
  - celebrities/native_language: 70.4 / 81.5 / 55.6 / 22.2.

  The ordering is unchanged, and the category gap survives (−59.6 / −61.8 / −48.1 pp).
- **top8 matched** has the same ordering, but the year arm falls much further: brands 61.7 / 17.0 / 4.3;
  celebrities/nationality 76.5 / 52.9 / 14.7 / 11.8; celebrities/native_language 63.0 / 66.7 / 14.8 / 11.1.

**Verdict R6b.** Pairing does not change the conclusion and sharpens it.
- **Category donor:** transfer falls 52–68 pp below the same-question arm, with every CI excluding 0, on 27–47
  paired units.
- **Another-entity-fact donor:** within ±9 pp of same-question. Its CIs touch 0 from one side, so this arm is
  indistinguishable from "same question" at this n.
- **Year donor:** sits between the two (−17 to −32 pp, all CIs excluding 0).
- **Most of the unpaired brands year/category gap was a row-subset effect, and it widened.** Paired, year rises
  from 57.7 to 70.2 and category falls from 34.3 to 23.4.
- **Cost:** the paired sets are small (brands 47 units / 47 bases; celebrities 34 and 27 units). Exclusion is
  driven by invalid own answers to the year/industry questions.

---

## R6c. Cape Verde (CV) and Paraguay (PY)

Cause rows, VADE matcher. Each cell is % containing the source label (n). P3 is common10 with continuous
install on all 4 attributes. R10 is the same install plus the full-image residual swap at L21 on the same rows.
The R10 run was killed before any language cause row, so it has no language column. Clean = unhooked model on that
base.

| | calling_code | capital | currency | language |
|---|---|---|---|---|
| **CV as source**, P3 common10 | **27.1** (144) | **54.9** (144) | **0.0** (144) | 100.0 (132) |
| CV as source, R10 full_image L21 | **91.7** (144) | **38.9** (144) | 3.7 (108) | – |
| CV as source, R10 common10 (same rows) | 29.2 | 55.6 | 0.0 | – |
| CV as base, P3 common10 | 99.3 | 98.6 | 78.5 | 92.4 |
| CV clean (as base; % own label) | 100 | 100 | **0.0** (says CPV 120, COP 24) | – |
| **PY as source**, P3 common10 | 100.0 | 100.0 | **49.3** (144) | 100.0 (138; 18.1% also = base, Spanish label collision) |
| PY as source, R10 full_image L21 | 100.0 | 100.0 | **97.2** (108) | – |
| PY as source, R10 common10 (same rows) | 100.0 | 100.0 | 53.7 | – |
| PY as base, P3 common10 | 91.0 | 100.0 | 74.3 | 94.9 |
| PY clean (as base) | 100 | 100 | 100 (PYG) | – |

**Ranks under P3 common10 (25 test sources).**
- CV is the worst source for calling_code, capital and currency.
- The next-worst sources reach 89.6 (PT, calling code) and 96.5 (UA, capital).

**What the model says instead (P3, CV as source).**
Counts are by the first word of the generation:
- calling code: '239' (São Tomé) 79 of 105 misses, '230' (Mauritius) 19, then 244 / 243;
- capital: Bissau 22, Lisbon 17, São Tomé 15, and a refusal starting "not" 9;
- currency: XCD 16, XAF 11, BRL 11, GEL 9, COP 7.

The answers name Lusophone Africa or island states, but the wrong one. The clean model reads CV's capital and
calling code perfectly. Its currency it never gets right (CPV is Cape Verde's ISO country code, not CVE), so
CV currency is a knowledge or label failure, not a mover failure.

**Full image vs heads on the same rows (R10).**

| case | full_image | common10 | rows where only the heads transfer | rows where only full_image transfers |
|---|---|---|---|---|
| CV capital | 38.9 | 55.6 | 33 | 9 |
| CV calling code | 91.7 | 29.2 | 0 | 90 |

- **CV capital.** The full-image swap's failures are Lisbon 38, Bissau 24, Brasília 16 and São Tomé 9.
- **CV calling code.** The full-image swap fails here only 8% of the time ('230' ×8, '239' ×4), so the low
  transfer is specific to the heads.
- **Same pattern elsewhere.** Over all 25 sources, the heads beat full_image by at least 10 pp only for:
  CV capital, FI currency (81.2 vs 38.5), GR currency (84.4 vs 50.0) and HN calling code (93.8 vs 44.4).
- **PY currency** is the mirror case of CV calling code: full image 97.2 vs heads 53.7 (47 rows only full).
  Its wrong P3 outputs are GEL 15, UYU 8, CLP 6, MXN 6, VES 6, USD 5, MUR 5 and ILS 4. These are mostly other
  Latin-American codes, plus unrelated ones.

**P11 (calling code, 64 rows; the CV/PY rows only).** Each row lists base ← source: arm outputs.

| base ← source | clean | image patch | common10 prefill | common10 continuous | common10 necessity (continuous) |
|---|---|---|---|---|---|
| FI ← CV | 358 | 238 ✓ | 264 | 238 ✓ | 358 |
| CM ← CV | 237 | 238 ✓ | 237 | 238 ✓ | 237 |
| SA ← CV | 966 | **230 ✗** | 20 | **239 ✗** | 966 |
| CV ← TH | 238 | 66 ✓ | 689 | 66 ✓ | 239 |
| BY ← PY | '37' | 595 ✓ | 593 | 595 ✓ | '37' |
| UG ← PY | 256 | 595 ✓ | 52 | 595 ✓ | 256 |
| PY ← MU | 595 | 230 ✓ | 216 | 230 ✓ | 595 |
| PY ← BY | 595 | '37.' ✗ | 359 | '37.' ✗ | 595 |
| PY ← GT | 595 | 502 ✓ | 595 | 502 ✓ | 595 |

Notes on the P11 rows:
- In the CV ← TH row, the necessity arm writes 239 for Cape Verde.
- BY's own clean answer is '37' (truncated 375), so PY ← BY fails in every arm. That row says nothing about PY.

**Verdict R6c.**
- **Cape Verde** is a genuine, attribute-specific mover failure for calling code and capital. The wrong answers
  are other Lusophone or Atlantic/Indian-Ocean island states, which fits "small Lusophone African island state,
  not which one".
- **Full image is not a uniform ceiling.** For CV capital the heads beat the full-image swap (55.6 vs 38.9 on
  identical rows). For CV calling code the full image wins by 62 pp.
- **CV currency** is uninformative: the clean model never says CVE.
- **Paraguay** is not a general failure: 100% on capital and calling code as source. Its one weak spot is currency
  as source (49%), where the full image reaches 97% on the same rows. This is a second case where the 10 heads
  under-carry one attribute of one entity. Its language row is inflated by the Spanish label collision.
- **Not reproducible here:** any language column for R10 (that run never reached a language row).

---

## R7. First-token collision pre-check for the X14 refit (R11)

**Method.**
- **Candidate construction** replicates `readout_jacobian.candidates()`: for every (attribute, template) and every
  item, `derive_gold_token_ids(prefill, str(label))[0]`, with sep '' after '+' and ' ' otherwise. The candidate
  set is the set of those tokens.
- **Own answers** come from each model's own clean arm on the same VADE templates:
  - celebrities: `results/x11_hold_checks/full/raw/x14_celebrities_mlp/clean.jsonl` (X14's own, 3,765 rows,
    25 base items × templates);
  - brands: `results/paper/x2_swap_brands/clean.jsonl` (2,045 rows, 31 items);
  - flags: `results/readout_jacobian/flags/clean.jsonl` (E3's own, 5,736 rows, 24 items). R10's clean.jsonl has
    no language rows.

  The x12 rows were not used, because they come from the controlled `Answer:` prompts.
- **Own first token** = first token of tokenize(prefill + generation) after the prefill.
- **Collision** = a first token shared by items whose (normalized) answers differ.
- **Pair-level** = among the test cause pairs whose answers differ, the % with identical first tokens. These pairs
  are invisible to a first-token readout.

Ranges in the tables are across templates.

| entity / attribute | candidates from stored labels: items / distinct values / distinct tokens / colliding tokens (items on them) | pairs with same 1st token | stored candidate = token the model actually emits first |
|---|---|---|---|
| celebrities / nationality | 84 / 33 / 32 / 1: ' united' (34 items: 18 US + 16 UK) | 13.3% | **0%** |
| celebrities / native_language | 84 / 24 / 23 / 1: ' ser' (serbian, serbo-croatian; 2) | 0.4% | **0%** |
| celebrities / occupation | 84 / 8 / 8 / 0 | 0.0% | 0–20% |
| brands / hq_country | 128 / 18 / 16 / 2: ' united' (68: US 61 + UK 7), ' sw' (3) | 4.0% | **0%** |
| flags / language | 84 / 43 / 43 / 0 | 0.0% | 87.5–95.8% |
| flags / capital | 84 / 84 / 80 / 4 (8: Man-agua/ama, Bel-grade/mopan, T-ashkent/egucigalpa, Port) | 0.0% | 100% |
| flags / currency | 84 / 75 / 55 / 11 (31: ' K' KES/KHR/KPW/KRW/KWD, ' B', ' U', ...) | 0.3% | 83.3–91.7% |
| flags / calling_code | 84 / 84 / **7** / 7 (all 84: one token per first digit) | **19.7%** | 100% |

- **The stored candidates are lowercase labels the model never emits first.** Qwen writes " the United States.",
  " English.", " a politician." So on celebrities and brands, 0% of candidate tokens equal the model's first
  generated token. This is a bigger problem than the ' united' collision.
- **Flags is collision-free where it matters.** Language and capital have no pair-level collision, and currency's
  31 colliding items produce only 0.3% colliding pairs.
- **Calling code is fully collided by construction:** digits are single tokens, so there are 7 candidates for 84
  items and 19.7% of pairs share a first digit.

**Own answers as candidates** (same 25 / 31 / 24 test items):

| entity / attribute | own first token: distinct tokens / colliding (items) / pairs same | first CONTENT token (skip ' the' / ' a' / '**'): colliding (items) / pairs same | divergence-point candidates: pairs at depth 0 / 1 / 2 / ≥3, identical own answers |
|---|---|---|---|
| celebrities / nationality | 13–15 / 1–2: ' the' (9–13) / 3.8–14.6% | 1–2: ' United' (11–14) / 9.3–14.6% | 2,880 / 64 / 194 / 2; 100 identical (of 3,240) |
| celebrities / native_language | 10 / 0 / 0.0% | 0 / 0.0% | 2,714 / 0 / 0 / 0; 46 identical (of 2,760) |
| celebrities / occupation | 2–6 / 1–2: ' a' / ' an' (19–25) / **47–69%** | 0–1 / 0.0% | 836 / 1,304 / 0 / 0; 0 identical |
| brands / hq_country | 8–9 / 1: ' the' (12–15) / 3.7–6.5% | 1: ' United' (14) / 3.7% | 2,036 / 49 / 60 / 0; 855 pairs lack an own answer for the source |
| flags / language | 14–16 / 0 / 0.0% | 0 / 0.0% | 2,964 / 0 / 0 / 0; 96 identical; 228 missing |
| flags / capital | 24 / 0 / 0.0% | 0 / 0.0% | 3,312 / 0 / 0 / 0; 288 missing |
| flags / currency | 21–22 / 1–2: ' U' (UAH/UGX), ' Z' (ZAR/ZMK) / 0.4–0.7% | same | 3,262 / 14 / 0 / 0; 288 missing |
| flags / calling_code | 7 / 4 (21) / 18.8% | same | 2,688 / 540 / 84 / 0; 288 missing |

**Proposed own-answer candidate set for R11.**
- **How it works:** use the model's own clean answer per (item, template). For each (base, source) pair,
  teacher-force the shared own-answer prefix and read the two candidates at the first differing token. This is
  `head_severed --gold own`'s divergence point.
- **Collisions are then 0 by construction**, apart from pairs whose own answers are identical, which carry no
  contrast and should be dropped: 100 / 3,240 nationality, 46 / 2,760 native_language and 96 flags/language pairs.
- **Cost on nationality and brands:** 8% of nationality pairs (260 / 3,240) and 5% of brands pairs (109 / 2,145
  with own answers) need a 1–2-token forced prefix (" the United" → States / Kingdom).
- **Cost on occupation:** 61% of pairs (1,304 / 2,140) need one token (" a" / " an") forced.
- **If the per-template fixed candidate set must stay:** the first-CONTENT-token variant removes occupation's
  collision entirely but keeps ' United' on nationality (9–15% of pairs) and brands (3.7%). Only the
  divergence-point variant removes it.

**Caveats.**
- Own-answer values are distinct strings, so "the united states" and "the united states of america" count as two
  values. This slightly overstates the number of distinct values, not the collisions.
- Own answers exist only for the 24–31 test base items. Brands pairs whose source was never a base in the X2 run
  (855) have no own answer.

**Verdict R7.**
- **Celebrities and brands:** the X14 candidate set was fit to tokens the model never emits first (0% match), and
  for nationality it also merged US/UK into one ' united' candidate (13.3% of pairs invisible). That supports the
  candidate-token hypothesis for X14's MLP failure.
- **native_language:** essentially collision-free under either scheme. The R11 refit can therefore separate
  "wrong tokens" (fixed by own answers) from "wrong collisions" (fixed only by the divergence point).
- **Flags:** clean for language and capital, near-clean for currency, and fully collided for calling code. Flags
  calling code is the one flags attribute whose readout Jacobian is also first-digit-limited.
