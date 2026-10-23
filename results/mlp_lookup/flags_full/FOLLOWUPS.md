# X7 follow-ups 1-4: flags, Qwen2.5-VL-7B (molab, RTX Pro 6000), 2026-10-22

**Source.**
- Notebook: `notebooks/x7_mlp_lookup.py` Part C, forked as molab `nb_AbuXXmyL9UA9VHnkGncrBo`.
- Command: `mlp_lookup.py --phase followups`.
- The run uses a fresh full capture. Its base compose numbers reproduce RESULTS.md exactly (e.g. L24 additive 72.7%).
- Values here were read in the browser from that run's `summary.json` and `compose_rows.jsonl`. Those files are on the molab machine only.

**Setup.**
- Same 384 compose rows as RESULTS.md.
- TEXT grid: same prompts with the country named and no image. Clean accuracy capital 100%, currency 92.9%, language 90.5%, calling_code 100%.

## 1. Bundle vs lookup

### 1a. Direct unembedding (logit lens)

The score is the rank of the item's own value among the candidate values (1 = top), with top-1 rate in brackets.
- **question-free** vector: the residual averaged over the *other three* questions. No run in it asks for this attribute.
- **null**: the rank of a random other item's value. It sits at chance at every layer.

| layer | capital q-free (80 candidates, chance 40.5) | capital actual | currency q-free (55, chance 28) | currency actual | language q-free (43, chance 22) | language actual |
|---|---|---|---|---|---|---|
| 21 | 38.7 (.02) | 39.3 (.01) | 25.8 (.02) | 24.8 (.06) | 19.0 (.00) | 15.7 (.11) |
| 22 | 29.2 (.05) | 26.4 (.13) | 25.0 (.01) | 23.0 (.02) | 15.0 (.01) | 8.9 (.11) |
| 23 | 23.2 (.11) | 25.0 (.11) | 21.6 (.02) | 20.4 (.07) | 12.8 (.06) | 8.7 (.11) |
| 24 | **5.4 (.57)** | 13.1 (.46) | 11.8 (.13) | 11.6 (.32) | 9.8 (.31) | 5.4 (.20) |
| 25 | **2.4 (.69)** | 8.0 (.69) | 6.9 (.35) | 4.0 (.58) | 9.8 (.46) | 3.6 (.57) |
| 26 | 2.5 (.67) | 2.8 (.81) | 5.5 (.42) | 3.1 (.51) | 8.5 (.42) | 2.4 (.82) |
| 27 | 9.4 (.07) | 1.0 (1.00) | 13.1 (.15) | 1.9 (.73) | 7.1 (.08) | 1.4 (.87) |
| 28 | 7.6 (.12) | 1.0 (1.00) | 8.8 (.31) | 1.1 (.94) | 5.4 (.23) | 1.2 (.94) |

### 1b. Leave-one-country-out ridge probes on the question-free vector

| attribute | majority | region baseline | null 95% | L18 | L20 | L22 | L24 | L26 | L28 |
|---|---|---|---|---|---|---|---|---|---|
| language (49 items, 8 values) | .31 | .63 | .35 | .65 | .94 | .88 | .94 | .98 | .98 |
| EUR vs other | .88 | .87 | .64 | .73 | .77 | .80 | .75 | .80 | .77 |
| calling zone (7 values) | .24 | .85 | .29 | .74 | .82 | .88 | .86 | .86 | .89 |
| continent (reference) | .31 | 1.00 | .36 | .83 | .92 | .98 | .96 | .96 | .96 |

The TEXT grid gives the same picture: language .78 / .90 / .86 / .92 / .98 / .98.

**Reading.**
- *Lens.* An attribute's value becomes readable in runs that **did not ask for it** from L24, peaks at L25-26, and fades at L27-28.
  - L24-26 is after the movers (blocks 21-23) and during MLPs 23-26. Before L24 the value is near chance.
  - At L27-28 the residual commits to the asked answer, so the unasked values fade.
  - So the late MLPs write **several of the entity's facts in parallel, whatever was asked**, and the question decides later which one is emitted. That is a question-independent enrichment at the answer position: a bundle built there, not a bundle carried in from the image.
  - At L24-25, capital is *more* readable when it was **not** asked (rank 5.4 / 2.4) than when it was (13.1 / 8.0).
- *Probes* do not discriminate.
  - The language probe already beats the region baseline at L20, before the movers' blocks: decodable but not causal, as in D8.
  - The calling zone never beats region, and EUR never beats majority.
  - Linear decodability is the wrong instrument for this question; the lens is the informative one.

## 2. Compose per target attribute, and what "other" is

First-token hit rate for the expected target:

| arm | layer | calling_code | capital | currency | language |
|---|---|---|---|---|---|
| actual | 24 | 14 | 100 | 91 | 100 |
| additive | 24 | 17 | 100 | 81 | 99 |
| actual | 25 | 15 | 100 | 100 | 100 |
| additive | 25 | 10 | 100 | 85 | 99 |

- **Calling code is a measurement artifact.** At L24 it accounts for 65 of the 74 `other` answers under `additive`. Its first content token comes after a leading-space token, so a last-column prefill patch cannot steer it (G5). Examples: base KW/GT gives " 862", base MX/MA gives " 021".
- **Excluding calling_code, the sum reaches the ceiling:** capital 100 / 100, language 99 / 100. Currency is 81-85 against 91-100, the only real gap.

## 3. Structured nulls (aggregate first-token hit of the expected cell)

| layer | additive | no_entity (expect C.A) | scrambled_entity (B.A) | entity_other_layer, L-2 (B.A) |
|---|---|---|---|---|
| 22 | 4.7 | 78.4 | 0.8 | 1.0 |
| 23 | 41.7 | 70.1 | 1.3 | 1.6 |
| 24 | 72.7 | 39.6 | 4.4 | 12.5 |
| 25 | 71.9 | 20.8 | 6.8 | 30.2 |
| 26 | 59.1 | 13.5 | 5.7 | 47.4 |
| 27 | 34.6 | 7.0 | 3.1 | 31.5 |

- **scrambled_entity is ~0 everywhere.** The same norm and coordinate magnitudes with a permuted direction never give B.A, so the effect is specific to the direction.
- **no_entity:** with B's component removed, the model refills C's identity from the image.
  - At L22-23 it does so 70-78% of the time (the movers have not finished).
  - At L24 it still does so 40% of the time, and then 21% (L25), 14% and 7%.
  - Late attention therefore keeps partial access to the image after the movers. The installed entity component is what wins at L24+, but it is not the only route.
- **entity_other_layer:** an entity component taken from 2 layers earlier fails at L24 (12.5%) and works only partly at L25-27 (30-47%).
  - The entity code is not stable across layers through blocks 22-24; it changes basis exactly over the mover blocks.

## 4. Cross-modal compose: B's entity component from TEXT-named runs

| layer | additive (image) | xm_additive (text) | swap_entity (image) | xm_swap_entity (text) |
|---|---|---|---|---|
| 22 | 4.7 | 1.6 | 1.3 | 0.3 |
| 23 | 41.7 | 43.2 | 37.8 | 36.7 |
| 24 | 72.7 | 72.4 | 70.6 | 71.6 |
| 25 | 71.9 | 72.4 | 69.5 | 69.3 |
| 26 | 59.1 | 59.4 | 37.5 | 39.1 |
| 27 | 34.6 | 36.5 | 13.3 | 16.1 |

On the rows where the text model also knows B's facts (n = 376), L24 reads xm_additive 72.3 against additive 72.6, and xm_swap_entity 71.5 against swap_entity 71.0. Per attribute at L24, xm_additive reads capital 100, currency 81, language 99, matching image exactly.

**The entity component built from text-named runs works identically to the image one at every layer.** At the answer position, after centring each modality on its own mean, the entity code is interchangeable across modalities. This is a residual-level replication of the X1 head-level result, on all 84 countries, and it needs no head selection.

## 5. Per-run rank of each value token: asked vs not asked (`--phase rankstats`)

**Measure.** For every country (n = 84), layer and attribute, this is the direct-unembedding rank (1 = top) of that country's own
value among the attribute's candidate values. It is taken separately in the run that **asked** the attribute and in each of
the 3 runs that asked **something else** (individual runs, not averaged vectors).

**Columns.**
- mean rank [95% bootstrap CI over countries], median, top-1, top-5;
- paired diff = asked - mean(not asked) per country, with CI. Negative means asked ranks better.

**Capital** (80 candidates, chance mean rank 40.5):

| L | asked mean [CI] | med | top1 | top5 | not-asked mean [CI] | med | top1 | top5 | paired diff [CI] |
|---|---|---|---|---|---|---|---|---|---|
| 21 | 39.3 [34.4, 44.2] | 38 | .01 | .08 | 39.0 [34.5, 43.7] | 38.5 | .02 | .07 | +0.3 [-3.2, 3.7] |
| 22 | 26.4 [21.8, 31.2] | 19.5 | .13 | .19 | 30.2 [26.2, 34.2] | 26.5 | .04 | .14 | -3.8 [-8.9, 1.5] |
| 23 | 25.0 [20.0, 29.9] | 16.5 | .11 | .31 | 25.1 [21.7, 28.5] | 21 | .04 | .21 | -0.1 [-4.9, 4.7] |
| 24 | 13.1 [9.4, 16.9] | 2 | .46 | .62 | 7.7 [5.8, 9.7] | 2 | .45 | .64 | +5.4 [2.7, 8.2] |
| 25 | 8.0 [5.1, 11.1] | 1 | .69 | .73 | 3.9 [2.9, 5.0] | 1 | .59 | .83 | +4.1 [1.7, 6.6] |
| 26 | 2.8 [1.6, 4.4] | 1 | .81 | .90 | 4.1 [3.1, 5.2] | 1 | .52 | .82 | -1.3 [-2.7, 0.3] |
| 27 | 1.0 | 1 | 1.00 | 1.00 | 10.1 [8.7, 11.5] | 9 | .08 | .36 | -9.1 [-10.5, -7.7] |
| 28 | 1.0 | 1 | 1.00 | 1.00 | 7.8 [6.9, 8.7] | 7 | .14 | .45 | -6.8 [-7.7, -5.9] |

**Currency** (55 candidates, chance 28):

| L | asked mean | med | top1 | top5 | not-asked mean | med | top1 | top5 | paired diff [CI] |
|---|---|---|---|---|---|---|---|---|---|
| 22 | 23.0 | 21 | .02 | .18 | 25.4 | 24 | .02 | .09 | -2.4 [-5.0, 0.4] |
| 23 | 20.4 | 19 | .07 | .23 | 23.2 | 21 | .02 | .13 | -2.8 [-5.7, 0.3] |
| 24 | 11.6 | 6 | .32 | .48 | 15.2 | 11.5 | .15 | .33 | -3.6 [-5.9, -1.2] |
| 25 | 4.0 | 1 | .58 | .82 | 9.3 | 5 | .24 | .54 | -5.2 [-6.8, -3.6] |
| 26 | 3.1 | 1 | .51 | .89 | 8.9 | 4 | .28 | .54 | -5.8 [-7.5, -4.0] |
| 27 | 1.9 | 1 | .73 | .95 | 13.9 | 10 | .16 | .38 | -12.0 [-14.2, -9.9] |
| 28 | 1.1 | 1 | .94 | 1.00 | 9.6 | 4 | .30 | .56 | -8.6 [-10.5, -6.7] |

**Language** (43 candidates, chance 22):

| L | asked mean | med | top1 | top5 | not-asked mean | med | top1 | top5 | paired diff [CI] |
|---|---|---|---|---|---|---|---|---|---|
| 21 | 15.7 | 12 | .11 | .32 | 18.6 | 17 | .01 | .14 | -3.0 [-4.3, -1.6] |
| 22 | 8.9 | 5 | .11 | .54 | 15.2 | 12 | .05 | .25 | -6.3 [-8.6, -3.8] |
| 23 | 8.7 | 5 | .11 | .52 | 13.3 | 9 | .05 | .32 | -4.6 [-7.6, -1.7] |
| 24 | 5.4 | 2.5 | .20 | .85 | 10.3 | 5 | .29 | .52 | -4.9 [-7.8, -2.0] |
| 25 | 3.6 | 1 | .57 | .89 | 9.9 | 4 | .35 | .56 | -6.4 [-9.2, -3.7] |
| 26 | 2.4 | 1 | .82 | .92 | 8.8 | 4 | .29 | .54 | -6.4 [-8.7, -4.4] |
| 27 | 1.4 | 1 | .87 | .99 | 8.7 | 6 | .10 | .46 | -7.3 [-8.7, -6.0] |
| 28 | 1.2 | 1 | .94 | .99 | 6.5 | 4 | .19 | .65 | -5.3 [-6.6, -4.0] |

**By which question was asked** (mean rank / top-1):

| attribute | layer | asked capital | asked currency | asked language | asked calling_code |
|---|---|---|---|---|---|
| capital | 25 | **8.0 / .69** | 2.7 / .62 | 3.6 / .58 | 5.4 / .56 |
| capital | 28 | **1.0 / 1.00** | 11.7 / .02 | 4.9 / .23 | 6.8 / .18 |
| currency | 25 | 10.5 / .24 | **4.0 / .58** | 7.0 / .29 | 10.4 / .19 |
| currency | 28 | 12.2 / .05 | **1.1 / .94** | 10.0 / .31 | 6.8 / .54 |
| language | 25 | 6.9 / .45 | 12.4 / .31 | **3.6 / .57** | 10.5 / .29 |
| language | 28 | 5.2 / .25 | 9.0 / .13 | **1.2 / .94** | 5.3 / .19 |

**Reading.**
- **Before L24, no value is readable whether asked or not.** Capital and currency stay near chance through L23. Language is the exception: it is already better than chance at L21-23 when asked (median 5 of 43), because the question "which language" alone narrows the field.
- **From L24 every value becomes readable even when NOT asked.** At L25 the not-asked median rank is 1 / 5 / 4 (capital / currency / language) and top-5 is .83 / .54 / .56, all far above chance.
- **Capital is as readable unasked as asked through L25.** The medians are identical (2, then 1). The asked mean is worse only because of a tail of countries, and the not-asked runs are actually ahead on the mean (+5.4 / +4.1).
- **The question matters for currency and language from L24**, with a paired advantage of 3.6-6.4 ranks. Even so, their not-asked ranks are about 2-6x better than chance.
- **Selection happens at L27-28.**
  - The asked value goes to rank 1 (top-1 .87-1.00).
  - Not-asked values are pushed back down. At L27, capital's not-asked top-1 falls from .52 to .08.
  - The paired gap widens to 5-12 ranks.
- **Summary:** blocks 23-25 write several of the entity's facts at the answer position regardless of the question (strongly for capital, partly for currency and language), and blocks 26-27 select the asked one and suppress the rest.
- **Caveats.** This is a direct-path readout over a restricted candidate set, and first tokens only. Mean ranks have long tails, so trust the medians and top-k.

## 6. Top tokens in the last-column residual (`--phase toptokens`, 2026-10-22)

**Setup.**
- Flags: JP, BR, EG, DE, MX, KE, IN, ES. Each was asked all 4 questions, once with the image and once with the country named in text (64 prompts).
- Residual lens: the residual after block L-1 at the last prompt column, passed through the model's own final norm and lm_head. Top-20 tokens over the full vocabulary (152k).
- Self-check: the lens at L28 reproduces the model's logits (asserted).
- Block writes: what each block's attention and MLP adds, through W_U·gain. 20 promoted and 10 suppressed tokens per block, blocks 16-27.
- Artifacts: `toptokens.json` (5.1 MB) and `TOPTOKENS.md` were written on molab (download buttons in the notebook) and not copied here. The numbers below come from the JSON.

**Full-vocabulary rank of this country's own value, median over 8 flags (image; asked | asked a different question):**

| L | capital | currency | language | calling code | name (English, 1st tok) |
|---|---|---|---|---|---|
| 22 | 18407 \| 29688 | 3201 \| 43639 | 1141 \| 47881 | 79524 \| 56553 | — \| 16683 |
| 23 | 13673 \| 18840 | 3190 \| 54323 | 37 \| 61459 | 93268 \| 77169 | — \| 11800 |
| 24 | 34 \| 6725 | 584 \| 36988 | 12 \| 42574 | 88244 \| 114070 | — \| 1627 |
| 25 | 5 \| 938 | 42 \| 16504 | 5 \| 20999 | 103289 \| 114728 | — \| 85 |
| 26 | 2 \| 320 | 3 \| 4887 | 1 \| 9912 | 11774 \| 83886 | — \| 23 |
| 27 | 1 \| 98 | 1.5 \| 42 | 1.5 \| 3574 | 17 \| 6258 | — \| 20 |
| 28 | 1 \| 85 | 1 \| 23 | 1 \| 386 | 9 \| 367 | — \| 13 |

The text-prompt numbers are close to these.

**This corrects the reading of section 5.**
- Unasked values were "readable" only relative to the 43-80 values of the same attribute.
- Over the whole vocabulary they sit at rank 300-40,000 at L24-26, nowhere near the top 20.
- The asked value enters the top 20 at L24-25.
- So the residual does not hold several facts as top-of-vocabulary predictions. Any multi-fact content is sub-dominant: it only shows up when the readout is restricted to the right answer set.

**What fills the top-20 instead (pooled over the 8 image prompts per question):**

| layers | content | examples |
|---|---|---|
| ≤ L22 | Junk: special and high-frequency tokens, Chinese filler | `<\|object_ref_start\|>`, ' yes', ' no', ' a', 发展前景 |
| L23-25 | The answer CATEGORY's prototypes, mostly the same for every flag and often in Chinese | capital: 北京 / Beijing, 华盛顿 / Washington, 'berra' (Canberra), ' 서울' (Seoul), 拉萨 (Lhasa), ' الرياض' (Riyadh). currency: 人民币 (RMB), ' USD', ' Ru'/' rub', ' frank', 卢. language: 英语 / ' English', 汉语, 普通话, ' Arabic', ' Hindi' |
| L24-26 | The country's own identity and value appear, often in another language | Japan: 东京 (Tokyo, L24-25), 'JP' and 円 / 日 under the currency question. Brazil: 巴西 (Brazil), ' Brazilian', 葡萄牙 (Portugal), then ' Portuguese' (L25) |
| L26-27 | Format tokens join | ' The', ' A', ' ', ' B' |
| L27-28 | The asked value is rank 1. Its neighbours fill the rest | Tokyo + ' Kyoto', ' Seoul', ' Taipei', ' Osaka'. ' J' + ' IDR', ' USD', ' EUR', ' CAD' |

**What each block writes (image prompts):**
- **attn22-23 (the movers):** country and flag content.
  - JP: 在日本 ('in Japan'), 本国, 两国, and the flag's colour: 红 / 红色 / ' red' / ' crimson' / ' rouge'.
  - These are the entity and visual features, not the answer.
- **mlp23:** the category prior, nearly identical across flags.
  - Under the capital question it promotes Washington / Beijing / Ottawa / Canberra / Ankara for Japan, Egypt and Kenya alike.
  - Under currency: RMB / USD / 'exchange'. Under language: 'en' / 语文 / 的语言.
- **mlp25:** country-specific value content.
  - Brazil/language: 葡萄牙, ' Portuguese', ' pt', ' пор'; it suppresses ' speaking' / 'speak'.
  - Germany/currency: ' EUR'.
  - Egypt/capital: 'airo'.
  - Kenya/capital: ' Eld', 'letics', 'Ath'. These are Kenyan associations (Eldoret, athletics), not Nairobi.
  - The asked value is in mlp25's top-20 in about half of the prompts. It appears in no block's top-20 before 23.
- **mlp26:** mostly answer-format tokens (' The', ' A', ' ', ' B'). In a minority of prompts, value tokens of other countries for the same attribute (3.4 / 20 slots on average).
- **mlp27:** neighbours of the chosen answer (Osaka, Kyoto, ' TOK' for Japan).

**Reading.**
- The last column moves through three stages:
  1. answer type, from the question (L23; mlp23 writes a generic "capital city" or "currency" vector);
  2. entity and value, from the movers and mlp24-25 (L24-25), often in non-English tokens;
  3. surface form (L26-28: format tokens, then the asked value at rank 1).
- This fits the type-then-value ordering, and mlp25 as the block that writes the value.
- It does not support "the residual holds several facts at once" at top-k level.
- Caveats:
  - Direct lens only.
  - 8 flags.
  - Typing uses English first tokens, so 东京 or 巴西 count as 'other'. The type shares in `class_counts` therefore undercount entity content.

**Which input each block's write follows.** For each block, I measured how much its top-20 promoted tokens overlap between two prompts (32 image prompts):
- **same flag, different question:** if this overlap is high, the block's write is determined by the country;
- **same question, different flag:** if this overlap is high, the block's write is determined by the question.

| site | same flag, diff question | same question, diff flag | role |
|---|---|---|---|
| attn21 | .07 | .32 | question |
| attn22 | .46 | .15 | entity |
| attn23 | .55 | .03 | entity |
| mlp23 | .02 | .48 | question (answer-type prior) |
| mlp24 | .09 | .05 | neither |
| mlp25 | .02 | .05 | neither (conjunction: depends on both) |
| mlp26 | .34 | .46 | format (shared) |

**What attn23 writes for one flag.** It is the same under all four questions:
- JP: 红 / 红色 / red / 在日本 / 日本.
- BR: 巴西 / Brazil / Brazilian. BR's list also contains 贵阳 / 贵州 / 遵义, which look like spurious near-neighbours.

**Reading.** The movers write the entity and flag-colour features, regardless of the question. They do not bring in the asked attribute.

**Router-window blocks (attn 18-21).** The full dumps are saved here as `toptokens.json` (all 64 prompts × 28 layers, top-20 with probabilities and the per-block writes) and `TOPTOKENS.md`. In both tables, a token's count is the number of the 8 flags in whose write that token appears.

Overlap of the top-20 promoted tokens, same flag / same question:

| site | image | text |
|---|---|---|
| attn18 | .27 / .66 | .13 / .81 |
| attn19 | .27 / .54 | .11 / .71 |
| attn20 | .04 / .69 | .05 / .79 |
| attn21 | .07 / .32 | .04 / .42 |

- attn 18-20 are strongly question-specific. Through the unembedding, though, their writes are uninterpretable: filler such as 推荐阅读 'recommended reading', ' APPLY' and 'chedulers'.
- **attn21 is the first block whose write is readable, and it reads as the attribute's NAME:**

| question | attn21 promotes (image) |
|---|---|
| capital | 首都 'capital' 6/8, 的政治 'political' |
| currency | 货币 'currency', 兑换 'exchange', 提现 'withdraw cash', 退税 'tax refund' |
| language | 的语言 'the language', 普通话 'Mandarin', 语文 |
| calling_code | 号码 'number', 电话 'telephone', 拨打 'dial', 通话 'call' 8/8 |

- The text prompts give the same attn21 lists, plus '(currency' and ' телеф'.
- attn21 never promotes a country-specific value.

**MLP 21-23.** They turn the type into prototype answers, the same for every flag:
- language: MLP 21 gives English / '(language'; MLP 22 gives Urdu / Hindi / Arabic / 汉语.
- capital: MLP 23 gives Washington / Beijing / Ottawa / Canberra.
- currency: MLP 23 gives USD / RMB / exchange.

**Reading.** The routers write WHICH attribute (its type label), not its value. The value first appears at MLP 24-25, where the entity (attn 22-23) and the type meet.

## 7. Where attention blocks 21-23 read from (`--phase attnsources --attn_impl eager`, 2026-10-22)

**Setup.**
- Same 64 prompts as section 6. Full output in `attn_sources.json`.
- Each head's write at the last column is split exactly by key group: A@V is linear in the keys, and A@V is asserted to equal o_proj's input.
- The top-20 tokens of the block's write are scored by how much of their summed logit each source group contributes.
- Groups:
  - IMAGE prompts: system, object (the 8 `entity_only` flag tokens), image_background (the other 136 image tokens), question, assistant_prefix.
  - TEXT prompts: object = the country name's tokens. The instruction comes BEFORE the name there, so the instruction's words (which list every attribute: "capital city", "3-letter currency code", "international calling code") fall in `system`.

Columns are shares of the block's top-20 logit (image | text):

| block, asked | system | object | image bg | question | asst prefix |
|---|---|---|---|---|---|
| attn21 capital | .03 \| .34 | .04 \| .22 | .39 \| — | .49 \| .44 | .05 \| .00 |
| attn21 currency | .03 \| .56 | .05 \| .24 | .33 \| — | .61 \| .24 | -.02 \| -.04 |
| attn21 language | .02 \| .46 | .04 \| .35 | .31 \| — | .61 \| .20 | .02 \| -.01 |
| attn21 calling_code | .01 \| .98 | .00 \| .04 | .04 \| — | 1.00 \| .05 | -.06 \| -.07 |
| attn22 (mean of 4) | .05 \| .24 | .14 \| .58 | .35 \| — | .38 \| .13 | .08 \| .05 |
| attn23 (mean of 4) | .03 \| .15 | .14 \| .57 | .49 \| — | .20 \| .14 | .14 \| .15 |

**attn21 (heads 21.0, 21.4, 21.5, 21.1, 21.21, 21.25) reads the asked attribute's word.**
- JP / capital: 21.0 puts 0.45 on ' capital' in the instruction (col 165) and 0.28 on ' capital' in the question (col 207).
- 21.4 and 21.5 do the same. 21.5 writes 政府 / 首都 / 朝廷.
- Text / calling code: 21.4 puts 0.67 on ' calling' and 0.22 on ' code'. It writes 基站 / 接听 / 通话 / 电信 / 号码.
- So the router selects the mention of the asked attribute, including its mention inside the instruction that lists every attribute.
- The image-background share at attn21 (.31-.39 under the image prompts) comes mostly from head 21.1. It writes country words (回国 / 在国内 / 本国 / 入境), not attribute words, so it already behaves like a mover.

**attn22-23 (the movers) read the entity mostly OUTSIDE the flag's own patches.**

| source | share | what it is |
|---|---|---|
| flag patches (`entity_only`) | .10-.19 | Visual features. JP: head 23.2 attends to flag tokens and writes 圆形 / 直径 / 圆 (circle / diameter); 23.6's object term writes 红 / 紅 / 白 / Scarlet. |
| other image tokens | .43-.60 (attn23) | Mostly the top row of the blank canvas (image-relative indices 5-6, prompt cols 20-21), plus a few tokens near the flag (idx 39, 43, 53). These carry 在日本 / 日本 / 丸 (circle). Likely "register"-style tokens (Darcet et al. 2024) that collect global content. |
| question / assistant text | .14-.34 | The question's ' the' (col 201) and the assistant header ('<\|im_start\|>', '\n', ':'). By block 23 these tokens already hold the entity. JP: 23.6 puts 0.45 on ' the' and that term writes 红 / red / 两国. |
| system newline (col 2) | most attention, little write | Attention sink: .12-.18 of the attention, ≤.10 of the logit. |

- **Text prompts:** the movers read the country NAME directly. The object share is .57 (attn22) and .57 (attn23), and ' Japan' / ' Kenya' / ' Egypt' are the most attended keys after the sink.

**Reading.**
- Routers (attn21) copy the asked attribute's word.
- Movers (attn22-23) copy the entity.
- With images, the movers rarely read the flag patches directly. They read image tokens that collect the image's content (blank canvas tokens, neighbours) and text tokens that already absorbed it.
- So "the movers carry the entity from the flag to the answer position" is only the last hop.
- Caveat: direct paths only. Shares are of the top-20 tokens' logit, not causal effects.
