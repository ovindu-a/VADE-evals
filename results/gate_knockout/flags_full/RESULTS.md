# X5: entity-gate knockout on flags (molab, RTX Pro 6000, 2026-10-21)

`methods/gate_knockout.py` (molab branch `3a0331e`), full run:
- 84 flags; 924 generations per arm; 9 arms.
- Qwen2.5-VL-7B, sdpa.

Numbers were copied from the notebook's printed tables. The run's `summary.json` / `rows.jsonl` live in the
molab session (`/tmp/x5/VADE-evals/results/gate_knockout/flags_full/`); download them from the notebook
https://molab.marimo.io/notebooks/nb_5x6mHrXpxm1cgNTb5o82VT.

All columns are % of rows the clean model answers correctly (n = eligible rows), except image/color.

| arm | image/fact correct (n=311) | text/fact correct (n=322) | identify `known,<name>` correct / refusal (n=71) | identify_open correct (n=84) | color changed vs clean |
|---|---|---|---|---|---|
| clean | 100.0 | 100.0 | 100.0 / 0.0 | 100.0 | 0.0 |
| ko:12-13 | 95.5 | 99.4 | 84.5 / 14.1 | 100.0 | 13.1 |
| **ko:16-17** | 95.5 | 98.8 | **70.4 / 29.6** | 100.0 | 19.0 |
| ko:19-20 | 84.2 | 95.3 | 100.0 / 0.0 | 100.0 | 9.5 |
| ko:24-25 | 97.4 | 98.1 | 60.6 / 39.4 | 100.0 | 2.4 |
| **ko:gate5** (16.1 16.14 16.17 16.20 17.21) | 97.1 | 99.4 | **18.3 / 81.7** | 100.0 | 4.8 |
| ko:gate5:random0-2 | 97.4-100 | 97.2-99.4 | 100.0 / 0.0 | 100.0 | 1.2-3.6 |

Failure types on the fact probes are almost all `other`: at most 2.3% are `other_entity` and at most 0.3%
are `wrong_attr`. There are no refusals.

## Reading

- **The knockout does not remove recognition of the entity.** With the paper's gate (window or five heads)
  knocked out, the model still:
  - names the flag's country on the open question (100%);
  - answers the four fact questions about it (95.5-97.1%);
  - answers them when the country is named in text (98.8-99.4%).
- **What breaks is the `known`/`unknown` decision in the paper's output contract.**
  - The five gate heads turn 81.7% of correct answers into `unknown`, against 0% for block-matched random
    heads.
  - Yet the same images, asked "Which country does this flag belong to?", are named correctly 100% of the
    time.
- **The effect is not specific to blocks 16-17 either.** Blocks 24-25 cause even more refusals (39.4%) and
  blocks 12-13 cause 14.1%. Only blocks 19-20 hurt the facts (84.2%), with no refusals.
- **So on flags the "gate" is an answer-side abstention / confidence signal, not entity recognition:**
  the user's suspicion, in a sharper form. The five heads are specific: random heads in the same blocks do
  nothing.
- **Caveat: this covers flags only.** The paper's domains are faces, logos, landmarks and artworks, and
  their known-tier selection differs from ours. Run brands / celebrities before generalizing.
