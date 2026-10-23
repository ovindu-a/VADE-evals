# X6: what the gate heads read, and what they carry (flags, molab RTX Pro 6000, 2026-10-22)

`methods/gate_heads_probe.py` (molab `6ebc49e`):
- 84 flags; eager attention.
- Gate heads: 16.1, 16.14, 16.17, 16.20 and 17.21.
- Raw `summary.json` / `swaps.jsonl` are in the molab session (https://molab.marimo.io/notebooks/nb_CQa3fAb8SB6LSMvbG3NhJG).

The numbers below were copied from the printed tables.

## A. Where the gate heads look from the answer (last prompt) column

Attention mass, in total, on the `known`/`unknown` contract prompt:

| head | system | object | background | question | the words known/unknown | assistant prefix |
|---|---|---|---|---|---|---|
| 16.1 | 0.023 | 0.000 | 0.002 | 0.814 | 0.153 | 0.009 |
| 16.14 | 0.000 | 0.000 | 0.000 | 0.989 | 0.009 | 0.002 |
| 16.17 | 0.064 | 0.000 | 0.000 | 0.916 | 0.015 | 0.004 |
| 16.20 | 0.005 | 0.000 | 0.000 | 0.908 | 0.086 | 0.001 |
| 17.21 | 0.037 | 0.001 | 0.023 | 0.427 | 0.006 | 0.506 |
| movers (for comparison) | 0.15-0.89 | ≤0.03 | 0.01-0.11 | 0.06-0.66 | ≤0.08 | ≤0.19 |

On the fact prompt the picture is the same:
- 16.14 and 16.20 put 0.98-1.00 of their mass on the question.
- 16.1, 16.17 and 17.21 put 0.53-0.71 on the question, and the rest mostly on the system prompt.
- Image attention stays ≤0.12.

Two cautions:
- **No image at the answer column.** Here the gate heads read the question / instruction text, and 17.21
  also reads the assistant prefix. Per token, 16.1 attends twice as much to the words `known`/`unknown`
  as to the rest of the question.
- **The knockout acts at every position.** This table covers the answer column only, so the heads may still
  read the image from the question tokens.

## B. The known-vs-unknown decision (first answer token)

logit(known) − logit(unknown), mean over items:

| arm | logit gap |
|---|---|
| clean | +1.920 |
| knock out the 5 gate heads | **−0.238** |
| knock out random 5-head set 0 / set 1 | +2.198 / +1.842 |

Direct write of each gate head on that axis is ±0.008-0.032, about 1% of the gap; the movers' writes are
equally small. **The heads' effect on "known" is indirect:** they change what later layers compute, and do
not vote for the token themselves.

## C. Swapping the gate heads' values (all prompt positions) from a donor run

Rows whose clean answer is `known` + the correct name, n = 71:

| donor | known + base name | known + donor's name | known + other | unknown | donor's own answer is known |
|---|---|---|---|---|---|
| self | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| another flag | 95.8 | **0.0** | 1.4 | 2.8 | 91.5 |
| blank canvas | 66.2 | 0.0 | 0.0 | **33.8** | 0.0 |
| 32×32-degraded same flag | 87.3 | 0.0 | 1.4 | 11.3 | 71.8 |

What the swaps show:
- **The heads carry no identity.** Another flag's values never transfer that flag's name (0.0%).
- **They carry part of a familiarity / confidence signal.** Values from a blank canvas, which the model
  calls unknown, flip 33.8% of answers to `unknown`. The degraded copy flips 11.3%, in proportion to how
  much less familiar it is (its own answer is known 71.8% of the time).

## Reading

- These are not entity-recognition heads. At the answer position they read the question and the instruction
  (in 17.21's case, the assistant prefix too), not the image.
- Their write does not name the entity, and they do not directly push toward `known`.
- They do carry a graded "is this familiar?" signal, which steers the downstream known/unknown decision.
- The best description is a **question-conditioned familiarity / abstention pathway**: close to the
  user's "refusal head" hypothesis, and a VLM analogue of Ferrando et al. 2025's known/unknown entity signal.
- **Open:**
  - How the familiarity reaches these heads, if they don't attend to the image at the answer column.
    It may arrive through the question tokens, which do read the image.
  - Celebrities and brands. The celebrities run is in progress.
