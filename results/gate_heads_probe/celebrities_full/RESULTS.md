# X6 on celebrities (molab, 2026-10-22)

Same run as `../flags_full/RESULTS.md`, entity = celebrities.
- 36 eligible rows: the clean answer is `known` + the correct name.
- Raw files are in the molab session (https://molab.marimo.io/notebooks/nb_CQa3fAb8SB6LSMvbG3NhJG).

| B. logit(known) − logit(unknown) | value |
|---|---|
| clean | +0.354 |
| knock out the 5 gate heads | **−0.795** |
| knock out random 5-head set 0 / set 1 | +0.311 / +0.165 |

The gate heads' direct writes on that axis are again tiny (−0.024 to +0.012).

| C. swap the gate heads' values from… | known + base name | known + donor's name | known + other | unknown | donor's own answer is known |
|---|---|---|---|---|---|
| self | 100.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| another celebrity | 91.7 | **0.0** | 5.6 | 2.8 | 69.4 |
| blank canvas | 22.2 | 0.0 | 0.0 | **77.8** | 0.0 |
| 32×32-degraded same face | 52.8 | 0.0 | 0.0 | **47.2** | 0.0 |

A. Attention on the fact prompt, from the answer column:
- 16.14 and 16.20 put 0.99 of their mass on the question.
- 16.1 puts 0.66 on the question and 0.23 on the system prompt; 16.17 puts 0.55 on the question and 0.42 on
  the system prompt.
- 17.21 puts 0.48 on the assistant prefix and 0.37 on the question.
- Image ≤0.09 for every gate head.

## Reading

On faces the familiarity effect is much stronger than on flags:
- values from a blank image make 78% of known celebrities "unknown";
- values from a degraded copy of the same face make 47% unknown;
- another celebrity's values never transfer that person's name.

So the five heads carry a **graded familiarity / confidence signal with no identity**. Celebrities sit closer
to the decision threshold (clean gap +0.35 vs +1.92 on flags), which is why the paper's effect is largest on
faces. It is an abstention gate, not a recognition gate.
