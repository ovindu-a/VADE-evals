# X11-X14 hold checks: do the paper's headline results survive? (2026-10-29)

These are reviewer-style checks on the claims that `PAPER_FLOWS.md` leans on. All were run on Qwen2.5-VL-7B.

**How they were run**
- Notebook: molab `notebooks/x11_hold_checks.py`, fork `nb_5V4NrZQhqxgCfjrjk4dizs`, on an RTX Pro 6000.
- Code: `molab` branch, commits ce1c0ac, 2955355 and 7d8504d. The same changes are applied to main uncommitted.
- Numbers: transcribed from the notebook logs into `full/X11_transcribed.md`.
- Raw rows: still on molab under `/tmp/x11/VADE-evals/results/x11_hold_checks/full/`. Download them from the zip button to re-aggregate.
- The answer matcher is `methods/common/text_match.py`, which is VADE's `score.py` matcher copied verbatim. `score.py` itself is not in the HF bucket.

| # | Claim under test | Verdict | Key numbers |
|---|---|---|---|
| X11 | Movers are necessary: zeroing the 10 mover heads costs ~51 pp vs ≤1.3 pp for random heads (P2). | **HOLDS, stronger.** | **Mean**-ablating the movers: 89.0 → 26.8% (−62.2 pp). Zero-ablating them: 38.2% (−50.8). 10 block-matched random sets: 88.1–90.2% zeroed, 88.4–89.9% mean-ablated (max drop 0.9 pp). Language, the old exception, falls from 93.5 to 48.8% under mean ablation (77.4% under zeroing). n = 672 per arm. |
| X12 | From block ~24 the answer position builds the value without attending elsewhere, but needs its MLPs (X10 pilot). | **HOLDS on all three entities.** | Cut from L24, flags (84): attend-to-self-only 79.4%, zero attention 66.9%, zero MLP 2.3%. Celebrities (84): 72.3 / 59.5 / 24.5%. Brands (128): 79.0 / 37.0 / 31.1% (founding year is weak in every arm). Birth year is the exception: attend-to-self-only keeps 11% but zero attention keeps 88%, so report both arms. |
| X13a | Mover activations are interchangeable between an image and a text-named entity (X1, flags 91.7%). | **GENERALIZES, at flags-level magnitude on entity facts.** Per attribute, cross / same donor, image recipient: brands hq_country 100.0 / 100.0 (n = 83); celebrities nationality 95.7 / 91.4 (n = 70); native_language 93.6 / 89.4 (n = 47). Text recipient: 100.0 / 97.6, 91.4 / 97.1, 93.6 / 93.6. Years are ~20% and occupation/industry 0–5%, and those are what pull the pooled number down. | With common10: brands, image recipient cross 52.3 vs same 52.8, text recipient cross 52.2 vs same 51.1. Celebrities: image 52.5 vs 50.0, text 52.5 vs 52.9. Self and random controls ~0. n = 176–240 per arm. The pooled ~52% includes year and category attributes that the movers do not carry. |
| X13b | Movers + question heads compose a new answer (E4, flags 78.8%). | **DOES NOT generalize.** | Brands 0.0% (n = 48); celebrities 12.3% (n = 114); random 0%; whole-window ceiling 83.3 / 82.5%. The movers alone now transfer the entity (39.6 / 47.4%). The **question heads alone move the question only 12.5 / 21.1%**, so the router top-8 is the bottleneck off flags. |
| X14 | The same readout edit is attribute-selective at MLPs 23–26 and a whole-entity swap at the movers (E3, flags). | **DOES NOT replicate on celebrities.** | MLP 23–26 readout edit: cause only 4.7 / 5.0 / 11.4% (nationality / occupation / native language), against a full-swap ceiling of 59.2 / 23.7 / 78.1%. Head readout edit: cause 57.8 / 0 / 82.5% with iso ~53%. On flags the MLP edit gave cause 59–92% with iso 76–92%. |

## What this changes in PAPER_FLOWS.md

- **Strengthened.** Mover necessity (#2) now has an on-distribution ablation and 10 random draws. The
  "language has a mover-independent route" caveat shrinks a lot.
- **Confirmed at scale.** The attention cut-off (#11) is no longer a 16-flag pilot. It holds on 84 flags and 84
  celebrities, and so can move up to grade A− and support Flow A §6.
- **Generalized.** Cross-modal interchange (#3) holds on all three entity types at 89-100% for entity facts
  (country/language-like), with cross ≈ same. Years (~20%) and categories (~0%) are not carried by the movers
  in either modality. This consistent split is itself a result.
- **Flags-only.** Composition (#6) and the head-vs-MLP selective edit (#5) hold on flags only. Composition fails
  because the question heads are weak. The selective-edit failure could be a site/rank choice: blocks 23–26 and
  rank 128 were tuned on flags, and on celebrities 42–44% of nationality/language answers survive even with the
  MLPs zeroed from L24 (X12). That suggests the lookup is spread wider or sits later. **Flow B's core claim
  is therefore at risk** until X14 is rerun with entity-specific blocks and rank (e.g. MLP 24–27, rank 256).
  Flow A, ending on the attention cut-off rather than the editing contrast, is now the safer main story.

## Row-level statistics (from the downloaded rows, `full/raw/`)
- **X11**, 2,000 country-clustered bootstraps:
  - zero-ablating the movers costs 50.7 pp [45.5, 55.4];
  - mean-ablating them costs **62.2 pp [57.7, 67.0]**;
  - net of the 10 random draws, the costs are 51.0 [45.9, 55.5] and 62.4 [57.8, 67.1];
  - mean ablation hurts more than zero ablation by 11.5 pp [7.7, 15.3].

## Still open from this batch
2. Download the full-run zip for row-level CIs (`results/paper_stats/compute_stats.py` can take the rows).
4. A follow-up to X14: a block/rank sweep at the MLP site on celebrities before Flow B relies on it.
