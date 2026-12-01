# Probing the Blind Spots of Adapted Foundation Models in Diabetic Retinopathy Grading

Code, split, model outputs and result tables for the study of how imbalance remedies change
severe-grade detection when DINOv2 ViT-S/14 is adapted to diabetic retinopathy (DR) grading.

- **Design:** 3 adaptation modes (linear probe, LoRA, full fine-tuning) × 4 training losses
  (cross-entropy, weighted cross-entropy, focal loss, balanced softmax) × 3 seeds = 36 trained models,
  plus post-hoc logit adjustment of each cross-entropy model (τ = 1 and τ tuned on validation data).
- **Data:** trained on APTOS 2019 (duplicate-aware split: 2,562 train / 366 validation / 734 test);
  tested on the APTOS test split and on all 516 IDRiD images, which are never used for training or tuning.
- **Published run:** run tag `7b3fd7c3-75348ee6`, Google Colab T4 GPU, 8–9 November 2026.

## What is in this repository

| Path | Content |
|---|---|
| `notebooks/DR_blindspots_FINAL.ipynb` | The notebook that produced the published results (Colab, top to bottom). |
| `src/dr_blindspots.py` | The same code as a plain script (py:percent cells). |
| `src/dr_engine.py` | The metrics and bootstrap engine (pure numpy), copied verbatim from the notebook. |
| `scripts/check_paper_numbers.py` | Checks the numbers quoted in the paper against the result tables. No data, no GPU. |
| `scripts/multiplicity_check.py` | Holm correction for the paired comparisons against CE, with p-values approximated from the shipped intervals; writes `results/tables/holm_check.csv`. No data, no GPU. |
| `scripts/reproduce_tables.py` | Recomputes every table from the saved logits and the public label files. No GPU. |
| `scripts/check_engine_sync.py` | Confirms that the engine copy and the notebook hold the same code as the script. |
| `scripts/build_notebook.py` | Rebuilds the notebook from `src/dr_blindspots.py`. |
| `results/RESULTS.md` | All result tables of the published run, as written by the notebook. |
| `results/tables/` | The same tables as CSV, plus `all_estimates_long.csv` (every metric with seed SD and 95% CI). |
| `results/figures/` | The figures written by the notebook. |
| `results/logits/` | Logits of all 36 models on the validation split, the test split and IDRiD (`{mode}_{loss}_s{seed}.npz`). |
| `results/split_idx.npz` | Row indices of the train, validation and test splits in the APTOS `train.csv`. |
| `docs/PROTOCOL.md` | Hypotheses, endpoints and analysis plan as fixed before the final run. |
| `docs/DATA.md` | Where to get the two datasets and how they must be laid out. |

The images and labels are not redistributed. The near-duplicate example figure (`figS1`) is left out
because it shows dataset images; the notebook regenerates it.

## Three levels of reproduction

### 1. Check the paper against the tables (seconds, nothing to download)

```bash
pip install numpy pandas
python scripts/check_paper_numbers.py
```

This recomputes the run tag from the configuration and the split indices and checks Tables 1–3 and
the numbers quoted in the text. Expected last line: `ALL CHECKS PASSED`.

### 2. Recompute the tables from the saved model outputs (seconds on a laptop CPU)

Download the two public label files (see `docs/DATA.md`), then:

```bash
pip install numpy pandas
python scripts/reproduce_tables.py --aptos-csv data/aptos/train.csv --idrid-dir data/idrid
```

The script applies post-hoc logit adjustment, tunes τ on the validation split, draws the same 2,000
bootstrap resamples as the notebook (seeds 11 and 12) and compares every cell with `results/tables`.
Expected last line: `REPRODUCED`. The tables are written to `reproduced/`.

### 3. Rerun everything from the images (GPU)

Open `notebooks/DR_blindspots_FINAL.ipynb` in Google Colab, choose a T4 GPU and run all cells.
The first cells explain how to supply the Kaggle token for APTOS and where to put the IDRiD archive.
Every finished training run is saved, so an interrupted session continues where it stopped.
In the published run the saved model outputs span about 40 minutes of training on one T4.

Outside Colab:

```bash
pip install -r requirements.txt
export DR_WORK=/path/to/workdir        # holds raw data, caches and outputs
python src/dr_blindspots.py
```

`DR_SMOKE=1` runs a tiny version (56-pixel images, one epoch, two seeds) to test the pipeline.

## What to expect when rerunning

- The split is deterministic given the frozen DINOv2 features (seed 42). Feature values can differ in the
  last digits between GPU and library versions; if a similarity sits exactly at the 0.99 threshold the
  duplicate groups, and therefore the split, could change. The notebook prints the run tag, so a different
  split is visible at once. To reuse the published split, load `results/split_idx.npz`.
- Training uses mixed precision on a GPU and is not bit-reproducible. Rerun results should agree with the
  published ones within the seed standard deviations in `results/tables/all_estimates_long.csv`.
- Level 2 is deterministic: it starts from the saved logits.

## Software

The published run used the default Colab runtime of November 2026 with `timm` and `tabulate` installed by
pip. The exact package versions were not recorded; `requirements.txt` lists the packages without pins.

## Licence and data terms

The code is released under the MIT licence (`LICENSE`). APTOS 2019 is subject to the rules of the Kaggle
competition; IDRiD is released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
dataset DOI 10.21227/H25W98). Neither dataset is redistributed here; details are in `docs/DATA.md`.
Cite both datasets when you use them.

## Citation

See `CITATION.cff`. The author details will be completed when the paper is published.
