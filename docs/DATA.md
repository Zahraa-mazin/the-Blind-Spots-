# Data

Neither dataset is redistributed here.

## APTOS 2019 Blindness Detection

- Source: https://www.kaggle.com/c/aptos2019-blindness-detection (accept the competition rules first;
  *Late Submission* opens the data tab).
- Terms: the data are distributed through Kaggle under the rules of the competition (see the *Rules* tab);
  read them before use. This is why no image and no label file is included in this repository.
- Used: `train.csv` (columns `id_code`, `diagnosis`) and `train_images/` (3,662 labelled images).
  The competition test images have no public labels and are not used.
- For `scripts/reproduce_tables.py` only `train.csv` is needed. The split indices in
  `results/split_idx.npz` refer to the row order of this file.

## IDRiD (Indian Diabetic Retinopathy Image Dataset)

- Source: IEEE DataPort, dataset "Indian Diabetic Retinopathy Image Dataset (IDRiD)", archive
  `B. Disease Grading.zip`. Dataset paper: Porwal et al., *Data* 3(3):25, 2018, https://doi.org/10.3390/data3030025.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0), as stated on the IEEE DataPort page and
  on https://idrid.grand-challenge.org/Data/ (checked on 11 November 2026). Dataset DOI: 10.21227/H25W98.
  Cite the dataset paper when you use the data.
- Used: all 516 images of the disease-grading part (413 training + 103 testing images in the original
  release) with the column `Retinopathy grade`. In this study all 516 images form the external test set.
- For the notebook: save the archive as `<work dir>/idrid_grading.zip`
  (on Colab: `MyDrive/dr_imbalance/idrid_grading.zip`).
- For `scripts/reproduce_tables.py`: put the two label files in one folder and pass it as `--idrid-dir`:
  `a. IDRiD_Disease Grading_Training Labels.csv` and `b. IDRiD_Disease Grading_Testing Labels.csv`.

The notebook concatenated the two IDRiD label files in the order in which the file system listed them, and
that order was not recorded. `reproduce_tables.py` tries both orders and keeps the one under which the saved
logits separate severe from non-severe images (the other order gives an AUC near 0.5).

## Preprocessing (done by the notebook)

Each image is cropped to the retina (pixels brighter than 15), padded to a square, resized to 224 × 224
with area interpolation and cached as `aptos_224.npz` / `idrid_224.npz` in the work directory.
