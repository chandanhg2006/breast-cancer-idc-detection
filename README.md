# Breast cancer (IDC) detection with a CNN

Classifies breast histopathology image patches as IDC (invasive ductal carcinoma) or non-IDC.

## Data
Add the dataset name, link and licence here. The images are not included in this repository.

## Method
- Train/validation/test split by patient (70/15/15), so no patient is in two sets
- Augmentation on training images only, with balanced class weights
- Three convolution blocks, early stopping on validation loss

## Run
    pip install -r requirements.txt
    # set DATA_DIR in train.py first
    python train.py

## Results
Test set of 7,166 patches from patients not used in training or validation (threshold 0.5).

| Metric | Value |
|---|---|
| Accuracy | 87.8% |
| Majority-class baseline | 70.3% |
| ROC AUC | 0.940 |
| IDC precision | 0.885 |
| IDC recall | 0.676 |

Confusion matrix: 4850 true negatives, 187 false positives, 689 false negatives, 1440 true positives.

## Limitations
Academic project on a subset of patients. The model misses about 32% of IDC patches. Not for clinical use.
