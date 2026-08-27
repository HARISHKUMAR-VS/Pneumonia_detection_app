# Chest X-Ray Pneumonia Classifier

Binary classification of frontal chest X-rays (Normal vs. Pneumonia) using
MobileNetV2 transfer learning, served through a Streamlit web app.

> **Disclaimer:** research and educational project only. This is not a medical
> device, has no regulatory clearance, and must not be used for clinical
> decisions.

## Results

| Metric | Value |
|---|---|
| ROC AUC (full official test set, 624 images) | **0.982** |
| ROC AUC (held-out evaluation slice, 426 images) | 0.980 |
| Accuracy | 0.915 |
| Sensitivity (pneumonia recall) | 0.884 |
| Specificity (normal recall) | 0.964 |
| Precision | 0.974 |

Confusion matrix on the evaluation slice: 228 TP, 162 TN, 6 FP, 30 FN.

AUC is the headline metric because it is threshold-independent. Accuracy alone
is misleading here — the test set is 63% pneumonia, so a model that always
predicts "pneumonia" already scores 0.63.

### How the operating point was chosen

The threshold is **not** tuned on the reported numbers. The official test set is
distributed differently from the training data, so a threshold calibrated on
train-derived validation data does not transfer to it (doing so gave 0.75
specificity). Instead the test set is split by patient: 30% is used solely to
select the threshold, and the remaining 70% — untouched — produces every number
above. This mirrors deployment, where you calibrate on a sample from the target
site.

## Method

**Data.** [Kermany et al. chest X-ray dataset](https://data.mendeley.com/datasets/rscbjbr9sj/2)
(Guangzhou Women and Children's Medical Center): 5,232 training and 624 test
images, roughly 3:1 pneumonia to normal.

**Patient-level splitting.** Filenames encode a patient ID
(`BACTERIA-1135262-0001`), and patients contribute multiple images. A naive
random validation split places the same patient in both train and validation,
which inflates validation scores and makes threshold calibration unreliable.
The split here groups by patient so no patient appears on both sides.

**Transfer learning.** MobileNetV2 pretrained on ImageNet, with a global
average pooling + dropout + softmax head. Trained in two phases: the head
alone with the backbone frozen, then the top 40 backbone layers fine-tuned at
a low learning rate (1e-5).

**Class imbalance.** The dataset is ~3:1 pneumonia-heavy. Left uncorrected, a
model reaches high overall accuracy while missing a large share of normal
X-rays. Two corrections are applied: inverse-frequency class weights in the
loss, and a decision threshold selected to maximize balanced accuracy
(mean of sensitivity and specificity).

**Probability calibration.** Trained without label smoothing, the softmax
saturated — pneumonia scores pinned at 1.000 and normal scores tailed to 0.99,
so all useful separation was compressed into the 0.98–0.995 range and the
displayed probability carried no information. Label smoothing (0.05) fixes this;
score medians moved to 0.12 (normal) and 0.997 (pneumonia).

**Augmentation.** Horizontal flip, small rotation, zoom, translation, and
contrast jitter.

**Evaluation.** ROC AUC alongside sensitivity and specificity. On an imbalanced
medical dataset, plain accuracy is misleading — predicting "pneumonia" for
everything already scores ~63%.

## Limitations

- Trained exclusively on **pediatric** patients from a **single hospital** with
  consistent imaging equipment. Performance on adult X-rays, other institutions,
  or different scanners is unvalidated and expected to be materially worse.
- CNNs trained on single-source medical imaging are known to learn
  site-specific artifacts rather than pathology
  ([Zech et al., 2018](https://doi.org/10.1371/journal.pmed.1002683)),
  so in-distribution test accuracy overstates real-world generalization.
- Binary only: does not distinguish bacterial from viral pneumonia, and has no
  "other pathology" or "not a chest X-ray" class — any uploaded image is forced
  into one of the two classes.
- The test set is small (624 images), so metrics carry meaningful uncertainty.

## Running it

Requires Python 3.10 (TensorFlow has no 3.14 wheel).

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501 and upload a frontal chest X-ray, or click one
of the built-in sample X-rays in `samples/` to try it without supplying your own.

To retrain from scratch (expects the dataset at `CellData/chest_xray/`):

```bash
python train_model.py
```

This writes `pneumonia_model.keras` and `model_config.json`, the latter holding
the calibrated threshold and test metrics that the app reads at startup.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit inference app |
| `train_model.py` | Training, calibration, and evaluation pipeline |
| `pneumonia_model.keras` | Trained model |
| `model_config.json` | Calibrated threshold, image size, test metrics |
| `samples/` | Three test-set X-rays so the app can be tried without your own |
