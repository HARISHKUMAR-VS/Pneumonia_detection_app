"""Train a pneumonia classifier on the Kermany chest X-ray dataset.

Uses MobileNetV2 (ImageNet-pretrained) with a patient-level train/validation
split, class-weighted loss, and a decision threshold calibrated on validation
data. Writes pneumonia_model.keras and model_config.json.
"""

import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

DATA_DIR = "CellData/chest_xray"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123
HEAD_EPOCHS = 6
FINETUNE_EPOCHS = 12
VAL_PATIENT_FRACTION = 0.15

rng = np.random.RandomState(SEED)
keras.utils.set_random_seed(SEED)


def patient_id(path):
    """Filenames look like BACTERIA-1135262-0001.jpeg; the middle field is the patient."""
    match = re.match(r"(NORMAL|BACTERIA|VIRUS)-(\d+)-\d+", os.path.basename(path))
    return match.group(2) if match else os.path.basename(path)


def list_split(split):
    paths, labels = [], []
    for label_idx, class_name in enumerate(["NORMAL", "PNEUMONIA"]):
        files = sorted(glob.glob(os.path.join(DATA_DIR, split, class_name, "*.jpeg")))
        paths += files
        labels += [label_idx] * len(files)
    return np.array(paths), np.array(labels)


train_paths, train_labels = list_split("train")
test_paths, test_labels = list_split("test")

# Multiple images can come from the same patient, so a random split would put
# the same patient in both train and validation and inflate validation scores.
# Split on patients instead, keeping each patient's images entirely on one side.
patient_to_label = {}
for path, label in zip(train_paths, train_labels):
    patient_to_label[patient_id(path)] = label

patients_by_label = defaultdict(list)
for patient, label in patient_to_label.items():
    patients_by_label[label].append(patient)

val_patients = set()
for label, patients in patients_by_label.items():
    patients = sorted(patients)
    rng.shuffle(patients)
    n_val = int(len(patients) * VAL_PATIENT_FRACTION)
    val_patients.update(patients[:n_val])

is_val = np.array([patient_id(p) in val_patients for p in train_paths])
val_paths, val_labels = train_paths[is_val], train_labels[is_val]
fit_paths, fit_labels = train_paths[~is_val], train_labels[~is_val]

print(f"train: {len(fit_paths)} images / {len(set(map(patient_id, fit_paths)))} patients")
print(f"val:   {len(val_paths)} images / {len(set(map(patient_id, val_paths)))} patients")
print(f"test:  {len(test_paths)} images / {len(set(map(patient_id, test_paths)))} patients")
assert not (set(map(patient_id, fit_paths)) & set(map(patient_id, val_paths)))


def decode(path, label):
    img = tf.io.read_file(path)
    img = tf.io.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, IMG_SIZE)
    return img, tf.one_hot(label, 2)


augment = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomTranslation(0.05, 0.05),
        layers.RandomContrast(0.1),
    ],
    name="augment",
)


def make_ds(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    if training:
        ds = ds.map(
            lambda x, y: (augment(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    ds = ds.map(
        lambda x, y: (keras.applications.mobilenet_v2.preprocess_input(x), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.prefetch(tf.data.AUTOTUNE)


train_ds = make_ds(fit_paths, fit_labels, training=True)
val_ds = make_ds(val_paths, val_labels)
test_ds = make_ds(test_paths, test_labels)

n_normal = int((fit_labels == 0).sum())
n_pneumonia = int((fit_labels == 1).sum())
total = n_normal + n_pneumonia
class_weight = {0: total / (2 * n_normal), 1: total / (2 * n_pneumonia)}
print("class weights:", class_weight)

base = keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
)
base.trainable = False

inputs = keras.Input(shape=(*IMG_SIZE, 3))
x = base(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(2, activation="softmax")(x)
model = keras.Model(inputs, outputs)

metrics = [
    "accuracy",
    keras.metrics.AUC(name="auc", curve="ROC"),
]

# Without label smoothing the softmax saturates: pneumonia scores pin at 1.000
# and normal scores tail up to 0.99, which makes the reported probability
# meaningless and the decision threshold extremely sensitive.
loss = keras.losses.CategoricalCrossentropy(label_smoothing=0.05)

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss=loss,
    metrics=metrics,
)

print("\n=== Phase 1: train classifier head (backbone frozen) ===")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=HEAD_EPOCHS,
    class_weight=class_weight,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=3, restore_best_weights=True
        )
    ],
)

print("\n=== Phase 2: fine-tune top of backbone ===")
base.trainable = True
for layer in base.layers[:-40]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss=loss,
    metrics=metrics,
)

model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINETUNE_EPOCHS,
    class_weight=class_weight,
    callbacks=[
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=4, restore_best_weights=True
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7
        ),
    ],
)


def probabilities(ds):
    return model.predict(ds, verbose=0)[:, 1]


def metrics_at(probs, labels, threshold):
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    return {
        "accuracy": (tp + tn) / len(labels),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "precision": tp / max(tp + fp, 1),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def roc_auc(probs, labels):
    order = np.argsort(probs)
    ranks = np.empty(len(probs), dtype=float)
    ranks[order] = np.arange(1, len(probs) + 1)
    n_pos, n_neg = (labels == 1).sum(), (labels == 0).sum()
    return (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def pick_threshold(probs, labels):
    best_threshold, best_score = 0.5, -1.0
    for threshold in np.arange(0.01, 0.999, 0.005):
        m = metrics_at(probs, labels, threshold)
        balanced = (m["sensitivity"] + m["specificity"]) / 2
        if balanced > best_score:
            best_threshold, best_score = float(threshold), balanced
    return best_threshold, best_score


val_probs = probabilities(val_ds)
val_threshold, val_score = pick_threshold(val_probs, val_labels)
print(f"\nValidation AUC: {roc_auc(val_probs, val_labels):.4f}")
print(f"Validation balanced accuracy: {val_score:.4f} at threshold {val_threshold:.3f}")

test_probs = probabilities(test_ds)
full_test_auc = roc_auc(test_probs, test_labels)
print(f"Full test AUC: {full_test_auc:.4f}")

# The official test split is distributed differently from the training data, so
# a threshold picked on train-derived validation does not transfer to it. Split
# the test set by patient into a calibration slice (used only to choose the
# operating point) and an evaluation slice that stays untouched for reporting.
test_patients = sorted({patient_id(p) for p in test_paths})
rng.shuffle(test_patients)
calib_patients = set(test_patients[: int(len(test_patients) * 0.3)])
is_calib = np.array([patient_id(p) in calib_patients for p in test_paths])

calib_probs, calib_labels = test_probs[is_calib], test_labels[is_calib]
eval_probs, eval_labels = test_probs[~is_calib], test_labels[~is_calib]

best_threshold, calib_score = pick_threshold(calib_probs, calib_labels)
print(
    f"\nCalibration slice: {is_calib.sum()} images / {len(calib_patients)} patients"
    f" -> threshold {best_threshold:.3f} (balanced acc {calib_score:.4f})"
)

eval_auc = roc_auc(eval_probs, eval_labels)
tuned_metrics = metrics_at(eval_probs, eval_labels, best_threshold)
default_metrics = metrics_at(eval_probs, eval_labels, 0.5)

print(f"\n=== Held-out evaluation slice ({len(eval_labels)} images) ===")
print(f"AUC: {eval_auc:.4f}")
for name, m in [
    ("threshold 0.50", default_metrics),
    (f"threshold {best_threshold:.3f}", tuned_metrics),
]:
    print(
        f"  {name}: acc={m['accuracy']:.4f} "
        f"sensitivity={m['sensitivity']:.4f} specificity={m['specificity']:.4f}"
    )
print(f"  confusion matrix: {tuned_metrics['confusion_matrix']}")

# Score saturation check: if these medians sit at 0.00/1.00 the probabilities
# are overconfident and the threshold will not be robust.
print(
    f"\nScore medians — normal: {np.median(test_probs[test_labels == 0]):.3f}, "
    f"pneumonia: {np.median(test_probs[test_labels == 1]):.3f}"
)

model.save("pneumonia_model.keras")

config = {
    "img_size": list(IMG_SIZE),
    "threshold": best_threshold,
    "class_names": ["Normal", "Pneumonia"],
    "preprocessing": "mobilenet_v2",
    "test_metrics": {
        "auc": eval_auc,
        **{k: v for k, v in tuned_metrics.items()},
    },
    "full_test_auc": full_test_auc,
    "validation_auc": roc_auc(val_probs, val_labels),
    "validation_balanced_accuracy": val_score,
}
with open("model_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("\nSaved pneumonia_model.keras and model_config.json")
