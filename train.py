"""CNN for IDC detection in breast histopathology patches, split by patient.
Set DATA_DIR below, then run in Jupyter or with: python train.py
Layout: <dataset_root>/<patient_id>/<0 or 1>/*.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator

SEED, SIZE, BATCH = 42, (64, 64), 64
tf.keras.utils.set_random_seed(SEED)

# The folder that CONTAINS the patient folders (10255, 10256, ...)
DATA_DIR = r"C:\Chandan Files\Breast cancer photos"
MAX_PATIENTS = 40
root = Path(DATA_DIR)

# Split by patient, so no patient appears in more than one set
patients = sorted(p for p in root.iterdir() if p.is_dir() and p.name.isdigit())
rng = np.random.default_rng(SEED)
rng.shuffle(patients)
patients = patients[:MAX_PATIENTS]
n = len(patients)
assert n >= 10, "Need at least 10 patient folders"
a, b = int(0.7 * n), int(0.85 * n)

def table(folders):
    rows = [(str(f), f.parent.name, p.name)
            for p in folders for f in p.glob("[01]/*.png")]
    return pd.DataFrame(rows, columns=["path", "label", "patient"])

train, val, test = table(patients[:a]), table(patients[a:b]), table(patients[b:])
for name, df in [("train", train), ("val", val), ("test", test)]:
    print(name, df.patient.nunique(), "patients", df.label.value_counts().to_dict())

# Augment the training data only
augment = ImageDataGenerator(rescale=1/255, rotation_range=15, zoom_range=0.1,
                             horizontal_flip=True, vertical_flip=True)
plain = ImageDataGenerator(rescale=1/255)

def flow(gen, df, shuffle):
    return gen.flow_from_dataframe(df, x_col="path", y_col="label", target_size=SIZE,
                                   batch_size=BATCH, class_mode="binary",
                                   classes=["0", "1"], shuffle=shuffle)

train_gen = flow(augment, train, True)
val_gen = flow(plain, val, False)
test_gen = flow(plain, test, False)

weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_gen.classes)

model = models.Sequential([layers.Input((*SIZE, 3))])
for filters in (32, 64, 128):
    model.add(layers.Conv2D(filters, 3, activation="relu", padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D())
model.add(layers.GlobalAveragePooling2D())
model.add(layers.Dropout(0.5))
model.add(layers.Dense(1, activation="sigmoid"))
model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),
              loss="binary_crossentropy", metrics=["accuracy"])

model.fit(train_gen, validation_data=val_gen, epochs=25,
          class_weight=dict(enumerate(weights)),
          callbacks=[tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

# The test set is used once, after training
probs = model.predict(test_gen).ravel()
pred, true = (probs >= 0.5).astype(int), test_gen.classes
print("Majority-class baseline accuracy:", max(np.mean(true), 1 - np.mean(true)))
print("ROC AUC:", roc_auc_score(true, probs))
print(confusion_matrix(true, pred))
print(classification_report(true, pred, digits=3, target_names=["No IDC", "IDC"]))
model.save("idc_cnn.keras")
