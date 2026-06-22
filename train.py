import os
import json
import random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Constants
IMG_SIZE = (224, 224)
BATCH_SIZE = 16  # smaller batch size for small dataset
EPOCHS_BASELINE = 15
EPOCHS_TL_HEAD = 8
EPOCHS_TL_FINE = 8
LEARNING_RATE = 1e-3
AUTOTUNE = tf.data.AUTOTUNE

WORKSPACE = Path.cwd()
OUTPUT_DIR = WORKSPACE / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

print(f"Working Directory: {WORKSPACE}")
print(f"TensorFlow Version: {tf.__version__}")
gpus = tf.config.list_physical_devices('GPU')
print(f"GPU available: {bool(gpus)}")

# 1. Dataset Discovery
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS

def find_class_dirs(root: Path):
    data_dir = root / "Data"
    search_root = data_dir if data_dir.exists() else root
    candidates = []
    for dirpath in search_root.rglob("*"):
        # Skip system, venv, and output folders to avoid data leakage
        if any(part.startswith('.') or part in {'.venv', 'venv', 'outputs', 'node_modules'} for part in dirpath.parts):
            continue
        if dirpath.is_dir():
            try:
                files = list(dirpath.iterdir())
                if any(f.is_file() and is_image_file(f) for f in files):
                    candidates.append(dirpath)
            except PermissionError:
                continue
    
    leaf_dirs = []
    candidate_set = set(candidates)
    for d in candidates:
        if not any((child in candidate_set) for child in d.rglob("*")):
            leaf_dirs.append(d)
    return sorted(leaf_dirs)

class_dirs = find_class_dirs(WORKSPACE)
if not class_dirs:
    raise FileNotFoundError("No class folders with images were found in the workspace.")

class_names = sorted({d.name for d in class_dirs})
print("Detected classes:", class_names)

all_records = []
for d in class_dirs:
    label = d.name
    for img_path in d.iterdir():
        if img_path.is_file() and is_image_file(img_path):
            all_records.append({"filepath": str(img_path), "label": label})

df = pd.DataFrame(all_records)
print("Total images:", len(df))

label_to_index = {label: idx for idx, label in enumerate(class_names)}
df["label_idx"] = df["label"].map(label_to_index)

# 2. Data Splits
train_df, test_df = train_test_split(
    df, test_size=0.15, stratify=df["label_idx"], random_state=SEED
)
train_df, val_df = train_test_split(
    train_df, test_size=0.1765, stratify=train_df["label_idx"], random_state=SEED
)

print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

# Save class mapping immediately
with open(OUTPUT_DIR / "class_mapping.json", "w") as f:
    json.dump(label_to_index, f, indent=2)

# Input Pipeline
def load_image(path, label):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMG_SIZE)
    img = tf.cast(img, tf.float32) / 255.0
    return img, label

def make_dataset(dataframe, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((dataframe["filepath"].values, dataframe["label_idx"].values))
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    if shuffle:
        ds = ds.shuffle(buffer_size=len(dataframe), seed=SEED)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds

train_ds = make_dataset(train_df, shuffle=True)
val_ds = make_dataset(val_df)
test_ds = make_dataset(test_df)

# Data Augmentation Layer
data_augmentation = keras.Sequential(
    [
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.15),
        layers.RandomZoom(0.15),
        layers.RandomContrast(0.1),
    ],
    name="augmentation",
)

# Evaluation Utility
def evaluate_model(model, dataset):
    y_true = []
    y_pred = []
    for images, labels in dataset:
        preds = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(preds, axis=1))
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    cm = confusion_matrix(y_true, y_pred)
    return report, cm, y_true, y_pred

# Model 1: Baseline CNN
def build_baseline_cnn(num_classes):
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    x = data_augmentation(inputs)
    x = layers.Conv2D(16, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(32, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Dropout(0.3)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="baseline_cnn")

print("\n--- Training Custom CNN ---")
baseline_model = build_baseline_cnn(len(class_names))
baseline_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
history_baseline = baseline_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_BASELINE,
    verbose=1
)
baseline_report, baseline_cm, _, _ = evaluate_model(baseline_model, test_ds)
print(f"Baseline CNN Test Accuracy: {baseline_report['accuracy']:.4f}")

# Model 2: MobileNetV2
def build_mobilenetv2(num_classes):
    base_model = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base_model.trainable = False
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    # Preprocessing layer specific to MobileNetV2
    x = keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="mobilenetv2")
    return model, base_model

print("\n--- Training MobileNetV2 (Feature Extraction) ---")
mobilenet_model, mobilenet_base = build_mobilenetv2(len(class_names))
mobilenet_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5, min_lr=1e-6)
]

mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_TL_HEAD,
    callbacks=callbacks,
    verbose=1
)

print("\n--- Training MobileNetV2 (Fine-Tuning) ---")
mobilenet_base.trainable = True
# Freeze all layers except the last 30
for layer in mobilenet_base.layers[:-30]:
    layer.trainable = False

mobilenet_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history_mobilenet = mobilenet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_TL_FINE,
    callbacks=callbacks,
    verbose=1
)
mobilenet_report, mobilenet_cm, _, _ = evaluate_model(mobilenet_model, test_ds)
print(f"MobileNetV2 Test Accuracy: {mobilenet_report['accuracy']:.4f}")

# Model 3: EfficientNetB0
def build_efficientnet(num_classes):
    base_model = keras.applications.EfficientNetB0(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    base_model.trainable = False
    inputs = keras.Input(shape=(*IMG_SIZE, 3))
    # EfficientNetB0 preprocessing is included in the model itself if using tf.keras.applications.EfficientNetB0,
    # but preprocess_input ensures consistency.
    x = keras.applications.efficientnet.preprocess_input(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = keras.Model(inputs, outputs, name="efficientnetb0")
    return model, base_model

print("\n--- Training EfficientNetB0 (Feature Extraction) ---")
efficientnet_model, efficientnet_base = build_efficientnet(len(class_names))
efficientnet_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

efficientnet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_TL_HEAD,
    callbacks=callbacks,
    verbose=1
)

print("\n--- Training EfficientNetB0 (Fine-Tuning) ---")
efficientnet_base.trainable = True
for layer in efficientnet_base.layers[:-20]:
    layer.trainable = False

efficientnet_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

history_efficientnet = efficientnet_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_TL_FINE,
    callbacks=callbacks,
    verbose=1
)
efficientnet_report, efficientnet_cm, _, _ = evaluate_model(efficientnet_model, test_ds)
print(f"EfficientNetB0 Test Accuracy: {efficientnet_report['accuracy']:.4f}")

# 3. Model Comparison & Saving Best
def extract_metrics(report, name):
    return {
        "model": name,
        "accuracy": report["accuracy"],
        "precision_macro": report["macro avg"]["precision"],
        "recall_macro": report["macro avg"]["recall"],
        "f1_macro": report["macro avg"]["f1-score"],
    }

comparison = [
    extract_metrics(baseline_report, "Baseline CNN"),
    extract_metrics(mobilenet_report, "MobileNetV2"),
    extract_metrics(efficientnet_report, "EfficientNetB0")
]

comparison_df = pd.DataFrame(comparison)
comparison_df.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
print("\n--- Model Comparison ---")
print(comparison_df)

# Save the best model
models = {
    "Baseline CNN": baseline_model,
    "MobileNetV2": mobilenet_model,
    "EfficientNetB0": efficientnet_model
}

best_row = comparison_df.sort_values("f1_macro", ascending=False).iloc[0]
best_name = best_row["model"]
print(f"\nBest Model: {best_name} (F1-macro: {best_row['f1_macro']:.4f})")

best_model = models[best_name]
best_model.save(OUTPUT_DIR / "best_model.keras")
print(f"Saved best model {best_name} to outputs/best_model.keras")

# Create a combined loss/accuracy plot for baseline
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history_baseline.history["accuracy"], label="train")
plt.plot(history_baseline.history["val_accuracy"], label="val")
plt.title("Baseline CNN Accuracy")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history_baseline.history["loss"], label="train")
plt.plot(history_baseline.history["val_loss"], label="val")
plt.title("Baseline CNN Loss")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "baseline_training_curves.png")
plt.close()

print("Saved training curves plot to outputs/")
