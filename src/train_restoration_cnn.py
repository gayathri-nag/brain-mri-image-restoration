
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. PROJECT PATHS
ROOT = Path(__file__).resolve().parents[1]

TRAIN_CSV = ROOT / "results/restoration_dataset/train_pairs.csv"
VAL_CSV = ROOT / "results/restoration_dataset/validation_pairs.csv"

OUTPUT_DIR = ROOT / "results/restoration_model"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 10

tf.keras.utils.set_random_seed(42)
random.seed(42)
np.random.seed(42)


# 2. LOAD CSV FILES
train_df = pd.read_csv(TRAIN_CSV)
val_df = pd.read_csv(VAL_CSV)

print("Training pairs:", len(train_df))
print("Validation pairs:", len(val_df))


# 3. LOAD MRI IMAGE
def load_image(image_path):

    image_path = str(image_path).replace("\\", "/")
    full_path = ROOT / image_path

    if not full_path.exists():
        raise FileNotFoundError(f"Image not found: {full_path}")

    image = cv2.imread(str(full_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Unable to read image: {full_path}")

    if image.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Unexpected image size: {image.shape}")

    image = image.astype(np.float32) / 255.0

    return np.expand_dims(image, axis=-1)


# 4. BATCH-WISE IMAGE GENERATOR
def image_generator(dataframe, shuffle=False):

    indices = np.arange(len(dataframe))

    if shuffle:
        np.random.shuffle(indices)

    for index in indices:

        row = dataframe.iloc[index]

        lq_image = load_image(row["LQ_Image"])
        hq_image = load_image(row["HQ_Image"])

        yield lq_image, hq_image


# 5. CREATE TENSORFLOW DATASETS
output_signature = (
    tf.TensorSpec(
        shape=(128, 128, 1),
        dtype=tf.float32
    ),
    tf.TensorSpec(
        shape=(128, 128, 1),
        dtype=tf.float32
    )
)

train_dataset = tf.data.Dataset.from_generator(
    lambda: image_generator(train_df, shuffle=True),
    output_signature=output_signature
)

val_dataset = tf.data.Dataset.from_generator(
    lambda: image_generator(val_df),
    output_signature=output_signature
)

train_dataset = train_dataset.batch(BATCH_SIZE).prefetch(1)
val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(1)


# 6. BUILD CNN MODEL
model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(128, 128, 1)),

    tf.keras.layers.Conv2D(
        32, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.Conv2D(
        32, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.Conv2D(
        16, (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.Conv2D(
        1, (3, 3),
        padding="same",
        activation="sigmoid"
    )
])

model.summary()


# 7. PSNR METRIC
def psnr_metric(y_true, y_pred):

    return tf.reduce_mean(
        tf.image.psnr(y_true, y_pred, max_val=1.0)
    )


# 8. COMPILE MODEL
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mean_squared_error",
    metrics=["mae", psnr_metric]
)


# 9. CALLBACKS
checkpoint_path = OUTPUT_DIR / "best_mri_restoration.keras"

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(checkpoint_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
        verbose=1
    )
]


# 10. TRAIN CNN
print("\nCNN TRAINING STARTED\n")

history = model.fit(
    train_dataset,
    validation_data=val_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)


# 11. SAVE MODEL
final_model_path = OUTPUT_DIR / "mri_restoration_cnn.keras"

model.save(final_model_path)

pd.DataFrame(history.history).to_csv(
    OUTPUT_DIR / "training_history.csv",
    index=False
)


# 12. TRAINING GRAPH
plt.figure(figsize=(8, 5))

plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("CNN Training and Validation Loss")

plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "training_loss.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# 13. COMPLETION
print("\nCNN TRAINING COMPLETED!")
print("Best model:", checkpoint_path)
print("Final model:", final_model_path)
print("Training history:", OUTPUT_DIR / "training_history.csv")
print("Training graph:", OUTPUT_DIR / "training_loss.png")
