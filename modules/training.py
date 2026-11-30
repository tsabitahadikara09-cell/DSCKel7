from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from .dataset import CLASS_CODES
from .preprocessing import preprocess_image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "dermacnn_model.keras"

def train_model(df, method="Grayscale", epochs=10, batch_size=16,
                img_size=128, limit_per_class=300, progress_callback=None):
    # Import TensorFlow hanya ketika tombol training ditekan.
    import tensorflow as tf

    work = df[df["path"].astype(bool)].copy()
    work = work[work["label"].isin(CLASS_CODES)]
    if limit_per_class and int(limit_per_class) > 0:
        work = (work.groupby("label", group_keys=False)
                .apply(lambda x: x.sample(min(len(x), int(limit_per_class)), random_state=42))
                .reset_index(drop=True))

    x_values, y_values = [], []
    for _, row in work.iterrows():
        try:
            with Image.open(row["path"]) as im:
                image = im.convert("RGB").resize((int(img_size), int(img_size)))
            if method != "Original":
                image = preprocess_image(image, method)
            arr = np.asarray(image, dtype=np.float32) / 255.0
            x_values.append(arr)
            y_values.append(CLASS_CODES.index(row["label"]))
        except Exception:
            continue

    if not x_values:
        raise ValueError("Tidak ada citra valid untuk training. Periksa folder dataset/images.")
    x = np.asarray(x_values, dtype=np.float32)
    y = np.asarray(y_values, dtype=np.int64)

    counts = np.bincount(y, minlength=3)
    if np.any(counts < 3):
        raise ValueError(f"Minimal 3 gambar per kelas diperlukan. Jumlah MEL/NV/BKL: {counts.tolist()}")

    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(int(img_size), int(img_size), 3)),
        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.35),
        tf.keras.layers.Dense(3, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    ]
    history = model.fit(
        x_train, y_train, validation_data=(x_val, y_val),
        epochs=int(epochs), batch_size=int(batch_size), callbacks=callbacks, verbose=0
    )
    model.save(MODEL_PATH)
    return model, history, (x_val, y_val), CLASS_CODES.copy()
