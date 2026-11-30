from pathlib import Path
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASS_CODES = ["MEL", "NV", "BKL"]
CLASS_NAMES = {
    "MEL": "Melanoma",
    "NV": "Melanocytic Nevus",
    "BKL": "Benign Keratosis",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def find_image_dir():
    candidates = [
        PROJECT_ROOT / "dataset" / "images",
        PROJECT_ROOT / "dataset",
        PROJECT_ROOT / "images",
        PROJECT_ROOT / "ISIC2018_Task3_Training_Input",
        PROJECT_ROOT / "Training_Input",
    ]
    for folder in candidates:
        if folder.exists() and any(
            p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            for p in folder.rglob("*")
        ):
            return folder
    return candidates[0]

def find_ground_truth_csv():
    preferred = [
        PROJECT_ROOT / "ISIC2018_Task3_Training_GroundTruth.csv",
        PROJECT_ROOT / "ISIC2018_Task3_Validation_GroundTruth.csv",
        PROJECT_ROOT / "dataset" / "metadata.csv",
    ]
    for path in preferred:
        if path.exists():
            return path
    for path in PROJECT_ROOT.rglob("*.csv"):
        try:
            cols = set(pd.read_csv(path, nrows=2).columns)
            if {"MEL", "NV", "BKL"}.issubset(cols):
                return path
        except Exception:
            pass
    return None

IMAGE_DIR = find_image_dir()
CSV_PATH = find_ground_truth_csv()

def _find_id_column(columns):
    for name in ("image", "image_id", "image_name", "filename", "file_name"):
        if name in columns:
            return name
    return None

def load_dataset_index(image_dir=None, csv_path=None):
    image_dir = Path(image_dir) if image_dir else find_image_dir()
    csv_path = Path(csv_path) if csv_path else find_ground_truth_csv()

    if csv_path is None or not csv_path.exists():
        return pd.DataFrame(columns=["image_id", "label", "class_name", "path"]), \
            "CSV Ground Truth tidak ditemukan. Letakkan CSV ISIC Task 3 di root repository."

    labels = pd.read_csv(csv_path)
    id_col = _find_id_column(labels.columns)
    if id_col is None:
        return pd.DataFrame(columns=["image_id", "label", "class_name", "path"]), \
            f"Kolom ID gambar tidak ditemukan. Kolom CSV: {list(labels.columns)}"

    missing = [c for c in CLASS_CODES if c not in labels.columns]
    if missing:
        return pd.DataFrame(columns=["image_id", "label", "class_name", "path"]), \
            f"Kolom kelas tidak lengkap: {missing}. Pastikan memakai ISIC 2018 Task 3 GroundTruth."

    image_map = {}
    if image_dir.exists():
        for p in image_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
                image_map[p.stem] = str(p)

    rows = []
    for _, row in labels.iterrows():
        image_id = str(row[id_col]).strip()
        active = []
        for code in CLASS_CODES:
            try:
                if float(row[code]) == 1.0:
                    active.append(code)
            except (TypeError, ValueError):
                continue
        # Dataset proyek ini hanya memakai tiga kelas: MEL, NV, BKL.
        if len(active) != 1:
            continue
        code = active[0]
        rows.append({
            "image_id": image_id,
            "label": code,
            "class_name": CLASS_NAMES[code],
            "path": image_map.get(image_id, ""),
        })

    df = pd.DataFrame(rows, columns=["image_id", "label", "class_name", "path"])
    if df.empty:
        return df, "Tidak ada baris berlabel MEL/NV/BKL yang ditemukan di CSV."
    valid_count = int(df["path"].astype(bool).sum())
    if valid_count == 0:
        return df, (
            f"CSV terbaca ({len(df)} metadata berlabel), tetapi tidak ada file gambar ditemukan. "
            f"Folder yang diperiksa: {image_dir}. Upload file JPG/PNG ISIC ke folder dataset/images."
        )
    df = df[df["path"].astype(bool)].reset_index(drop=True)
    return df, None

def class_summary(df):
    if df is None or df.empty:
        return {c: 0 for c in CLASS_CODES}
    counts = df["label"].value_counts()
    return {c: int(counts.get(c, 0)) for c in CLASS_CODES}

def sample_image(df, label):
    if df is None or df.empty:
        return None, None
    subset = df[(df["label"] == label) & (df["path"].astype(bool))]
    if subset.empty:
        return None, None
    row = subset.iloc[0]
    try:
        with Image.open(row["path"]) as im:
            return im.convert("RGB"), row["image_id"]
    except Exception:
        return None, None
