from pathlib import Path
from typing import Callable, Optional
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from preprocessing import ImagePreprocessConfig, preprocess_lesion_image

CLASS_ORDER = ["MEL", "NV", "BCC"]
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")
SITE_OPTIONS = [
    "Head/Neck",
    "Anterior torso",
    "Posterior torso",
    "Lateral torso",
    "Upper extremity",
    "Lower extremity",
    "Palms/Soles",
    "Oral/Genital",
    "Other",
]


def prepare_ground_truth_df(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Standarisasi kolom CSV ground truth agar konsisten:
    - image: nama file atau image_id (tanpa ekstensi otomatis ditangani)
    - diagnosis: label kelas dalam CLASS_ORDER (MEL, NV, BCC)
    - split: Train / Validation / Test (dibuat otomatis jika belum ada)
    """
    out = df.copy()

    col_renames = {}
    if "image" not in out.columns:
        for cand in ["image_id", "filename", "file_name", "img_id", "isic_id"]:
            if cand in out.columns:
                col_renames[cand] = "image"
                break

    if "diagnosis" not in out.columns:
        for cand in ["label", "true_label", "target", "dx", "class"]:
            if cand in out.columns:
                col_renames[cand] = "diagnosis"
                break

    if col_renames:
        out = out.rename(columns=col_renames)

    if "image" not in out.columns or "diagnosis" not in out.columns:
        raise ValueError(
            "CSV ground truth wajib memiliki kolom gambar (image/image_id/filename) "
            "dan label (diagnosis/label/true_label/dx)."
        )

    out["image"] = out["image"].astype(str).str.strip()
    out["diagnosis"] = out["diagnosis"].astype(str).str.strip().str.upper()

    valid_mask = out["diagnosis"].isin(CLASS_ORDER)
    if not valid_mask.all():
        invalid_vals = sorted(out.loc[~valid_mask, "diagnosis"].unique().tolist())
        raise ValueError(
            f"Ditemukan label tidak valid di CSV ground truth: {invalid_vals}. "
            f"Label yang didukung: {CLASS_ORDER}"
        )

    out = out[valid_mask].reset_index(drop=True)

    if "split" in out.columns:
        split_map = {
            "train": "Train",
            "training": "Train",
            "val": "Validation",
            "valid": "Validation",
            "validation": "Validation",
            "test": "Test",
            "testing": "Test",
        }
        out["split"] = (
            out["split"].astype(str).str.strip().str.lower().map(split_map).fillna(out["split"])
        )
    else:
        rng = np.random.default_rng(seed)
        splits = pd.Series("Test", index=out.index, dtype="object")
        for cls_name in CLASS_ORDER:
            idx = out.index[out["diagnosis"] == cls_name].to_numpy()
            perm = rng.permutation(idx)
            n = len(perm)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)
            splits.loc[perm[:n_train]] = "Train"
            splits.loc[perm[n_train : n_train + n_val]] = "Validation"
            splits.loc[perm[n_train + n_val :]] = "Test"
        out["split"] = splits

    return out


def build_image_index(image_dir: str | Path) -> dict[str, Path]:
    """
    Bangun indeks path gambar sekali saja di awal agar tidak memanggil rglob
    berulang-ulang untuk 10.000 gambar.
    """
    base = Path(image_dir)
    index: dict[str, Path] = {}
    if not base.exists():
        return index

    for p in base.rglob("*"):
        if p.is_file() and p.suffix in IMAGE_EXTS:
            index.setdefault(p.stem, p)
            index.setdefault(p.name, p)
    return index


def resolve_image_path(
    image_id: str,
    image_dir: str | Path,
    image_index: Optional[dict[str, Path]] = None,
) -> Optional[Path]:
    """Cari path gambar secara cepat menggunakan image_index bila tersedia."""
    token = str(image_id).strip()
    if not token:
        return None

    if image_index is not None:
        if token in image_index:
            return image_index[token]
        stem_token = Path(token).stem
        if stem_token in image_index:
            return image_index[stem_token]

    base = Path(image_dir)
    direct = base / token
    if direct.is_file():
        return direct

    stem_token = Path(token).stem
    for ext in IMAGE_EXTS:
        p = base / f"{stem_token}{ext}"
        if p.is_file():
            return p

    if base.exists():
        for ext in IMAGE_EXTS:
            matches = list(base.rglob(f"{stem_token}{ext}"))
            if matches:
                return matches[0]
    return None


class MetadataPreprocessor:
    """Fit hanya pada data Train agar tidak terjadi data leakage."""

    def __init__(self):
        self.age_median: float = 50.0
        self.age_mean: float = 50.0
        self.age_std: float = 20.0
        self.sex_categories: list[str] = ["Female", "Male"]
        self.site_categories: list[str] = SITE_OPTIONS

    def fit(self, train_df: pd.DataFrame) -> "MetadataPreprocessor":
        if "age" in train_df.columns:
            ages = pd.to_numeric(train_df["age"], errors="coerce")
            if ages.notna().any():
                self.age_median = float(ages.median())
                clean_ages = ages.fillna(self.age_median)
                self.age_mean = float(clean_ages.mean())
                std_val = float(clean_ages.std())
                self.age_std = std_val if std_val > 1e-6 else 1.0
        return self

    def transform_row(
        self,
        row: pd.Series,
        missing_rate: int = 0,
        rng: Optional[np.random.Generator] = None,
    ) -> torch.Tensor:
        if rng is None:
            rng = np.random.default_rng(42)

        raw_age = pd.to_numeric(row.get("age", np.nan), errors="coerce")
        age_missing = pd.isna(raw_age)
        age_val = self.age_median if age_missing else float(raw_age)

        raw_sex = row.get("sex", None)
        sex_missing = (
            pd.isna(raw_sex)
            or str(raw_sex).strip() == ""
            or str(raw_sex).strip().lower() == "nan"
        )
        sex_str = "" if sex_missing else str(raw_sex).strip()

        raw_site = row.get("site", None)
        site_missing = (
            pd.isna(raw_site)
            or str(raw_site).strip() == ""
            or str(raw_site).strip().lower() == "nan"
        )
        site_str = "" if site_missing else str(raw_site).strip()

        drop_meta = (missing_rate >= 100) or (
            missing_rate > 0 and rng.random() < (missing_rate / 100.0)
        )
        if drop_meta:
            age_val = self.age_median
            age_missing = True
            sex_str = ""
            sex_missing = True
            site_str = ""
            site_missing = True

        age_norm = (age_val - self.age_mean) / self.age_std
        sex_vec = [
            1.0 if (not sex_missing and sex_str.lower() == c.lower()) else 0.0
            for c in self.sex_categories
        ]
        site_vec = [
            1.0 if (not site_missing and site_str.lower() == c.lower()) else 0.0
            for c in self.site_categories
        ]
        mask_vec = [
            1.0 if age_missing else 0.0,
            1.0 if sex_missing else 0.0,
            1.0 if site_missing else 0.0,
        ]

        feat = np.array([age_norm] + sex_vec + site_vec + mask_vec, dtype=np.float32)
        return torch.tensor(feat, dtype=torch.float32)


class HybridCNNBiLSTMModel(nn.Module):
    """Hybrid EfficientNet-B0 + BiLSTM + Metadata MLP untuk klasifikasi MEL/NV/BCC."""

    def __init__(
        self,
        meta_dim: int,
        num_classes: int = 3,
        lstm_hidden: int = 128,
        pretrained: bool = True,
    ):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        self.features = backbone.features
        self.proj = nn.Conv2d(1280, 128, kernel_size=1)

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        img_out_dim = lstm_hidden * 2

        self.meta_mlp = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 64),
            nn.ReLU(),
        )

        self.classifier = nn.Sequential(
            nn.Linear(img_out_dim + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_img: torch.Tensor, x_meta: torch.Tensor) -> torch.Tensor:
        fmap = self.proj(self.features(x_img))
        seq = fmap.flatten(2).transpose(1, 2)
        lstm_out, _ = self.lstm(seq)
        img_feat = lstm_out[:, -1, :]

        meta_feat = self.meta_mlp(x_meta)
        fused = torch.cat([img_feat, meta_feat], dim=1)
        return self.classifier(fused)


class MultimodalLesionDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        image_dir: str | Path,
        preprocessor: MetadataPreprocessor,
        train: bool = False,
        missing_rate: int = 0,
        seed: int = 42,
        image_index: Optional[dict[str, Path]] = None,
        preprocess_cfg: Optional[ImagePreprocessConfig] = None,
    ):
        self.frame = frame.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.preprocessor = preprocessor
        self.train = train
        self.missing_rate = missing_rate
        self.rng = np.random.default_rng(seed)
        self.image_index = (
            image_index if image_index is not None else build_image_index(self.image_dir)
        )
        self.preprocess_cfg = preprocess_cfg

        self.img_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip() if train else transforms.Lambda(lambda x: x),
            transforms.RandomVerticalFlip() if train else transforms.Lambda(lambda x: x),
            transforms.RandomRotation(15) if train else transforms.Lambda(lambda x: x),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08)
            if train
            else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int):
        row = self.frame.iloc[idx]
        img_id = str(row["image"]).strip()
        img_path = resolve_image_path(img_id, self.image_dir, self.image_index)
        if img_path is None:
            raise FileNotFoundError(f"Gambar tidak ditemukan: {img_id}")

        with Image.open(img_path) as raw_img:
            img = raw_img.convert("RGB")

        if self.preprocess_cfg is not None:
            img, _ = preprocess_lesion_image(img, self.preprocess_cfg)

        x_img = self.img_transform(img)
        x_meta = self.preprocessor.transform_row(
            row, missing_rate=self.missing_rate, rng=self.rng
        )
        label_str = str(row["diagnosis"]).strip().upper()
        if label_str not in CLASS_ORDER:
            raise ValueError(f"Label diagnosis tidak dikenal: {label_str}")
        y = CLASS_ORDER.index(label_str)
        return x_img, x_meta, y


def save_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    preprocessor: MetadataPreprocessor,
    meta_dim: int,
):
    """Simpan bobot model + preprocessor agar bisa dipakai ulang tanpa training ulang."""
    path = Path(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "class_order": CLASS_ORDER,
        "meta_dim": meta_dim,
        "model_state_dict": model.state_dict(),
        "preprocessor_state": {
            "age_median": preprocessor.age_median,
            "age_mean": preprocessor.age_mean,
            "age_std": preprocessor.age_std,
            "sex_categories": preprocessor.sex_categories,
            "site_categories": preprocessor.site_categories,
        },
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    checkpoint_path: str | Path,
    device: Optional[torch.device] = None,
    pretrained: bool = False,
):
    """Muat model dan MetadataPreprocessor dari checkpoint."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    payload = torch.load(Path(checkpoint_path), map_location=device)
    meta_dim = int(payload["meta_dim"])
    num_classes = len(payload.get("class_order", CLASS_ORDER))

    model = HybridCNNBiLSTMModel(
        meta_dim=meta_dim,
        num_classes=num_classes,
        pretrained=pretrained,
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()

    prep = MetadataPreprocessor()
    prep_state = payload.get("preprocessor_state", {})
    prep.age_median = float(prep_state.get("age_median", prep.age_median))
    prep.age_mean = float(prep_state.get("age_mean", prep.age_mean))
    prep.age_std = float(prep_state.get("age_std", prep.age_std))