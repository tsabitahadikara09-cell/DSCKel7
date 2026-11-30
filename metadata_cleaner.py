from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

from multimodal_lstm import SITE_OPTIONS, prepare_ground_truth_df

SEX_MAPPING = {
    "female": "Female",
    "f": "Female",
    "woman": "Female",
    "perempuan": "Female",
    "male": "Male",
    "m": "Male",
    "man": "Male",
    "laki-laki": "Male",
    "laki": "Male",
}

SITE_MAPPING = {
    "head/neck": "Head/Neck",
    "head": "Head/Neck",
    "neck": "Head/Neck",
    "anterior torso": "Anterior torso",
    "front torso": "Anterior torso",
    "chest": "Anterior torso",
    "abdomen": "Anterior torso",
    "posterior torso": "Posterior torso",
    "back": "Posterior torso",
    "lateral torso": "Lateral torso",
    "torso": "Anterior torso",
    "upper extremity": "Upper extremity",
    "arm": "Upper extremity",
    "arms": "Upper extremity",
    "hand": "Upper extremity",
    "lower extremity": "Lower extremity",
    "leg": "Lower extremity",
    "legs": "Lower extremity",
    "foot": "Lower extremity",
    "palms/soles": "Palms/Soles",
    "palm": "Palms/Soles",
    "palms": "Palms/Soles",
    "sole": "Palms/Soles",
    "soles": "Palms/Soles",
    "oral/genital": "Oral/Genital",
    "oral": "Oral/Genital",
    "genital": "Oral/Genital",
    "other": "Other",
    "unknown": np.nan,
    "nan": np.nan,
    "none": np.nan,
    "": np.nan,
}


def clean_metadata_df(
    df: pd.DataFrame,
    min_valid_age: float = 0.0,
    max_valid_age: float = 115.0,
    drop_duplicate_images: bool = True,
) -> pd.DataFrame:
    """
    Membersihkan dan menyeragamkan kolom metadata (age, sex, site)
    serta menstandarkan format ground truth (image, diagnosis, split).
    Catatan: imputasi nilai kosong age/sex/site tetap dilakukan oleh
    MetadataPreprocessor.transform_row() menggunakan statistik Train agar bebas leakage.
    """
    out = df.copy()

    # 1. Standarkan alias kolom metadata umum
    rename_map = {}
    if "age" not in out.columns:
        for cand in ["age_approx", "patient_age", "umur"]:
            if cand in out.columns:
                rename_map[cand] = "age"
                break

    if "sex" not in out.columns:
        for cand in ["gender", "jenis_kelamin", "jk"]:
            if cand in out.columns:
                rename_map[cand] = "sex"
                break

    if "site" not in out.columns:
        for cand in [
            "anatom_site_general_challenge",
            "anatom_site_general",
            "localization",
            "lesion_location",
            "location",
            "lokasi",
        ]:
            if cand in out.columns:
                rename_map[cand] = "site"
                break

    if rename_map:
        out = out.rename(columns=rename_map)

    # 2. Bersihkan kolom age (ubah ke numerik & buang nilai tidak masuk akal)
    if "age" in out.columns:
        ages = pd.to_numeric(out["age"], errors="coerce")
        invalid_age = (ages < min_valid_age) | (ages > max_valid_age)
        ages = ages.mask(invalid_age, np.nan)
        out["age"] = ages
    else:
        out["age"] = np.nan

    # 3. Bersihkan kolom sex -> Female / Male / NaN
    if "sex" in out.columns:
        sex_clean = (
            out["sex"]
            .astype(str)
            .str.strip()
            .str.lower()
            .replace({"": np.nan, "nan": np.nan, "none": np.nan, "unknown": np.nan, "na": np.nan})
        )
        out["sex"] = sex_clean.map(SEX_MAPPING).where(sex_clean.notna(), np.nan)
    else:
        out["sex"] = np.nan

    # 4. Bersihkan kolom site -> anggota SITE_OPTIONS / NaN
    if "site" in out.columns:
        site_norm = (
            out["site"]
            .astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"\s+", " ", regex=True)
        )
        mapped_site = site_norm.map(SITE_MAPPING)

        # Jika belum ter-map, cek apakah cocok case-insensitive dengan SITE_OPTIONS
        site_lower_to_canonical = {s.lower(): s for s in SITE_OPTIONS}
        fallback_site = site_norm.map(site_lower_to_canonical)
        out["site"] = mapped_site.combine_first(fallback_site)
    else:
        out["site"] = np.nan

    # 5. Standarkan kolom image, diagnosis, dan split
    out = prepare_ground_truth_df(out)

    # 6. Tangani duplikat nama/ID gambar bila diminta
    if drop_duplicate_images:
        img_key = out["image"].astype(str).str.strip().apply(lambda x: Path(x).stem.lower())
        out = out.loc[~img_key.duplicated(keep="first")].reset_index(drop=True)

    return out


def summarize_metadata(df: pd.DataFrame) -> dict:
    """Ringkasan cepat kualitas metadata untuk audit sebelum training/evaluasi."""
    total = len(df)
    summary = {
        "total_rows": total,
        "missing_age": int(df["age"].isna().sum()) if "age" in df.columns else total,
        "missing_sex": int(df["sex"].isna().sum()) if "sex" in df.columns else total,
        "missing_site": int(df["site"].isna().sum()) if "site" in df.columns else total,
        "diagnosis_counts": df["diagnosis"].value_counts(dropna=False).to_dict() if "diagnosis" in df.columns else {},
        "split_counts": df["split"].value_counts(dropna=False).to_dict() if "split" in df.columns else {},
        "sex_counts": df["sex"].value_counts(dropna=False).to_dict() if "sex" in df.columns else {},
        "site_counts": df["site"].value_counts(dropna=False).to_dict() if "site" in df.columns else {},
    }
    return summary