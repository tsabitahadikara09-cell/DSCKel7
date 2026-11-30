from pathlib import Path
import pandas as pd

from metadata_cleaner import clean_metadata_df, summarize_metadata
from multimodal_lstm import IMAGE_EXTS

# 1. Ganti sesuai nama & lokasi file CSV metadata/ground truth aslimu
raw_path = Path("data/sample_ground_truth.csv")
out_path = Path("data/clean_ground_truth.csv")

# 2. (Opsional) Jika ingin memfilter hanya baris yang gambarnya ada di folder
image_dir: Path | None = None  # contoh: Path("data/manual_uploads") atau Path("data/images")
drop_missing_images: bool = False

if not raw_path.exists():
    raise FileNotFoundError(
        f"File CSV sumber tidak ditemukan di: {raw_path.resolve()}\n"
        "Pastikan file CSV metadata/ground truth sudah diletakkan dan nama filenya sesuai."
    )

raw_df = pd.read_csv(raw_path)
clean_df = clean_metadata_df(raw_df)

if image_dir is not None:
    if not image_dir.exists():
        raise FileNotFoundError(f"Folder gambar tidak ditemukan di: {image_dir.resolve()}")

    available_stems = {
        p.stem.lower()
        for p in image_dir.rglob("*")
        if p.is_file() and p.suffix in IMAGE_EXTS
    }
    img_stems = clean_df["image"].astype(str).str.strip().apply(lambda x: Path(x).stem.lower())
    has_img = img_stems.isin(available_stems)

    print(f"Gambar ditemukan   : {int(has_img.sum())}")
    print(f"Gambar tidak ada    : {int((~has_img).sum())}")

    if drop_missing_images:
        clean_df = clean_df.loc[has_img].reset_index(drop=True)

info = summarize_metadata(clean_df)

print("Total baris bersih :", info["total_rows"])
print("Missing age/sex/site:", info["missing_age"], info["missing_sex"], info["missing_site"])
print("Distribusi split   :", info["split_counts"])
print("Distribusi diagnosis:", info["diagnosis_counts"])

out_path.parent.mkdir(parents=True, exist_ok=True)
clean_df.to_csv(out_path, index=False)
print(f"Tersimpan di: {out_path}")
