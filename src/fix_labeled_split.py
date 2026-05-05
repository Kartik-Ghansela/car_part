from pathlib import Path
import random
import shutil

random.seed(42)

BASE_DIR = Path(r"D:\car_part")
DATA_DIR = BASE_DIR / "data"

TRAIN_IMG_DIR = DATA_DIR / "train" / "images"
TRAIN_MASK_DIR = DATA_DIR / "train" / "masks"

VAL_IMG_DIR = DATA_DIR / "val" / "images"
VAL_MASK_DIR = DATA_DIR / "val" / "masks"

VAL_COUNT = 20
SUPPORTED_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]


def find_image_for_stem(stem: str):
    for ext in SUPPORTED_EXTS:
        p = TRAIN_IMG_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def clear_folder(folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    for item in folder.iterdir():
        if item.is_file():
            item.unlink()


def main():
    VAL_IMG_DIR.mkdir(parents=True, exist_ok=True)
    VAL_MASK_DIR.mkdir(parents=True, exist_ok=True)

    # clear old val data
    clear_folder(VAL_IMG_DIR)
    clear_folder(VAL_MASK_DIR)

    labeled_pairs = []

    for mask_path in sorted(TRAIN_MASK_DIR.glob("*.png")):
        stem = mask_path.stem
        img_path = find_image_for_stem(stem)
        if img_path is not None:
            labeled_pairs.append((img_path, mask_path))

    print(f"Found labeled pairs in train: {len(labeled_pairs)}")

    if len(labeled_pairs) < VAL_COUNT:
        raise ValueError(f"Not enough labeled pairs for validation. Found {len(labeled_pairs)}")

    random.shuffle(labeled_pairs)
    val_pairs = labeled_pairs[:VAL_COUNT]

    for img_path, mask_path in val_pairs:
        shutil.move(str(img_path), str(VAL_IMG_DIR / img_path.name))
        shutil.move(str(mask_path), str(VAL_MASK_DIR / mask_path.name))

    print(f"Moved {len(val_pairs)} labeled pairs to validation set.")
    print("Done.")


if __name__ == "__main__":
    main()