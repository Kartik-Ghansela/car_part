# export_tflite_to_new_folder.py

from pathlib import Path
import shutil
from ultralytics import YOLO

# =========================================================
# CHANGE THESE PATHS
# =========================================================
PT_PATH = Path(r"D:\car_part\checkpoints\best.pt")
OUTPUT_DIR = Path(r"D:\car_part\tflite_export")

# Optional export settings
IMG_SIZE = 640          # change if needed
USE_HALF = False        # True for FP16 if supported
USE_INT8 = False        # True only if you have a proper dataset yaml
DATA_YAML = None        # example: r"D:\car_part\data.yaml"


def safe_move(src: Path, dst_folder: Path):
    dst_folder.mkdir(parents=True, exist_ok=True)
    dst = dst_folder / src.name

    if dst.exists():
        if dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)

    shutil.move(str(src), str(dst))
    print(f"Moved: {src}  -->  {dst}")


def collect_related_paths(base_dir: Path, model_stem: str):
    """
    Collect likely export outputs related to the model name.
    Example matches:
      best_float32.tflite
      best_int8.tflite
      best_saved_model/
      best.pb
      best_metadata.yaml
    """
    found = []

    for p in base_dir.glob(f"{model_stem}*"):
        # skip hidden/system-ish items if any
        if p.name.startswith("."):
            continue
        found.append(p)

    return found


def main():
    print("=" * 70)
    print("YOLO PT -> TFLITE EXPORT")
    print("=" * 70)

    if not PT_PATH.exists():
        print(f"Error: model file not found: {PT_PATH}")
        return

    if PT_PATH.is_dir():
        print(f"Error: PT_PATH is a folder, not a file: {PT_PATH}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_parent = PT_PATH.parent
    model_stem = PT_PATH.stem

    print(f"Model path   : {PT_PATH}")
    print(f"Output folder: {OUTPUT_DIR}")
    print(f"Model stem   : {model_stem}")

    # Snapshot existing files before export
    before = {p.resolve() for p in model_parent.glob(f"{model_stem}*")}

    print("\nLoading model...")
    model = YOLO(str(PT_PATH))
    print("Model loaded successfully.")

    print("\nExporting to TFLite...")
    export_kwargs = {
        "format": "tflite",
        "imgsz": IMG_SIZE,
    }

    if USE_HALF:
        export_kwargs["half"] = True

    if USE_INT8:
        if not DATA_YAML:
            print("Error: USE_INT8=True but DATA_YAML is not set.")
            return
        export_kwargs["int8"] = True
        export_kwargs["data"] = str(DATA_YAML)

    exported = model.export(**export_kwargs)
    print(f"Export returned: {exported}")

    # Snapshot after export
    after = {p.resolve() for p in model_parent.glob(f"{model_stem}*")}
    new_paths = after - before

    # Also include returned export path if it exists
    candidate_paths = set()
    for p in new_paths:
        candidate_paths.add(Path(p))

    exported_path = Path(str(exported))
    if exported_path.exists():
        candidate_paths.add(exported_path)

    # Fallback scan if needed
    if not candidate_paths:
        for p in collect_related_paths(model_parent, model_stem):
            candidate_paths.add(p)

    # Remove the original .pt file from move list
    candidate_paths = {
        p for p in candidate_paths
        if p.resolve() != PT_PATH.resolve()
    }

    # Remove output dir if somehow included
    candidate_paths = {
        p for p in candidate_paths
        if p.resolve() != OUTPUT_DIR.resolve()
    }

    if not candidate_paths:
        print("\nNo exported files were found to move.")
        print("Check the console messages above for the exact export location.")
        return

    print("\nMoving exported files to new folder...")
    for p in sorted(candidate_paths, key=lambda x: (x.is_file(), str(x))):
        if p.exists():
            safe_move(p, OUTPUT_DIR)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)
    print(f"All exported files moved to: {OUTPUT_DIR}")

    print("\nYou should now see files like:")
    print("- best_float32.tflite")
    print("- or best_int8.tflite")
    print("- and sometimes related export folders/files")

    print("\nNext test example:")
    print(rf'''
from ultralytics import YOLO
model = YOLO(r"{OUTPUT_DIR}\best_float32.tflite")
results = model(r"D:\car_part\test.jpg")
print(results)
''')


if __name__ == "__main__":
    main()