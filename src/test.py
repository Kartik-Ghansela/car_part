# test_pt_file_fixed.py

from pathlib import Path

# =========================
# CHANGE THESE PATHS
# =========================
PT_PATH = Path(r"D:\car_part\checkpoints\best.pt")
IMAGE_PATH = Path(r"D:\car_part\test.jpg")   # optional; leave as-is if you do not want prediction


def print_header(title: str):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def check_file(path: Path) -> bool:
    print_header("FILE CHECK")
    print("Path:", path)

    if not path.exists():
        print("Error: file not found.")
        return False

    if path.is_dir():
        print("Error: this path is a folder, not a single .pt file.")
        print("Use the original best.pt file, not the extracted folder.")
        return False

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"File size: {size_mb:.2f} MB")
    return True


def try_ultralytics_loader(pt_path: Path, image_path: Path | None = None) -> bool:
    print_header("TRYING ULTRALYTICS YOLO LOADER")

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError:
        print("Missing package: ultralytics")
        print("Install it with:")
        print(r"python -m pip install -U ultralytics")
        return False

    try:
        model = YOLO(str(pt_path))
        print("Success: model loaded with Ultralytics.")
        print("Model type:", type(model))

        # Print a little info safely
        try:
            print("Task:", getattr(model, "task", "unknown"))
        except Exception:
            pass

        try:
            names = getattr(model.model, "names", None)
            if names is not None:
                print("Class names:", names)
        except Exception:
            pass

        # Optional prediction test
        if image_path and image_path.exists() and image_path.is_file():
            print("\nRunning a test prediction on:", image_path)
            results = model(str(image_path))
            print("Prediction success.")
            print("Number of result objects:", len(results))

            if len(results) > 0:
                r = results[0]

                # detection boxes
                try:
                    if r.boxes is not None:
                        print("Detections:", len(r.boxes))
                except Exception:
                    pass

                # segmentation masks
                try:
                    if r.masks is not None:
                        print("Masks present:", True)
                except Exception:
                    pass
        else:
            print("\nPrediction skipped: IMAGE_PATH does not exist.")

        return True

    except Exception as e:
        print("Ultralytics load failed.")
        print("Error:", e)
        return False


def try_generic_torch_load(pt_path: Path) -> bool:
    print_header("TRYING GENERIC TORCH LOAD")

    try:
        import torch
    except ModuleNotFoundError:
        print("Missing package: torch")
        print("Install it with:")
        print(r"python -m pip install torch torchvision")
        return False

    try:
        # Only use weights_only=False for trusted checkpoints.
        obj = torch.load(str(pt_path), map_location="cpu", weights_only=False)
        print("Success: file loaded with torch.load()")
        print("Loaded object type:", type(obj))

        if isinstance(obj, dict):
            print("\nTop-level keys:")
            for k in obj.keys():
                print(" -", k)

        return True

    except Exception as e:
        print("torch.load() failed.")
        print("Error:", e)
        return False


def main():
    if not check_file(PT_PATH):
        return

    # First try Ultralytics, because your earlier error mentioned missing ultralytics
    ok = try_ultralytics_loader(PT_PATH, IMAGE_PATH)

    if ok:
        print_header("FINAL RESULT")
        print("This .pt file looks like an Ultralytics YOLO checkpoint and loaded correctly.")
        return

    # Fallback: try generic torch.load for non-YOLO checkpoints
    ok = try_generic_torch_load(PT_PATH)

    print_header("FINAL RESULT")
    if ok:
        print("The file is loadable as a generic PyTorch checkpoint.")
        print("It may not be an Ultralytics model.")
    else:
        print("The file could not be loaded with Ultralytics or generic torch.load().")
        print("That usually suggests one of these:")
        print("1. the checkpoint is incomplete/corrupted")
        print("2. it depends on another missing package")
        print("3. it was renamed incorrectly and is not actually a valid .pt checkpoint")


if __name__ == "__main__":
    main()