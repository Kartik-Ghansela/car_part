from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.segmentation import deeplabv3_resnet50

# =========================
# CONFIG
# =========================
PROJECT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "best_model.pth"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NUM_CLASSES = 10
IMAGE_SIZE = (512, 512)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_MAP = {
    0: "background",
    1: "front_door",
    2: "rear_door",
    3: "hood",
    4: "roof",
    5: "front_bumper",
    6: "rear_bumper",
    7: "front_fender",
    8: "rear_quarter_panel",
    9: "wheel",
}

NAME_TO_ID = {v: k for k, v in CLASS_MAP.items()}


def create_model(num_classes: int):
    # No pretrained download needed for inference architecture
    model = deeplabv3_resnet50(
        weights=None,
        weights_backbone=None,
        aux_loss=True
    )

    # main classifier -> 10 classes
    model.classifier[4] = nn.Conv2d(256, num_classes, kernel_size=1)

    # leave aux head as-is; we will ignore mismatched aux checkpoint weights
    return model


def clean_state_dict_for_inference(state_dict):
    """
    Remove aux_classifier keys and any mismatched classifier keys if needed.
    This lets us load older checkpoints where aux head had 21 classes.
    """
    cleaned = {}

    for k, v in state_dict.items():
        # Drop aux classifier entirely
        if k.startswith("aux_classifier."):
            continue
        cleaned[k] = v

    return cleaned


def load_model():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    model = create_model(NUM_CLASSES)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    checkpoint = clean_state_dict_for_inference(checkpoint)

    missing, unexpected = model.load_state_dict(checkpoint, strict=False)

    print("Checkpoint loaded.")
    if missing:
        print("Missing keys:")
        for k in missing:
            print(f"  {k}")
    if unexpected:
        print("Unexpected keys:")
        for k in unexpected:
            print(f"  {k}")

    model.to(DEVICE)
    model.eval()
    return model


def preprocess_image(image_bgr):
    original_h, original_w = image_bgr.shape[:2]

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR)

    tensor = resized.astype(np.float32) / 255.0
    tensor = torch.from_numpy(tensor).permute(2, 0, 1).unsqueeze(0).to(DEVICE)

    return tensor, (original_w, original_h)


@torch.no_grad()
def predict_mask(model, image_bgr):
    tensor, (original_w, original_h) = preprocess_image(image_bgr)
    output = model(tensor)["out"]
    pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    pred_resized = cv2.resize(
        pred,
        (original_w, original_h),
        interpolation=cv2.INTER_NEAREST
    )
    return pred_resized


def overlay_selected_part(image_bgr, pred_mask, part_name, alpha=0.45):
    if part_name not in NAME_TO_ID:
        raise ValueError(f"Invalid part name: {part_name}")

    part_id = NAME_TO_ID[part_name]
    selected = (pred_mask == part_id).astype(np.uint8)

    output = image_bgr.copy()

    green = np.zeros_like(output)
    green[:, :, 1] = 255

    blended = cv2.addWeighted(output, 1 - alpha, green, alpha, 0)
    output[selected == 1] = blended[selected == 1]

    contours, _ = cv2.findContours(
        (selected * 255).astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(output, contours, -1, (0, 255, 0), 2)

    return output


def colorize_mask(pred_mask):
    colors = {
        0: (0, 0, 0),
        1: (255, 0, 0),
        2: (0, 255, 0),
        3: (0, 0, 255),
        4: (255, 255, 0),
        5: (255, 0, 255),
        6: (0, 255, 255),
        7: (128, 0, 255),
        8: (255, 128, 0),
        9: (0, 128, 255),
    }

    h, w = pred_mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, color in colors.items():
        color_mask[pred_mask == class_id] = color

    return color_mask


def save_all_parts_preview(image_bgr, pred_mask, image_name):
    found_any = False

    for part_id, part_name in CLASS_MAP.items():
        if part_id == 0:
            continue

        if np.any(pred_mask == part_id):
            found_any = True
            highlighted = overlay_selected_part(image_bgr, pred_mask, part_name)
            out_path = OUTPUT_DIR / f"{image_name}_{part_name}.png"
            cv2.imwrite(str(out_path), highlighted)
            print(f"Saved: {out_path}")

    if not found_any:
        print("No foreground parts predicted in this image.")


def main():
    print(f"Using device: {DEVICE}")
    model = load_model()

    image_path = input("Enter image path: ").strip().strip('"')
    part_name = input(
        "Enter part name "
        "(front_door, rear_door, hood, roof, front_bumper, rear_bumper, "
        "front_fender, rear_quarter_panel, wheel) or 'all': "
    ).strip()

    image_path = Path(image_path)
    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        print(f"Failed to read image: {image_path}")
        return

    pred_mask = predict_mask(model, image_bgr)

    # save raw grayscale class-id mask
    raw_mask_path = OUTPUT_DIR / f"{image_path.stem}_pred_mask.png"
    cv2.imwrite(str(raw_mask_path), pred_mask)
    print(f"Saved raw mask: {raw_mask_path}")

    # save colored mask for easier viewing
    color_mask = colorize_mask(pred_mask)
    color_mask_path = OUTPUT_DIR / f"{image_path.stem}_pred_mask_color.png"
    cv2.imwrite(str(color_mask_path), color_mask)
    print(f"Saved color mask: {color_mask_path}")

    if part_name == "all":
        save_all_parts_preview(image_bgr, pred_mask, image_path.stem)
    else:
        result = overlay_selected_part(image_bgr, pred_mask, part_name)
        out_path = OUTPUT_DIR / f"{image_path.stem}_{part_name}.png"
        cv2.imwrite(str(out_path), result)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()