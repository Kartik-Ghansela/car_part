from pathlib import Path
import cv2
import numpy as np

# =========================
# CONFIG
# =========================
BASE_DIR = Path(r"D:\car_part")
IMAGE_DIR = BASE_DIR / "data" / "train" / "images"
MASK_DIR = BASE_DIR / "data" / "train" / "masks"

WINDOW_NAME = "Polygon Annotator"

# Display scale for image rendering
DISPLAY_SCALE = 2.5

# Max visible window size
MAX_WINDOW_W = 1400
MAX_WINDOW_H = 900

# Label mapping
CLASSES = {
    ord("1"): ("front_door", 1),
    ord("2"): ("rear_door", 2),
    ord("3"): ("hood", 3),
    ord("4"): ("roof", 4),
    ord("5"): ("front_bumper", 5),
    ord("6"): ("rear_bumper", 6),
    ord("7"): ("front_fender", 7),
    ord("8"): ("rear_quarter_panel", 8),
    ord("9"): ("wheel", 9),
}

SUPPORTED_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")

MASK_DIR.mkdir(parents=True, exist_ok=True)


class PolygonAnnotator:
    def __init__(self, image_path: Path):
        self.image_path = image_path
        self.image_name = image_path.stem

        self.original = cv2.imread(str(image_path))
        if self.original is None:
            raise ValueError(f"Could not read image: {image_path}")

        self.original_h, self.original_w = self.original.shape[:2]

        # Scaled display image
        self.display_image = cv2.resize(
            self.original,
            None,
            fx=DISPLAY_SCALE,
            fy=DISPLAY_SCALE,
            interpolation=cv2.INTER_LINEAR,
        )
        self.display_h, self.display_w = self.display_image.shape[:2]

        # Window size that OpenCV will actually use
        self.window_w = min(self.display_w, MAX_WINDOW_W)
        self.window_h = min(self.display_h, MAX_WINDOW_H)

        # Existing saved mask or blank mask
        self.mask_path = MASK_DIR / f"{self.image_name}.png"
        if self.mask_path.exists():
            existing_mask = cv2.imread(str(self.mask_path), cv2.IMREAD_GRAYSCALE)
            if existing_mask is not None:
                self.final_mask = existing_mask
            else:
                self.final_mask = np.zeros((self.original_h, self.original_w), dtype=np.uint8)
        else:
            self.final_mask = np.zeros((self.original_h, self.original_w), dtype=np.uint8)

        self.points = []
        self.preview_closed = False

    def display_to_original(self, x: int, y: int):
        ox = int(round(x / DISPLAY_SCALE))
        oy = int(round(y / DISPLAY_SCALE))
        ox = max(0, min(self.original_w - 1, ox))
        oy = max(0, min(self.original_h - 1, oy))
        return ox, oy

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            self.preview_closed = False
            self.show()

    def get_canvas(self):
        canvas = self.display_image.copy()

        # Existing mask overlay in blue
        resized_mask = cv2.resize(
            self.final_mask,
            (self.display_w, self.display_h),
            interpolation=cv2.INTER_NEAREST
        )
        blue_overlay = np.zeros_like(canvas)
        blue_overlay[resized_mask > 0] = (255, 0, 0)
        canvas = cv2.addWeighted(canvas, 1.0, blue_overlay, 0.20, 0)

        # Current polygon points and lines
        if self.points:
            for point in self.points:
                cv2.circle(canvas, point, 4, (0, 255, 255), -1)

            for i in range(1, len(self.points)):
                cv2.line(canvas, self.points[i - 1], self.points[i], (0, 255, 255), 2)

            if self.preview_closed and len(self.points) >= 3:
                pts = np.array(self.points, dtype=np.int32)
                green_overlay = canvas.copy()
                cv2.fillPoly(green_overlay, [pts], (0, 255, 0))
                canvas = cv2.addWeighted(canvas, 1.0, green_overlay, 0.35, 0)
                cv2.polylines(canvas, [pts], True, (0, 255, 0), 2)

        # UI text
        cv2.putText(
            canvas,
            f"Image: {self.image_path.name}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )
        cv2.putText(
            canvas,
            "Left click:add point | c:close | u:undo | r:reset | 1-9:label | s:save | n:next | esc:exit",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            2
        )

        return canvas

    def show(self):
        canvas = self.get_canvas()
        cv2.imshow(WINDOW_NAME, canvas)

    def close_polygon(self):
        if len(self.points) < 3:
            print("Need at least 3 points to close polygon.")
            return
        self.preview_closed = True
        self.show()

    def undo_last_point(self):
        if self.points:
            self.points.pop()
        self.preview_closed = False
        self.show()

    def reset_current_polygon(self):
        self.points = []
        self.preview_closed = False
        self.show()

    def apply_label(self, class_id: int, class_name: str):
        if len(self.points) < 3:
            print("Create a polygon first.")
            return

        original_points = np.array(
            [self.display_to_original(x, y) for x, y in self.points],
            dtype=np.int32
        )

        temp_mask = np.zeros((self.original_h, self.original_w), dtype=np.uint8)
        cv2.fillPoly(temp_mask, [original_points], 1)

        self.final_mask[temp_mask == 1] = class_id
        cv2.imwrite(str(self.mask_path), self.final_mask)

        print(f"Labeled {class_name} in {self.mask_path.name}")
        self.reset_current_polygon()

    def save_mask(self):
        cv2.imwrite(str(self.mask_path), self.final_mask)
        print(f"Saved: {self.mask_path.name}")

    def run(self):
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, self.window_w, self.window_h)
        cv2.setMouseCallback(WINDOW_NAME, self.mouse_callback)
        self.show()

        while True:
            key = cv2.waitKey(0)

            if key == 27:  # ESC
                return "exit"

            elif key == ord("c"):
                self.close_polygon()

            elif key == ord("u"):
                self.undo_last_point()

            elif key == ord("r"):
                self.reset_current_polygon()

            elif key == ord("s"):
                self.save_mask()

            elif key == ord("n"):
                self.save_mask()
                return "next"

            elif key in CLASSES:
                class_name, class_id = CLASSES[key]
                self.apply_label(class_id, class_name)


def get_all_images():
    image_paths = []
    for ext in SUPPORTED_EXTS:
        image_paths.extend(IMAGE_DIR.glob(ext))
    return sorted(image_paths)


def main():
    if not IMAGE_DIR.exists():
        print(f"Image folder not found: {IMAGE_DIR}")
        return

    image_paths = get_all_images()
    if not image_paths:
        print(f"No images found in {IMAGE_DIR}")
        return

    print(f"Found {len(image_paths)} images.")

    for idx, image_path in enumerate(image_paths, start=1):
        print(f"\n[{idx}/{len(image_paths)}] {image_path.name}")

        annotator = PolygonAnnotator(image_path)
        action = annotator.run()

        cv2.destroyAllWindows()

        if action == "exit":
            print("Exiting.")
            break


if __name__ == "__main__":
    main()