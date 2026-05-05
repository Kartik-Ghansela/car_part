from pathlib import Path
import cv2
import torch
from torch.utils.data import Dataset


class CarPartDataset(Dataset):
    def __init__(self, image_dir, mask_dir, image_size=(512, 512)):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size

        exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
        self.image_paths = []
        for ext in exts:
            self.image_paths.extend(self.image_dir.glob(ext))
        self.image_paths = sorted(self.image_paths)

        self.samples = []
        missing_masks = []

        for img_path in self.image_paths:
            mask_path = self.mask_dir / f"{img_path.stem}.png"
            if mask_path.exists():
                self.samples.append((img_path, mask_path))
            else:
                missing_masks.append((img_path.name, mask_path.name))

        print(f"\nChecking dataset")
        print(f"Image dir: {self.image_dir}")
        print(f"Mask dir:  {self.mask_dir}")
        print(f"Found images: {len(self.image_paths)}")
        print(f"Matched pairs: {len(self.samples)}")

        if missing_masks:
            print("Some masks are missing. First 10 examples:")
            for img_name, mask_name in missing_masks[:10]:
                print(f"  {img_name} -> expected {mask_name}")

        if len(self.samples) == 0:
            raise ValueError(
                f"No image-mask pairs found in {self.image_dir} and {self.mask_dir}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]

        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Failed to read mask: {mask_path}")

        image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)

        image = image.astype("float32") / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask.astype("int64"))

        return image, mask