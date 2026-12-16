import cv2
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset

from .rle import decode_rle
from .preprocessing import preprocess_image, preprocess_masks


class SteelDefectDataset(Dataset):
    """
    PyTorch Dataset for Severstal Steel Defect Detection.

    Each sample contains:
        Image: 3 channels (RGB)
        Mask: 4 channels (defect classes 1, 2, 3, 4)

    Expected annotations format:
        {
            "0002cc93b.jpg": {
                1: "encoded pixels",
                3: "encoded pixels"
            }
        }
    """

    def __init__(
        self,
        image_ids,
        annotations,
        image_dir,
        height=256,
        width=800,
        num_classes=4
    ):

        self.image_ids = list(image_ids)
        self.annotations = annotations
        self.image_dir = Path(image_dir)

        self.height = height
        self.width = width
        self.num_classes = num_classes

        if not self.image_dir.exists():
            raise FileNotFoundError(
                f"Image directory not found: {self.image_dir}"
            )

        if self.num_classes != 4:
            raise ValueError(
                "This dataset implementation expects 4 defect classes."
            )

        # Keep only image IDs with available files and annotations
        self.image_ids = [
            image_id
            for image_id in self.image_ids
            if image_id in self.annotations
            and (self.image_dir / image_id).is_file()
        ]

        if not self.image_ids:
            raise ValueError(
                "No valid annotated images found. "
                "Check image paths and annotations."
            )

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):

        image_id = self.image_ids[index]

        image_path = self.image_dir / image_id

        # Load original image
        image = cv2.imread(str(image_path))

        if image is None:
            raise RuntimeError(
                f"Could not read image: {image_path}"
            )

        original_height, original_width = image.shape[:2]

        # Prepare image
        image = preprocess_image(
            image,
            height=self.height,
            width=self.width
        )

        # Create four empty defect masks
        masks = np.zeros(
            (
                self.num_classes,
                original_height,
                original_width
            ),
            dtype=np.uint8
        )

        # Retrieve annotations for this image
        image_annotations = self.annotations[image_id]

        for class_id, encoded_pixels in image_annotations.items():

            if class_id not in range(1, self.num_classes + 1):
                continue

            if encoded_pixels is None:
                continue

            # Decode the mask
            decoded_mask = decode_rle(
                encoded_pixels,
                height=original_height,
                width=original_width
            )

            # Class 1 maps to channel 0, Class 2 to channel 1, etc.
            masks[class_id - 1] = decoded_mask

        # Resize all masks using nearest-neighbor interpolation
        masks = preprocess_masks(
            masks,
            height=self.height,
            width=self.width
        )

        # Convert NumPy arrays to PyTorch tensors
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image, dtype=np.float32)
        )

        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(masks, dtype=np.float32)
        )

        return image_tensor, mask_tensor