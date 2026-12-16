import numpy as np
import pandas as pd


ORIGINAL_HEIGHT = 256
ORIGINAL_WIDTH = 1600


def decode_rle(
    encoded_pixels,
    height=ORIGINAL_HEIGHT,
    width=ORIGINAL_WIDTH
):
    """
    Decode Run-Length Encoded pixels into a binary mask.

    Severstal RLE uses 1-based indexing and column-major
    (Fortran-order) flattening.

    Returns:
        numpy.ndarray: Binary mask with shape (height, width).
    """

    mask = np.zeros(height * width, dtype=np.uint8)

    if encoded_pixels is None or pd.isna(encoded_pixels):
        return mask.reshape((height, width), order="F")

    encoded_pixels = str(encoded_pixels).strip()

    if not encoded_pixels:
        return mask.reshape((height, width), order="F")

    values = np.asarray(
        encoded_pixels.split(),
        dtype=np.int64
    )

    if len(values) % 2 != 0:
        raise ValueError("Invalid RLE: expected start-length pairs.")

    starts = values[0::2] - 1
    lengths = values[1::2]

    if np.any(starts < 0) or np.any(lengths <= 0):
        raise ValueError("Invalid RLE: starts or lengths are invalid.")

    ends = starts + lengths

    if np.any(ends > height * width):
        raise ValueError("Invalid RLE: mask index exceeds image size.")

    for start, end in zip(starts, ends):
        mask[start:end] = 1

    return mask.reshape((height, width), order="F")


def encode_rle(mask):
    """
    Encode a binary mask into the Severstal RLE format.

    Args:
        mask: Binary mask of shape (height, width).

    Returns:
        str: Run-Length Encoded pixel string.
    """

    pixels = np.asarray(mask, dtype=np.uint8)

    if pixels.ndim != 2:
        raise ValueError("Mask must be a 2D array.")

    pixels = (pixels > 0).astype(np.uint8)

    pixels = pixels.flatten(order="F")

    padded = np.concatenate([
        np.array([0], dtype=np.uint8),
        pixels,
        np.array([0], dtype=np.uint8)
    ])

    changes = np.where(padded[1:] != padded[:-1])[0] + 1

    starts = changes[0::2]
    lengths = changes[1::2] - starts

    runs = []

    for start, length in zip(starts, lengths):
        runs.extend([str(start), str(length)])

    return " ".join(runs)


def build_annotations(dataframe):
    """
    Convert the CSV structure into image-level annotations.

    Expected columns:
        ImageId, ClassId, EncodedPixels

    Returns:
        dict:
            {
                "image.jpg": {
                    1: "encoded pixels",
                    3: "encoded pixels"
                }
            }
    """

    required_columns = {
        "ImageId",
        "ClassId",
        "EncodedPixels"
    }

    missing_columns = required_columns - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {missing_columns}"
        )

    annotations = {}

    for _, row in dataframe.iterrows():

        image_id = row["ImageId"]

        if pd.isna(image_id):
            continue

        class_id = int(row["ClassId"])

        if class_id not in [1, 2, 3, 4]:
            continue

        encoded_pixels = row["EncodedPixels"]

        annotations.setdefault(image_id, {})

        if class_id in annotations[image_id]:
            raise ValueError(
                f"Duplicate annotation for {image_id}, "
                f"class {class_id}. Check the CSV."
            )

        annotations[image_id][class_id] = encoded_pixels

    return annotations