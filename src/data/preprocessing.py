import cv2
import numpy as np


# ImageNet normalization values
IMAGENET_MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

IMAGENET_STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)


def preprocess_image(
    image,
    height=256,
    width=800,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD
):
    """
    Prepare an image for the U-Net ResNet34 model.

    Input:
        OpenCV image in BGR format.

    Output:
        Normalized RGB image in CHW format.
    """

    if image is None:
        raise ValueError("Input image is empty or could not be loaded.")

    # Convert BGR to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Resize image
    image = cv2.resize(
        image,
        (width, height),
        interpolation=cv2.INTER_LINEAR
    )

    # Convert pixel values to 0-1
    image = image.astype(np.float32) / 255.0

    # ImageNet normalization
    image = (image - mean) / std

    # Convert HWC to CHW
    image = np.transpose(image, (2, 0, 1))

    return np.ascontiguousarray(image, dtype=np.float32)


def preprocess_mask(
    mask,
    height=256,
    width=800
):
    """
    Resize a binary defect mask.

    Nearest-neighbor interpolation preserves binary labels.

    Returns:
        numpy.ndarray: Resized binary mask.
    """

    if mask is None:
        raise ValueError("Input mask is empty.")

    mask = cv2.resize(
        mask.astype(np.uint8),
        (width, height),
        interpolation=cv2.INTER_NEAREST
    )

    return (mask > 0).astype(np.float32)


def preprocess_masks(
    masks,
    height=256,
    width=800
):
    """
    Resize a collection of defect masks.

    Input shape:
        (number_of_classes, original_height, original_width)

    Output shape:
        (number_of_classes, height, width)
    """

    if masks.ndim != 3:
        raise ValueError(
            "Masks must have shape (classes, height, width)."
        )

    processed = []

    for mask in masks:

        resized_mask = preprocess_mask(
            mask,
            height,
            width
        )

        processed.append(resized_mask)

    return np.stack(processed, axis=0).astype(np.float32)