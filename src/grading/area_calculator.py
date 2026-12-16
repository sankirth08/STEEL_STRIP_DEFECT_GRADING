
import numpy as np


def calculate_defect_area(mask, pixel_area=None):
    """
    Calculate defect area from a binary mask.

    Args:
        mask: Binary mask with values 0 and 1.
        pixel_area: Optional physical area represented by one pixel.
                    Do not supply this unless calibrated.

    Returns:
        Dictionary containing pixel count and area percentage.
    """

    mask = np.asarray(mask)

    if mask.ndim != 2:
        raise ValueError("Mask must be a 2D array.")

    binary_mask = mask > 0

    total_pixels = binary_mask.size
    defect_pixels = int(np.count_nonzero(binary_mask))

    percentage = (
        defect_pixels / total_pixels * 100
        if total_pixels else 0.0
    )

    result = {
        "total_pixels": total_pixels,
        "defect_pixels": defect_pixels,
        "defect_percentage": percentage
    }

    if pixel_area is not None:

        if pixel_area <= 0:
            raise ValueError("Pixel area must be positive.")

        result["physical_area"] = defect_pixels * pixel_area

    return result


def calculate_all_class_areas(predicted_masks):
    """
    Calculate defect area for all four classes.

    Expected shape:
        (4, height, width)
    """

    predicted_masks = np.asarray(predicted_masks)

    if predicted_masks.ndim != 3 or predicted_masks.shape[0] != 4:
        raise ValueError(
            "Expected masks with shape (4, height, width)."
        )

    results = {}

    for index in range(4):

        class_id = index + 1

        results[f"class_{class_id}"] = calculate_defect_area(
            predicted_masks[index]
        )

    return results
