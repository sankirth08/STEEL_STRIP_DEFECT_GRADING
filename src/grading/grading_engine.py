
from src.grading.area_calculator import calculate_all_class_areas


DEFAULT_GRADING_RULES = {
    "class_thresholds": {
        1: {"ship_max": 0.5, "downgrade_max": 2.0},
        2: {"ship_max": 0.3, "downgrade_max": 1.0},
        3: {"ship_max": 0.5, "downgrade_max": 2.0},
        4: {"ship_max": 0.2, "downgrade_max": 0.8}
    },
    "human_review_margin": 0.10
}


def grade_steel_strip(
    predicted_masks,
    rules=None,
    confidence=None
):
    """
    Convert predicted defect masks into a grading decision.

    The supplied default thresholds are illustrative only.
    They are not validated industrial acceptance limits.

    Args:
        predicted_masks: Binary masks with shape (4, H, W).
        rules: Optional replacement grading rules.
        confidence: Optional four-class model confidence scores.

    Returns:
        Dictionary containing defect measurements and decision.
    """

    if rules is None:
        rules = DEFAULT_GRADING_RULES

    areas = calculate_all_class_areas(predicted_masks)

    class_results = {}

    decisions = []

    for class_id in range(1, 5):

        key = f"class_{class_id}"

        defect_percentage = areas[key]["defect_percentage"]

        threshold = rules["class_thresholds"][class_id]

        ship_max = threshold["ship_max"]
        downgrade_max = threshold["downgrade_max"]

        if defect_percentage <= ship_max:
            decision = "SHIP"

        elif defect_percentage <= downgrade_max:
            decision = "DOWNGRADE"

        else:
            decision = "REWORK"

        decisions.append(decision)

        class_results[key] = {
            **areas[key],
            "decision": decision
        }

    # The most conservative class-level decision determines
    # the initial overall decision.
    priority = {
        "SHIP": 0,
        "DOWNGRADE": 1,
        "REWORK": 2
    }

    overall_decision = max(
        decisions,
        key=lambda decision: priority[decision]
    )

    # Optional human-review band for predictions near a threshold.
    review_margin = rules.get("human_review_margin", 0.10)

    review_required = False

    for class_id in range(1, 5):

        percentage = areas[f"class_{class_id}"]["defect_percentage"]
        threshold = rules["class_thresholds"][class_id]

        for limit in [threshold["ship_max"], threshold["downgrade_max"]]:

            if limit > 0 and abs(percentage - limit) <= limit * review_margin:
                review_required = True

    if confidence is not None:

        if len(confidence) != 4:
            raise ValueError("Confidence must contain four class scores.")

        if any(score < 0.5 for score in confidence):
            review_required = True

    if review_required:
        overall_decision = "HUMAN_REVIEW"

    return {
        "overall_decision": overall_decision,
        "human_review_required": review_required,
        "class_results": class_results,
        "grading_rules": rules
    }
