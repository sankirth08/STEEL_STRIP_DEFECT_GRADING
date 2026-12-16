from datetime import datetime
from io import BytesIO
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
import streamlit as st
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.charts import (
    area_comparison_chart,
    class_metrics_chart,
    defect_distribution_chart,
    recommendation_chart,
    training_history_chart,
    validation_distribution_chart,
)
from dashboard.components import (
    CLASS_COLORS,
    apply_theme,
    kpi_card,
    recommendation_badge,
    render_header,
    render_sidebar_brand,
    section_heading,
)
from src.data.preprocessing import preprocess_image
from src.grading.area_calculator import calculate_all_class_areas
from src.grading.decision_cost import calculate_decision_cost
from src.grading.grading_engine import DEFAULT_GRADING_RULES, grade_steel_strip


APP_TITLE = "SteelGuard AI"
MODEL_PATH = ROOT / "models" / "best_model.pth"
RULES_PATH = ROOT / "config" / "grading_rules.yaml"
METRICS_DIR = ROOT / "reports" / "metrics"
INPUT_HEIGHT = 256
INPUT_WIDTH = 800
PROBABILITY_THRESHOLD = 0.5
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
CLASS_NAMES = [f"Class {index}" for index in range(1, 5)]


st.set_page_config(
    page_title=f"{APP_TITLE} | Steel Quality Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()

st.session_state.setdefault("inspection_history", [])
st.session_state.setdefault("last_inspection", None)
st.session_state.setdefault("model_error", None)
st.session_state.setdefault("model_loaded", False)


@st.cache_resource(show_spinner="Loading trained U-Net + ResNet34 model...")
def load_trained_model(checkpoint_path):
    from src.models.unet_resnet34 import load_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(
        checkpoint_path,
        device=device,
        num_classes=4,
    )
    return model, device


def effective_grading_rules():
    if not RULES_PATH.is_file() or RULES_PATH.stat().st_size == 0:
        return DEFAULT_GRADING_RULES, "grading_engine.py defaults (illustrative)"

    try:
        raw_rules = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Could not parse {RULES_PATH.name}: {error}") from error
    if not isinstance(raw_rules, dict):
        raise ValueError(f"{RULES_PATH.name} must contain a YAML mapping.")

    thresholds = raw_rules.get("class_thresholds")
    if not isinstance(thresholds, dict):
        raise ValueError("Grading rules must define a class_thresholds mapping.")

    normalized_thresholds = {}
    for class_id in range(1, 5):
        class_threshold = thresholds.get(class_id, thresholds.get(str(class_id)))
        if not isinstance(class_threshold, dict):
            raise ValueError(f"Grading rules are missing thresholds for class {class_id}.")
        try:
            ship_max = float(class_threshold["ship_max"])
            downgrade_max = float(class_threshold["downgrade_max"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Class {class_id} requires numeric ship_max and downgrade_max values."
            ) from error
        if not 0 <= ship_max <= downgrade_max <= 100:
            raise ValueError(
                f"Class {class_id} thresholds must satisfy 0 <= ship_max <= "
                "downgrade_max <= 100."
            )
        normalized_thresholds[class_id] = {
            "ship_max": ship_max,
            "downgrade_max": downgrade_max,
        }

    margin = raw_rules.get("human_review_margin", 0.10)
    try:
        margin = float(margin)
    except (TypeError, ValueError) as error:
        raise ValueError("human_review_margin must be a number.") from error
    if not 0 <= margin <= 1:
        raise ValueError("human_review_margin must be between 0 and 1.")

    return {
        "class_thresholds": normalized_thresholds,
        "human_review_margin": margin,
    }, "config/grading_rules.yaml"


def read_report(filename):
    path = METRICS_DIR / filename
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as error:
        st.error(f"Could not read report {path.relative_to(ROOT)}: {error}")
        return None


def report_metric_values(summary):
    if summary is None or not {"Metric"}.issubset(summary.columns):
        return {}
    value_column = "Score" if "Score" in summary.columns else "Value"
    if value_column not in summary.columns:
        return {}
    values = {}
    for _, row in summary.iterrows():
        try:
            values[str(row["Metric"])] = float(row[value_column])
        except (TypeError, ValueError):
            continue
    return values


def model_status():
    if st.session_state.model_error:
        return "MODEL ERROR", "error"
    if st.session_state.model_loaded:
        return "MODEL READY", "ok"
    if MODEL_PATH.is_file():
        return "CHECKPOINT ON DISK", "ok"
    return "MODEL MISSING", "warn"


def read_uploaded_image(uploaded_file):
    if uploaded_file.size > MAX_UPLOAD_BYTES:
        raise ValueError("Image exceeds the 25 MB upload limit.")
    image_bytes = uploaded_file.getvalue()
    with Image.open(BytesIO(image_bytes)) as probe:
        probe.verify()
    with Image.open(BytesIO(image_bytes)) as source:
        if source.width <= 0 or source.height <= 0:
            raise ValueError("Image dimensions must be greater than zero.")
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions exceed the 50-megapixel safety limit.")
        rgb = np.asarray(source.convert("RGB"), dtype=np.uint8)
    return rgb


def colorize_mask(mask, color):
    colored = np.zeros((*mask.shape, 3), dtype=np.uint8)
    colored[mask > 0] = color
    return colored


def resize_mask(mask, width, height):
    return np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).resize(
            (width, height),
            resample=Image.Resampling.NEAREST,
        )
    ) > 0


def make_overlay(rgb_image, masks):
    overlay = rgb_image.astype(np.float32).copy()
    color_accumulator = np.zeros_like(overlay)
    coverage = np.zeros(rgb_image.shape[:2], dtype=np.float32)
    for class_index, mask in enumerate(masks):
        color = np.asarray(
            [int(CLASS_COLORS[class_index][position : position + 2], 16) for position in (1, 3, 5)],
            dtype=np.float32,
        )
        active = mask.astype(bool)
        color_accumulator[active] += color
        coverage[active] += 1
    active_pixels = coverage > 0
    if np.any(active_pixels):
        color_accumulator[active_pixels] /= coverage[active_pixels, None]
        overlay[active_pixels] = (
            0.56 * overlay[active_pixels] + 0.44 * color_accumulator[active_pixels]
        )
    return np.clip(overlay, 0, 255).astype(np.uint8)


def run_inspection(uploaded_file):
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Trained model not found at models/best_model.pth. "
            "Place the trained checkpoint at that path before running an inspection."
        )

    rgb_image = read_uploaded_image(uploaded_file)
    model, device = load_trained_model(str(MODEL_PATH))
    st.session_state.model_loaded = True
    st.session_state.model_error = None

    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    model_input = preprocess_image(
        bgr_image,
        height=INPUT_HEIGHT,
        width=INPUT_WIDTH,
    )
    input_tensor = torch.from_numpy(model_input).unsqueeze(0).to(device)

    with torch.inference_mode():
        logits = model(input_tensor)
        probabilities = torch.sigmoid(logits)[0].detach().cpu().numpy()

    expected_shape = (4, INPUT_HEIGHT, INPUT_WIDTH)
    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Model returned output shape {probabilities.shape}; expected {expected_shape}."
        )
    if not np.isfinite(probabilities).all():
        raise ValueError("Model returned non-finite probability values.")

    predicted_masks = probabilities > PROBABILITY_THRESHOLD
    confidence = [float(class_map.max()) for class_map in probabilities]
    rules, rules_source = effective_grading_rules()
    grading = grade_steel_strip(
        predicted_masks.astype(np.uint8),
        rules=rules,
        confidence=confidence,
    )
    areas = calculate_all_class_areas(predicted_masks)

    height, width = rgb_image.shape[:2]
    full_size_masks = [
        resize_mask(predicted_masks[index], width, height)
        for index in range(4)
    ]
    inspection = {
        "filename": uploaded_file.name,
        "inspected_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "original_rgb": rgb_image,
        "probabilities": probabilities,
        "predicted_masks": predicted_masks.astype(np.uint8),
        "full_size_masks": full_size_masks,
        "confidence": confidence,
        "grading": grading,
        "areas": areas,
        "rules_source": rules_source,
    }
    detected_classes = [
        f"class_{index + 1}"
        for index, mask in enumerate(predicted_masks)
        if np.any(mask)
    ]
    st.session_state.last_inspection = inspection
    st.session_state.inspection_history.append(
        {
            "inspected_at": inspection["inspected_at"],
            "filename": inspection["filename"],
            "decision": grading["overall_decision"],
            "detected_classes": detected_classes,
        }
    )
    st.session_state.model_error = None
    return inspection


def render_inspection_results(inspection):
    grading = inspection["grading"]
    section_heading("Inspection output", f"Source image: {inspection['filename']}")
    original, overlay_column = st.columns(2, gap="large")
    with original:
        st.markdown("**Original strip image**")
        st.image(inspection["original_rgb"], width="stretch")
    with overlay_column:
        st.markdown("**Predicted defect overlay**")
        st.image(
            make_overlay(inspection["original_rgb"], inspection["full_size_masks"]),
            width="stretch",
        )
    recommendation_badge(grading["overall_decision"])
    st.caption(
        "Masks are thresholded at 0.50 and resized with nearest-neighbor interpolation "
        "for display. Area measurements use the model's 256 × 800 prediction grid."
    )

    section_heading("Class-level output", "Probability values are model pixel activations, not calibrated class probabilities.")
    score_columns = st.columns(4)
    for class_index, column in enumerate(score_columns):
        with column:
            kpi_card(
                CLASS_NAMES[class_index],
                f"{inspection['confidence'][class_index] * 100:.1f}%",
                "Peak sigmoid probability · 0.50 mask threshold",
                CLASS_COLORS[class_index],
            )

    section_heading("Independent defect masks", "Each channel is thresholded independently; multiple classes can overlap.")
    mask_columns = st.columns(4, gap="medium")
    for index, column in enumerate(mask_columns):
        with column:
            st.markdown(f"**{CLASS_NAMES[index]}**")
            mask = inspection["full_size_masks"][index]
            st.image(
                colorize_mask(
                    mask,
                    tuple(
                        int(CLASS_COLORS[index][position : position + 2], 16)
                        for position in (1, 3, 5)
                    ),
                ),
                width="stretch",
            )
            area = inspection["areas"][f"class_{index + 1}"]
            st.caption(
                f"{area['defect_pixels']:,} pixels · {area['defect_percentage']:.4f}% area"
            )
    st.caption(f"Completed at {inspection['inspected_at']}.")


def render_executive_dashboard():
    st.title("Executive Dashboard")
    st.caption("Live summary of inspections performed in this browser session.")

    history = st.session_state.inspection_history
    class_counts = {
        f"class_{index}": sum(
            f"class_{index}" in entry["detected_classes"] for entry in history
        )
        for index in range(1, 5)
    }
    decision_counts = {
        decision: sum(entry["decision"] == decision for entry in history)
        for decision in ["SHIP", "DOWNGRADE", "REWORK", "HUMAN_REVIEW"]
    }
    total_detections = sum(class_counts.values())
    st.caption(
        "These are actual model runs from this app session only; no historical plant "
        "volume or synthetic examples are included."
    )

    kpis = [
        ("Images inspected", len(history), "This session", "#20d9ff"),
        ("Defect detections", total_detections, "Positive class masks", "#a78bfa"),
        ("Ship", decision_counts["SHIP"], "Recommendations", "#35d69a"),
        ("Downgrade", decision_counts["DOWNGRADE"], "Recommendations", "#ffac58"),
        ("Rework", decision_counts["REWORK"], "Recommendations", "#fb647c"),
        ("Human review", decision_counts["HUMAN_REVIEW"], "Recommendations", "#a78bfa"),
    ]
    for row_start in (0, 3):
        kpi_columns = st.columns(3, gap="small")
        for column, (title, value, note, color) in zip(
            kpi_columns,
            kpis[row_start : row_start + 3],
        ):
            with column:
                kpi_card(title, value, note, color)

    st.write("")
    chart_column, decision_column = st.columns(2, gap="large")
    with chart_column:
        st.plotly_chart(
            defect_distribution_chart(class_counts),
            width="stretch",
            config={"displayModeBar": False},
        )
    with decision_column:
        st.plotly_chart(
            recommendation_chart(decision_counts),
            width="stretch",
            config={"displayModeBar": False},
        )

    latest = st.session_state.last_inspection
    report_metrics = read_report("overall_evaluation.csv")
    metrics = report_metric_values(report_metrics)
    section_heading("Model validation snapshot", "Values are read from reports/metrics/overall_evaluation.csv.")
    report_metric_names = [
        ("Mean Dice", "Dice"),
        ("Mean IoU", "IoU"),
        ("Mean Precision", "Precision"),
        ("Mean Recall", "Recall"),
    ]
    metric_columns = st.columns(4)
    found_metric = False
    for column, (key, label) in zip(metric_columns, report_metric_names):
        if key in metrics:
            found_metric = True
            with column:
                kpi_card(label, f"{metrics[key]:.3f}", "Validation report", "#548bff")
    if not found_metric:
        st.info("No overall validation metrics report is available yet.")

    if latest:
        section_heading("Latest inspection", latest["inspected_at"])
        latest_column, area_column = st.columns([1, 1.4], gap="large")
        with latest_column:
            st.markdown(f"**{latest['filename']}**")
            recommendation_badge(latest["grading"]["overall_decision"])
        with area_column:
            st.plotly_chart(
                area_comparison_chart(latest["areas"]),
                width="stretch",
                config={"displayModeBar": False},
            )

    if history:
        section_heading("Recent activity", "Most recent inspections first.")
        activity = pd.DataFrame(list(reversed(history)))
        activity["detected_classes"] = activity["detected_classes"].map(
            lambda classes: ", ".join(value.replace("_", " ").title() for value in classes)
            if classes
            else "None above threshold"
        )
        st.dataframe(
            activity.rename(
                columns={
                    "inspected_at": "Inspected at",
                    "filename": "Image",
                    "decision": "Recommendation",
                    "detected_classes": "Detected classes",
                }
            ),
            hide_index=True,
            width="stretch",
        )
    else:
        st.info("No images have been inspected in this session. Open AI Defect Inspection to run the trained model.")


def render_ai_inspection():
    st.title("AI Defect Inspection")
    st.caption(
        "Upload a strip image to run the existing U-Net + ResNet34 checkpoint. "
        "No predictions are generated until you submit an image."
    )

    if not MODEL_PATH.is_file():
        st.error(
            "Trained model checkpoint is unavailable. Place the trained model at "
            "`models/best_model.pth`, then restart the app. No sample or fallback "
            "predictions are shown."
        )
    elif st.session_state.model_error:
        st.warning(f"Previous model load/inference error: {st.session_state.model_error}")
    else:
        st.success(
            f"Checkpoint detected: `{MODEL_PATH.relative_to(ROOT)}` "
            f"({MODEL_PATH.stat().st_size / (1024 * 1024):.1f} MB)."
        )
        if not st.session_state.model_loaded:
            st.info(
                "The first run initializes the model architecture and loads the checkpoint "
                "into memory. Results appear after that load and inference finish."
            )

    uploaded_file = st.file_uploader(
        "Choose a steel strip image",
        type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
        help="Maximum file size: 25 MB. Predictions use the backend's 256 × 800 input pipeline.",
    )
    valid_rgb = None
    if uploaded_file is not None:
        try:
            valid_rgb = read_uploaded_image(uploaded_file)
            st.image(
                valid_rgb,
                caption=f"Ready for inspection · {uploaded_file.name}",
                width="stretch",
            )
        except (
            Image.DecompressionBombError,
            UnidentifiedImageError,
            OSError,
            ValueError,
        ) as error:
            st.error(f"Invalid image upload: {error}")

    run_clicked = st.button(
        "Run AI Inspection",
        type="primary",
        disabled=(
            uploaded_file is None
            or valid_rgb is None
            or not MODEL_PATH.is_file()
        ),
        width="stretch",
    )
    if run_clicked and uploaded_file is not None:
        try:
            with st.spinner("Running four-channel segmentation and grading..."):
                inspection = run_inspection(uploaded_file)
            st.success("Inspection completed with the trained checkpoint.")
            render_inspection_results(inspection)
        except (
            FileNotFoundError,
            ImportError,
            KeyError,
            OSError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as error:
            st.session_state.model_error = str(error)
            st.error(f"Inspection could not be completed: {error}")
    elif st.session_state.last_inspection:
        st.divider()
        render_inspection_results(st.session_state.last_inspection)


def grading_explanations(inspection):
    grading = inspection["grading"]
    rules = grading["grading_rules"]
    explanations = []
    for class_id in range(1, 5):
        key = f"class_{class_id}"
        percentage = grading["class_results"][key]["defect_percentage"]
        threshold = rules["class_thresholds"][class_id]
        ship_max = threshold["ship_max"]
        downgrade_max = threshold["downgrade_max"]
        if percentage <= ship_max:
            detail = f"{percentage:.4f}% is within the SHIP limit (≤ {ship_max:.3f}%)."
        elif percentage <= downgrade_max:
            detail = (
                f"{percentage:.4f}% exceeds the SHIP limit ({ship_max:.3f}%) "
                f"but is within the DOWNGRADE limit (≤ {downgrade_max:.3f}%)."
            )
        else:
            detail = (
                f"{percentage:.4f}% exceeds the DOWNGRADE limit "
                f"({downgrade_max:.3f}%), triggering REWORK for this class."
            )
        explanations.append((key, detail))

    review_reasons = []
    confidence = inspection["confidence"]
    for class_index, score in enumerate(confidence):
        if score < PROBABILITY_THRESHOLD:
            review_reasons.append(
                f"Class {class_index + 1} peak probability is below 0.50 ({score:.3f})."
            )
    margin = rules.get("human_review_margin", 0.10)
    for class_id in range(1, 5):
        percentage = grading["class_results"][f"class_{class_id}"]["defect_percentage"]
        thresholds = rules["class_thresholds"][class_id]
        for threshold_name in ("ship_max", "downgrade_max"):
            limit = thresholds[threshold_name]
            if limit > 0 and abs(percentage - limit) <= limit * margin:
                review_reasons.append(
                    f"Class {class_id} area is within the configured {margin:.0%} "
                    f"human-review band around {limit:.3f}%."
                )
    return explanations, list(dict.fromkeys(review_reasons))


def render_grading():
    st.title("Steel Grading")
    inspection = st.session_state.last_inspection
    if not inspection:
        st.info("Run an AI inspection first. Grading is only displayed for an actual model prediction.")
        return

    grading = inspection["grading"]
    section_heading("Final grading recommendation", f"Latest inspected image: {inspection['filename']}")
    recommendation_badge(grading["overall_decision"])
    if grading["overall_decision"] == "HUMAN_REVIEW":
        st.warning("The grading engine flagged this result for human review; do not treat it as an automatic release.")
    else:
        st.info("This recommendation follows the configured class-area thresholds and backend review rules.")

    explanations, review_reasons = grading_explanations(inspection)
    if grading["human_review_required"]:
        section_heading("Human review triggers")
        if review_reasons:
            for reason in review_reasons:
                st.markdown(f"- {reason}")
        else:
            st.markdown("- The grading engine requested review; inspect the configured rules and model outputs.")

    section_heading("Defect area and class-level disposition")
    area_column, rules_column = st.columns([1.2, 1], gap="large")
    with area_column:
        st.plotly_chart(
            area_comparison_chart(inspection["areas"]),
            width="stretch",
            config={"displayModeBar": False},
        )
        for key, explanation in explanations:
            class_number = key.split("_")[1]
            result = grading["class_results"][key]
            st.markdown(
                f'<div class="sg-rule"><strong>Class {class_number}</strong> · '
                f'{result["defect_pixels"]:,} pixels · {result["defect_percentage"]:.4f}% '
                f'· <span class="sg-mono">{result["decision"]}</span><br>{explanation}</div>',
                unsafe_allow_html=True,
            )
    with rules_column:
        section_heading("Effective grading thresholds")
        st.caption(f"Source: {inspection['rules_source']}")
        if "illustrative" in inspection["rules_source"].lower():
            st.warning(
                "The YAML file is empty. These backend defaults are illustrative only, "
                "not validated industrial acceptance limits."
            )
        for class_id in range(1, 5):
            limits = grading["grading_rules"]["class_thresholds"][class_id]
            st.markdown(
                f'<div class="sg-rule"><strong>Class {class_id}</strong><br>'
                f'SHIP ≤ {limits["ship_max"]:.3f}% &nbsp;·&nbsp; '
                f'DOWNGRADE ≤ {limits["downgrade_max"]:.3f}%<br>'
                f'Above downgrade limit → REWORK</div>',
                unsafe_allow_html=True,
            )
        st.markdown(
            f'<div class="sg-rule"><strong>Human-review margin</strong><br>'
            f'{grading["grading_rules"].get("human_review_margin", 0.10):.0%} around each positive threshold</div>',
            unsafe_allow_html=True,
        )

    section_heading("Decision cost scenario", "Optional comparison using the backend's illustrative cost matrix.")
    if grading["overall_decision"] == "HUMAN_REVIEW":
        st.info("No cost is computed for HUMAN_REVIEW; the backend cost matrix has no human-review outcome.")
    else:
        actual_decision = st.selectbox(
            "Select a known actual outcome for a hypothetical comparison",
            ["Not provided", "SHIP", "DOWNGRADE", "REWORK"],
            key="grading_actual_decision",
        )
        if actual_decision == "Not provided":
            st.caption(
                "No actual grade was supplied, so there is no decision cost to calculate. "
                "The backend defaults are illustrative cost units, not currency."
            )
        else:
            cost = calculate_decision_cost(
                actual_decision,
                grading["overall_decision"],
            )
            st.metric("Illustrative decision cost", f"{cost} units")
            st.caption(
                "Scenario only: compares the selected actual outcome with the model "
                "recommendation using DEFAULT_COST_MATRIX. It is not a financial estimate."
            )


def render_analytics():
    st.title("Analytics")
    st.caption("Validation statistics and training history are sourced from reports/metrics; inspection area uses the latest real prediction.")
    class_metrics = read_report("class_wise_evaluation.csv")
    history = read_report("training_history.csv")
    summary = read_report("overall_evaluation.csv")
    summary_values = report_metric_values(summary)

    metric_keys = [
        ("Mean Dice", "Mean Dice"),
        ("Mean IoU", "Mean IoU"),
        ("Mean Precision", "Mean Precision"),
        ("Mean Recall", "Mean Recall"),
    ]
    metric_columns = st.columns(4)
    found = False
    for column, (key, label) in zip(metric_columns, metric_keys):
        if key in summary_values:
            found = True
            with column:
                kpi_card(label, f"{summary_values[key]:.4f}", "Validation report", "#548bff")
    if not found:
        st.info("Overall evaluation metrics are unavailable. Run the existing evaluation pipeline to create reports/metrics/overall_evaluation.csv.")

    section_heading("Validation defect distribution", "Positive pixels from the class-wise evaluation report (true positives + false negatives).")
    st.plotly_chart(
        validation_distribution_chart(class_metrics),
        width="stretch",
        config={"displayModeBar": False},
    )
    section_heading("Class-wise validation metrics", "Missing/undefined metric values remain blank; no values are imputed.")
    st.plotly_chart(
        class_metrics_chart(class_metrics),
        width="stretch",
        config={"displayModeBar": False},
    )

    latest = st.session_state.last_inspection
    section_heading("Predicted defect area comparison", "Area percentages from the latest uploaded image; independent class masks may overlap.")
    if latest:
        st.plotly_chart(
            area_comparison_chart(latest["areas"]),
            width="stretch",
            config={"displayModeBar": False},
        )
    else:
        st.info("No inspection has been run in this session, so no predicted-area comparison is available.")

    section_heading("Training history", "Training and validation values are plotted as recorded in reports/metrics/training_history.csv.")
    if history is None:
        st.info("Training history report is not available.")
    else:
        st.plotly_chart(
            training_history_chart(history),
            width="stretch",
            config={"displayModeBar": False},
        )


def render_model_information():
    st.title("Model Information")
    st.caption("Architecture and runtime settings are read from the project backend; reported performance is loaded from reports/metrics.")

    details = [
        ("Architecture", "U-Net"),
        ("Encoder", "ResNet34"),
        ("Encoder pretraining", "ImageNet weights during training"),
        ("Framework", f"PyTorch {torch.__version__}"),
        ("Defect channels", "4 independent sigmoid outputs"),
        ("Model input", f"{INPUT_HEIGHT} × {INPUT_WIDTH} (height × width)"),
        ("Normalization", "ImageNet mean/std after RGB conversion"),
        ("Prediction threshold", f"{PROBABILITY_THRESHOLD:.2f} per class pixel"),
    ]
    columns = st.columns(2, gap="large")
    for index, (label, value) in enumerate(details):
        with columns[index % 2]:
            st.markdown(
                f'<div class="sg-rule"><span class="sg-muted">{label}</span><br>'
                f'<strong>{value}</strong></div>',
                unsafe_allow_html=True,
            )

    checkpoint_column, runtime_column = st.columns(2, gap="large")
    with checkpoint_column:
        section_heading("Checkpoint")
        if MODEL_PATH.is_file():
            st.success(
                f"`{MODEL_PATH.relative_to(ROOT)}` · "
                f"{MODEL_PATH.stat().st_size / (1024 * 1024):.1f} MB"
            )
            st.caption("The checkpoint is loaded with src.models.unet_resnet34.load_model on first inference.")
        else:
            st.error("models/best_model.pth is missing. Inference is unavailable until the trained checkpoint is provided.")
    with runtime_column:
        section_heading("Runtime device")
        st.info(f"Available inference device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
        st.caption("Model loading remains lazy until the first inspection.")

    section_heading("Validation metrics", "Values below are read from reports/metrics/overall_evaluation.csv without recomputation.")
    summary = read_report("overall_evaluation.csv")
    if summary is None:
        st.info("No overall evaluation report is available.")
    else:
        st.dataframe(summary, hide_index=True, width="stretch")

    class_metrics = read_report("class_wise_evaluation.csv")
    if class_metrics is not None:
        section_heading("Class-wise validation report")
        st.dataframe(class_metrics, hide_index=True, width="stretch")
    if st.session_state.model_error:
        st.error(f"Most recent model error: {st.session_state.model_error}")


render_sidebar_brand()
status_text, status_kind = model_status()
st.sidebar.markdown(
    f'<div class="sg-status {"error" if status_kind == "error" else "warn" if status_kind == "warn" else ""}">'
    f'<span class="sg-status-dot"></span>{status_text}</div>',
    unsafe_allow_html=True,
)
st.sidebar.caption("AI-powered inspection · U-Net / ResNet34")
if not st.session_state.model_loaded:
    st.sidebar.caption("Model loads on the first inspection.")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "NAVIGATION",
    [
        "◫  Executive Dashboard",
        "⌕  AI Defect Inspection",
        "◇  Steel Grading",
        "▥  Analytics",
        "⚙  Model Information",
    ],
    label_visibility="collapsed",
)
page_name = page.split("  ", 1)[-1]
st.sidebar.markdown("---")
st.sidebar.caption("SteelGuard AI · Quality Intelligence")

render_header(status_text, status_kind)
if page_name == "Executive Dashboard":
    render_executive_dashboard()
elif page_name == "AI Defect Inspection":
    render_ai_inspection()
elif page_name == "Steel Grading":
    render_grading()
elif page_name == "Analytics":
    render_analytics()
else:
    render_model_information()
