
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src.data.rle import build_annotations
from src.data.dataset import SteelDefectDataset
from src.models.unet_resnet34 import load_model


def main():

    root = Path(__file__).resolve().parents[2]

    csv_path = root / "data" / "train.csv"
    image_dir = root / "data" / "train_images"
    model_path = root / "models" / "best_model.pth"

    report_dir = root / "reports" / "metrics"
    report_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            "Trained model not found. Run training first."
        )

    df = pd.read_csv(csv_path, encoding="utf-8-sig")

    annotations = build_annotations(df)

    valid_images = [
        image_id
        for image_id in annotations
        if (image_dir / image_id).is_file()
    ]

    _, val_ids = train_test_split(
        valid_images,
        test_size=0.2,
        random_state=42
    )

    dataset = SteelDefectDataset(
        val_ids,
        annotations,
        image_dir,
        height=256,
        width=800
    )

    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    model = load_model(
        model_path,
        device=device,
        num_classes=4
    )

    counts = {
        "tp": np.zeros(4, dtype=np.float64),
        "fp": np.zeros(4, dtype=np.float64),
        "fn": np.zeros(4, dtype=np.float64),
        "tn": np.zeros(4, dtype=np.float64)
    }

    model.eval()

    with torch.no_grad():

        for images, masks in tqdm(loader, desc="Evaluating"):

            images = images.to(device)

            outputs = model(images)

            predictions = (
                torch.sigmoid(outputs) > 0.5
            ).cpu().numpy().astype(bool)

            targets = masks.numpy().astype(bool)

            for class_index in range(4):

                pred = predictions[:, class_index]
                target = targets[:, class_index]

                counts["tp"][class_index] += np.logical_and(
                    pred, target
                ).sum()

                counts["fp"][class_index] += np.logical_and(
                    pred, ~target
                ).sum()

                counts["fn"][class_index] += np.logical_and(
                    ~pred, target
                ).sum()

                counts["tn"][class_index] += np.logical_and(
                    ~pred, ~target
                ).sum()

    rows = []

    for i in range(4):

        tp = counts["tp"][i]
        fp = counts["fp"][i]
        fn = counts["fn"][i]
        tn = counts["tn"][i]

        dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
        iou = tp / (tp + fp + fn) if tp + fp + fn else np.nan
        precision = tp / (tp + fp) if tp + fp else np.nan
        recall = tp / (tp + fn) if tp + fn else np.nan
        specificity = tn / (tn + fp) if tn + fp else np.nan

        rows.append({
            "ClassId": i + 1,
            "TP": int(tp),
            "FP": int(fp),
            "FN": int(fn),
            "TN": int(tn),
            "Dice": dice,
            "IoU": iou,
            "Precision": precision,
            "Recall": recall,
            "Specificity": specificity
        })

    results = pd.DataFrame(rows)

    results.to_csv(
        report_dir / "class_wise_evaluation.csv",
        index=False
    )

    summary = pd.DataFrame({
        "Metric": ["Mean Dice", "Mean IoU", "Mean Precision", "Mean Recall"],
        "Score": [
            results["Dice"].mean(),
            results["IoU"].mean(),
            results["Precision"].mean(),
            results["Recall"].mean()
        ]
    })

    summary.to_csv(
        report_dir / "overall_evaluation.csv",
        index=False
    )

    print("\nClass-wise Evaluation:")
    print(results.round(4).to_string(index=False))

    print("\nOverall Evaluation:")
    print(summary.round(4).to_string(index=False))

    print("\nEvaluation reports saved successfully!")


if __name__ == "__main__":
    main()
