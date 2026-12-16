
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm

from src.data.rle import build_annotations
from src.data.dataset import SteelDefectDataset
from src.models.unet_resnet34 import build_model
from src.training.losses import CombinedLoss, calculate_class_metrics


def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):

    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_batches = 0

    metric_totals = {
        key: np.zeros(4, dtype=np.float64)
        for key in ["dice", "iou", "precision", "recall"]
    }

    context = torch.enable_grad() if training else torch.no_grad()

    with context:

        for images, masks in tqdm(
            loader,
            desc="Training" if training else "Validation"
        ):

            images = images.to(device)
            masks = masks.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, masks)

            if training:
                loss.backward()
                optimizer.step()

            metrics = calculate_class_metrics(outputs.detach(), masks)

            for key in metric_totals:
                metric_totals[key] += np.array(metrics[key])

            total_loss += loss.item()
            total_batches += 1

    if total_batches == 0:
        raise RuntimeError("DataLoader is empty.")

    average_metrics = {
        key: (value / total_batches).tolist()
        for key, value in metric_totals.items()
    }

    return total_loss / total_batches, average_metrics


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()

    set_seed(args.seed)

    root = Path(__file__).resolve().parents[2]

    csv_path = root / "data" / "train.csv"
    image_dir = root / "data" / "train_images"

    model_dir = root / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    dataframe = pd.read_csv(csv_path, encoding="utf-8-sig")

    annotations = build_annotations(dataframe)

    valid_images = [
        image_id
        for image_id in annotations
        if (image_dir / image_id).is_file()
    ]

    if len(valid_images) < 2:
        raise ValueError("Not enough annotated images for training.")

    train_ids, val_ids = train_test_split(
        valid_images,
        test_size=0.2,
        random_state=args.seed
    )

    print("Training images:", len(train_ids))
    print("Validation images:", len(val_ids))

    train_dataset = SteelDefectDataset(
        train_ids,
        annotations,
        image_dir,
        args.height,
        args.width
    )

    val_dataset = SteelDefectDataset(
        val_ids,
        annotations,
        image_dir,
        args.height,
        args.width
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    model = build_model(
        num_classes=4,
        encoder_weights="imagenet"
    ).to(device)

    criterion = CombinedLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_val_loss = float("inf")
    history = []

    for epoch in range(args.epochs):

        print(f"\nEpoch {epoch + 1}/{args.epochs}")

        train_loss, train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer
        )

        val_loss, val_metrics = run_epoch(
            model, val_loader, criterion, device
        )

        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")

        for class_index in range(4):
            print(
                f"Class {class_index + 1}: "
                f"Validation Dice={val_metrics['dice'][class_index]:.4f}, "
                f"Recall={val_metrics['recall'][class_index]:.4f}"
            )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_dice": np.mean(train_metrics["dice"]),
            "val_dice": np.mean(val_metrics["dice"])
        })

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                model_dir / "best_model.pth"
            )

            print("Best model checkpoint saved.")

    reports_dir = root / "reports" / "metrics"
    reports_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(history).to_csv(
        reports_dir / "training_history.csv",
        index=False
    )

    print("\nTraining completed.")
    print("Best model:", model_dir / "best_model.pth")


if __name__ == "__main__":
    main()
