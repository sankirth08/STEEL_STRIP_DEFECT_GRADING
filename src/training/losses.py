
import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        probabilities = torch.sigmoid(logits)

        probabilities = probabilities.flatten(2)
        targets = targets.flatten(2)

        intersection = (probabilities * targets).sum(dim=2)

        dice = (
            2.0 * intersection + self.smooth
        ) / (
            probabilities.sum(dim=2)
            + targets.sum(dim=2)
            + self.smooth
        )

        return 1.0 - dice.mean()


class CombinedLoss(nn.Module):

    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()

        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):

        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)

        return (
            self.bce_weight * bce_loss
            + self.dice_weight * dice_loss
        )


def calculate_class_metrics(
    predictions,
    targets,
    threshold=0.5
):
    """
    Calculate global pixel-level metrics for four classes.

    predictions: Model logits with shape (N, 4, H, W).
    targets: Binary masks with shape (N, 4, H, W).
    """

    predictions = (
        torch.sigmoid(predictions) > threshold
    )

    targets = targets.bool()

    predictions = predictions.flatten(2)
    targets = targets.flatten(2)

    tp = (predictions & targets).sum(dim=(0, 2)).float()
    fp = (predictions & ~targets).sum(dim=(0, 2)).float()
    fn = (~predictions & targets).sum(dim=(0, 2)).float()
    tn = (~predictions & ~targets).sum(dim=(0, 2)).float()

    epsilon = 1e-7

    dice = (2 * tp) / (2 * tp + fp + fn + epsilon)
    iou = tp / (tp + fp + fn + epsilon)
    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)

    return {
        "dice": dice.cpu().tolist(),
        "iou": iou.cpu().tolist(),
        "precision": precision.cpu().tolist(),
        "recall": recall.cpu().tolist()
    }
