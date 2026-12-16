
import torch
import segmentation_models_pytorch as smp


def build_model(
    num_classes=4,
    encoder_weights="imagenet"
):
    """
    Build U-Net with a ResNet34 encoder.

    Input:
        RGB image with 3 channels.

    Output:
        Four independent defect segmentation channels.
    """

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=num_classes,
        activation=None
    )

    return model


def load_model(
    checkpoint_path,
    device=None,
    num_classes=4
):
    """
    Load a trained U-Net ResNet34 checkpoint.

    Supports state_dict checkpoints saved by train.py
    and the earlier Notebook 03.
    """

    if device is None:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    model = build_model(
        num_classes=num_classes,
        encoder_weights=None
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)

    model = model.to(device)
    model.eval()

    return model
