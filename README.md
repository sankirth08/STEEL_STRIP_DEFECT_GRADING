# SteelGuard AI – Steel Strip Defect Detection & Grading

An AI-powered steel surface inspection and quality grading system using deep learning and image segmentation.

## Overview

SteelGuard AI is an intelligent steel strip inspection system designed to detect, segment, analyze, and grade surface defects in steel manufacturing.

The project uses deep learning to identify defects from steel surface images, calculate defect coverage, and generate quality grading recommendations.

## Key Features

- AI-powered steel defect detection.
- Pixel-level defect segmentation.
- Detection of four defect classes.
- Defect area and percentage calculation.
- Automated grading recommendations.
- Interactive Streamlit dashboard.
- Model performance evaluation.
- Visual defect analysis using segmentation masks.

## Technology Stack

- Python
- PyTorch
- U-Net
- ResNet34
- Segmentation Models PyTorch
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Plotly
- Streamlit

## Dataset

**Severstal: Steel Defect Detection**

Source: https://www.kaggle.com/c/severstal-steel-defect-detection

Dataset information:
- Steel surface inspection images.
- Four defect classes.
- Run-Length Encoding (RLE) annotations.
- CSV-based image annotations.

CSV columns:
- ImageId
- ClassId
- EncodedPixels

The dataset is not included in this repository. Users must download it separately from Kaggle.

## Model Architecture

The project uses U-Net with a ResNet34 encoder.

Model configuration:
- Architecture: U-Net
- Encoder: ResNet34
- Input channels: 3
- Output channels: 4
- Pretrained weights: ImageNet
- Loss: Binary Cross-Entropy + Dice Loss
- Optimizer: AdamW

## Project Structure

```text
STEEL_STRIP_DEFECT_GRADING/
│
├── config/
├── data/
│   ├── train_images/
│   ├── test_images/
│   └── train.csv
│
├── dashboard/
│   ├── app.py
│   ├── components.py
│   └── charts.py
│
├── models/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_mask_visualization.ipynb
│   ├── 03_model_experiments.ipynb
│   └── 04_evaluation.ipynb
│
├── reports/
├── src/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   ├── grading/
│   └── deployment/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/sankirth08/STEEL_STRIP_DEFECT_GRADING.git
```

### 2. Navigate to the project

```bash
cd STEEL_STRIP_DEFECT_GRADING
```

### 3. Create virtual environment

```bash
python -m venv .venv
```

### 4. Activate virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Dataset Setup

Download the dataset from Kaggle and arrange it as follows:

```text
data/
├── train_images/
├── test_images/
└── train.csv
```

## Model Training

Run the training pipeline:

```bash
python -m src.training.train --epochs 5 --batch-size 4
```

The trained model will be saved in:

```text
models/best_model.pth
```

## Model Evaluation

Run:

```bash
python -m src.evaluation.evaluate
```

Supported evaluation metrics:

- Dice Score
- Intersection over Union (IoU)
- Precision
- Recall
- Specificity

## Launch Dashboard

Run:

```bash
streamlit run dashboard/app.py
```

Open the local URL displayed in your terminal, usually:

http://localhost:8501

## Steel Grading Decisions

The grading engine generates four possible recommendations:

| Decision | Description |
|---|---|
| SHIP | Meets configured acceptance criteria |
| DOWNGRADE | Suitable for a lower quality grade |
| REWORK | Requires corrective processing |
| HUMAN_REVIEW | Requires manual inspection |

Note: The initial grading thresholds are illustrative and require validation against actual industrial quality standards.

## Future Enhancements

- Real-time steel inspection.
- Industrial camera integration.
- ONNX model deployment.
- Manufacturing system integration.
- Improved grading calibration.
- Human-in-the-loop defect verification.

## Applications

- Steel manufacturing.
- Industrial quality control.
- Automated surface inspection.
- Defect segmentation.
- Steel quality grading.

## Disclaimer

This is an academic and prototype project. Model predictions and grading recommendations require industrial validation before real-world production use.

## Author

**Sankirth08**

GitHub: https://github.com/sankirth08

## License

Dataset usage is subject to the original Kaggle competition terms. Project code licensing should be specified separately.