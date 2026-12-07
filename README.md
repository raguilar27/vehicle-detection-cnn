# Vehicle Detection in Road Images Using Deep Learning

This repository contains the code, notebook, configuration, and experiment outputs for a computer vision project that detects **cars, vans, and trucks** in roadway images using **YOLO11n** and the **KITTI 2D Object Detection dataset**.

The project was developed for AAI 521: Applied Computer Vision for AI at the University of San Diego.

## Project Overview

Vehicle detection is an important perception task for autonomous driving, driver-assistance systems, and traffic monitoring. Real roadway scenes are challenging because vehicles may be small, distant, partially occluded, truncated at image boundaries, or visually similar to one another.

This project investigates how different YOLO11n training strategies affect vehicle-detection performance on KITTI road images.

### Research Questions

1. What baseline performance does YOLO11n achieve when trained from scratch on the KITTI vehicle classes?
2. How much does transfer learning from pretrained weights improve precision, recall, F1-score, and mAP?
3. Does enhanced data augmentation improve detection of minority classes and small or distant vehicles?

## Dataset

The project uses the **KITTI 2D Object Detection dataset**, which contains **7,481 labeled road images** collected from a moving vehicle in urban, rural, and highway environments.

The images are generally close to **1242 × 375 pixels**.

The original KITTI labels include multiple object categories, but this project focuses on:

- **Car**
- **Van**
- **Truck**

EDA identified strong class imbalance:

| Class | Annotated Objects | Share of Full Dataset |
|---|---:|---:|
| Car | 28,742 | 70.85% |
| Van | 2,914 | 7.18% |
| Truck | 1,094 | 2.70% |

Car, Van, and Truck together account for **32,750 annotations**.

The project also found that many vehicle boxes are small or distant, making small-object detection an important challenge.

## Exploratory Data Analysis

The notebook performs EDA on:

- image dimensions and aspect ratios
- annotation completeness
- class distribution and imbalance
- objects per image
- bounding-box width, height, and area
- relative object size
- small and distant vehicles
- representative annotated images
- invalid or suspicious labels

These findings were used to guide preprocessing and model evaluation.

## Preprocessing

The preprocessing pipeline:

- retains only Car, Van, and Truck annotations
- validates YOLO bounding-box coordinates
- preserves images without a selected vehicle as negative/background examples
- keeps the split at the image level to prevent data leakage
- preserves minority-class representation across evaluation splits
- creates a YOLO-compatible dataset configuration
- verifies image/label matching and split overlap

The final split contains:

- **5,985 training images**
- **748 validation images**
- **748 held-out test images**

The held-out test set is not used for training, tuning, or model selection.

## Modeling

Three YOLO11n experiments are compared.

### Model 1 — Baseline

YOLO11n trained from scratch with randomly initialized weights. This establishes the baseline performance.

### Model 2 — Transfer Learning

YOLO11n initialized with pretrained weights and fine-tuned on the KITTI vehicle dataset.

### Model 3 — Enhanced Augmentation

A pretrained YOLO11n model fine-tuned with stronger augmentation, including:

- HSV color transformations
- rotation
- translation
- scaling
- shear
- horizontal flipping
- Mosaic
- MixUp

All models use the same architecture, dataset split, image resolution, batch size, epoch limit, and random seed so the experiments can be compared fairly.

## Evaluation Metrics

Model performance is evaluated using:

- Precision
- Recall
- F1-score
- mAP@0.5
- mAP@0.5:0.95
- per-class performance
- confusion matrices
- precision/recall and confidence curves
- qualitative error analysis

## Results

Transfer learning produced the strongest overall performance.

Key results include:

- validation **mAP@0.5:0.95 = 0.753** for the transfer-learning model
- held-out test **mAP@0.5 = 0.937**
- held-out test **F1 ≈ 0.91** at the optimal confidence threshold
- strong improvements over the model trained from scratch, especially for the Van class

The enhanced-augmentation model improved over the baseline but did not outperform the standard transfer-learning model. This suggests that more aggressive augmentation is not automatically better for a fixed forward-facing road-camera dataset.

The main error patterns included:

- small and distant vehicles
- occluded vehicles
- vehicles near image boundaries
- confusion between large cars and vans
- background false positives at low confidence thresholds

## Repository Structure

```text
vehicle-detection-cnn/
├── README.md
├── .gitignore
├── requirements.txt
├── config/
│   └── kitti_vehicle.yaml
├── notebooks/
│   └── vehicle_detection_kitti.ipynb
├── src/
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
├── runs/
│   └── detect/
├── results/
└── report/
```

The complete analysis and modeling workflow is currently contained in the Jupyter notebook. The `src/` directory contains supporting module scaffolds for separating the workflow into reusable components.

## Environment

The project was developed with Python and Ultralytics YOLO. Training was performed with GPU acceleration.

Install the repository dependencies with:

```bash
pip install -r requirements.txt
```

Then open:

```text
notebooks/vehicle_detection_kitti.ipynb
```

The notebook covers dataset access, EDA, preprocessing, model training, validation, held-out test evaluation, and error analysis.

## Reproducibility

A fixed random seed is used for the dataset split and model experiments. The project-specific class names and dataset paths are defined in:

```text
config/kitti_vehicle.yaml
```

Large source datasets and model weights are not intended to be stored directly in the repository.

## Key Takeaway

For this KITTI vehicle-detection task, **transfer learning provided the best balance of accuracy, convergence speed, and minority-class performance**. Enhanced augmentation improved on the scratch baseline but did not surpass the standard transfer-learning model.

## Team Members

Rogelio Aguilar
Nicholson Alforque
Juan Torres Colomina
