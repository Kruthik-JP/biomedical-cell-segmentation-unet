<<<<<<< HEAD
# AI-Based Cell Segmentation and Morphological Analysis using U-Net

[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)
[![Linter](https://img.shields.io/badge/linter-ruff-red.svg)](https://github.com/astral-sh/ruff)
[![Static Typing](https://img.shields.io/badge/types-mypy-blue.svg)](http://mypy-lang.org/)

An enterprise-grade computer vision and machine learning platform designed to automate high-throughput cell segmentation and physical morphometric profiling from multi-modal microscopy images. Built around a multi-task U-Net architecture, this system performs pixel-level semantic detection, boundary contour tracking, and object center distance regression to segment touching cells. It extracts calibrated physical statistics (area, aspect ratio, circularity) suitable for clinical diagnostics and drug screening.

---

## Table of Contents
1. [Overview & Biological Motivation](#overview--biological-motivation)
2. [Key Features](#key-features)
3. [System Architecture](#system-architecture)
4. [Technology Stack](#technology-stack)
5. [Dataset & Data Management](#dataset--data-management)
6. [Repository Directory Structure](#repository-directory-structure)
7. [Installation & Setup](#installation--setup)
8. [Usage Workflows](#usage-workflows)
9. [Evaluation Strategy](#evaluation-strategy)
10. [Development Roadmap](#development-roadmap)
11. [License](#license)
12. [Acknowledgements](#acknowledgements)

---

## Overview & Biological Motivation

In cell biology and pharmacology, quantifying spatial distribution, cell proliferation, and morphological properties is fundamental to understanding disease mechanisms and verifying therapeutic treatments. For example:
*   **Oncology**: Identifying nuclear shape variations (mitotic index, circularity degradation) to classify cancer grading in digital pathology slides.
*   **High-Content Screening (HCS)**: Quantifying morphological profiling changes across thousands of compound wells to analyze drug efficacy and toxic mechanisms of action.

Manual tracing is slow, subjective, and highly prone to inter-observer variability. This system replaces manual operations with an automated, reproducible machine learning pipeline. It resolves the classic challenge of segmenting touching cells in dense clusters by predicting multiple target maps (semantic masks, boundary contours, and distance transformations) and resolving boundaries using marker-controlled watershed segmentation.

---

## Key Features

*   **Multi-Task Segmentation Head**: Predicts semantic probability (cell vs. background), cell boundaries (contour separation), and Euclidean distance transforms (centroid markers) in parallel.
*   **Overlapping Tile-Based Inference**: Divides large-scale microscope fields into manageable tiles and stitches predictions using 2D Hann window blending to eliminate seam artifacts.
*   **Calibrated Morphometrics**: Extracts physical parameters (Area in $\mu m^2$, Perimeter, Circularity, Solidity, Eccentricity) using scikit-image, calibrated dynamically from OME-TIFF metadata.
*   **Production Deployment**: Compiles PyTorch weights to ONNX Runtime for optimized inference, served via a FastAPI backend and displayed through an interactive Streamlit UI.
*   **MLOps Ready**: Integrated with Data Version Control (DVC) for dataset tracking, MLflow for experiment tracking, and Hydra for hierarchical configurations.

---

## System Architecture

The following diagram illustrates the path from raw multi-channel microscopy images to the final morphometric outputs:

```
[ Raw TIFF / PNG ]
        │
        ▼
[ Ingestion & Metadata ] ──(Extract physical scaling)──┐
        │                                             │
        ▼                                             │
[ Normalization & CLAHE ]                             │
        │                                             │
        ▼                                             │
[ Overlapping Tile Splitter ]                         │
        │                                             │
        ▼                                             │
[ ONNX Multi-Task Inference ]                         │
        │                                             │
        ▼                                             │
[ Hann Window Stitcher ]                              │
        │                                             │
        ▼                                             │
[ Watershed Instance Separator ]                      │
        │                                             │
        ▼                                             │
[ Morphology Feature Engine ] <───────────────────────┘
        │
        ├──────────────────────────┐
        ▼                          ▼
[ Parquet Morphometry ]    [ Interactive Streamlit Dashboard ]
```

---

## Technology Stack

*   **Core**: Python 3.11+, NumPy, Pandas, SciPy.
*   **Computer Vision**: OpenCV, Scikit-Image, Pillow.
*   **Deep Learning**: PyTorch, PyTorch Lightning.
*   **Augmentation**: Albumentations (geometric & photometric transforms).
*   **Inference Compile**: ONNX, ONNX Runtime (CPU/GPU).
*   **API & UI**: FastAPI, Uvicorn, Streamlit.
*   **Experiment Tracking**: MLflow, TensorBoard.
*   **Quality Assurance**: pytest, pytest-cov, Ruff, Black, Mypy.

---

## Dataset & Data Management

This project uses the **Data Science Bowl 2018 (BBBC038)** dataset as its benchmark. This dataset provides a highly challenging combination of imaging modalities:
*   **Fluorescence**: Bright nuclei on a dark background.
*   **Brightfield Histopathology**: Stained tissue sections from multiple organs.
*   **In-Vitro Cell Monolayers**: Diverse cell lines captured under variable illumination.

Raw data and checkpoints are managed using **DVC** (Data Version Control) to keep large binaries out of Git.

To retrieve the dataset:
```bash
dvc pull
```

---

## Repository Directory Structure

```
cell-segmentation-unet/
├── configs/                  # Hierarchical YAML configuration files
├── data/                     # Excluded from Git; managed via DVC
│   ├── raw/                  # Original unprocessed dataset
│   └── processed/            # Target maps (semantic, boundary, distance)
├── models/                   # Model registry and checkpoints (git-ignored)
├── src/                      # Source package directory
│   ├── data/                 # Data loading and preprocessing pipelines
│   ├── training/             # PyTorch training execution modules
│   ├── models/               # U-Net architecture definitions
│   ├── inference/            # Tiled inference and watershed stitching
│   ├── analysis/             # Scikit-image morphological calculation
│   └── utils/                # Logging, constants, and paths
├── tests/                    # Unit and integration test suites
├── pyproject.toml            # Project build & tools configuration
├── requirements.txt          # Pinned project dependencies
└── README.md                 # Project presentation
```

---

## Installation & Setup

1.  **Clone the Repository**:
    ```bash
    git clone https://github.com/biomedical-ai/cell-segmentation-unet.git
    cd cell-segmentation-unet
    ```

2.  **Create and Activate Virtual Environment**:
    ```bash
    python -m venv .venv
    # Windows:
    .venv\Scripts\activate
    # macOS/Linux:
    source .venv/bin/activate
    ```

3.  **Install Package and Dependencies**:
    ```bash
    python -m pip install --upgrade pip
    pip install -e .[dev]
    ```

---

## Usage Workflows

### 1. Preprocessing and Target Generation
Generate semantic, boundary, and distance maps from raw masks:
```bash
python src/data/preprocessors.py --config configs/data/dsb2018_config.yaml
```

### 2. Model Training
Train the multi-task U-Net model and log parameters to MLflow:
```bash
python src/training/train.py --config configs/train/default_train.yaml
```

### 3. Tiled Inference & Instance Analysis
Segment cells in high-resolution images and export morphometric outputs:
```bash
python src/inference/predictor.py --input data/raw/sample_cell.tiff --output outputs/predictions/
```

### 4. Run the Streamlit Dashboard UI
Launch the interactive visual verification client:
```bash
streamlit run app.py
```

---

## Evaluation Strategy

Model performance is evaluated across three categories:

1.  **Pixel-Level Overlap**: Dice Similarity Coefficient (DSC) and Jaccard Index (IoU).
2.  **Object-Level Instance Separation**: Mean Average Precision ($mAP$) calculated across matching IoU thresholds from $0.5$ to $0.95$ (step 0.05).
3.  **Morphological Concordance**: Bland-Altman bias limits of agreement and Pearson correlation coefficient ($r$) matching automated measurements with manual expert tracings.

---

## Development Roadmap

*   **Milestone 1**: Data ingestion, channel normalization, and target map generation. (Completed)
*   **Milestone 2**: Multi-task U-Net module implementation and training workflow.
*   **Milestone 3**: Tiled inference engine, Hann window blending, and watershed post-processing.
*   **Milestone 4**: Quality control dashboard, metrics validation, and outlier flagging.
*   **Milestone 5**: FastAPI deployment, ONNX optimization, and containerization.

---

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgements

*   Broad Institute Bioimage Benchmark Collection (BBBC) for the BBBC038 dataset.
*   U-Net: Convolutional Networks for Biomedical Image Segmentation (Ronneberger et al., 2015).
=======
# biomedical-cell-segmentation-unet
Production-ready biomedical cell segmentation and morphological analysis pipeline using U-Net, PyTorch, OpenCV, Albumentations, and Watershed segmentation with quantitative feature extraction and scientific visualization.
>>>>>>> b1fc116214ab9df8fbd0505e56b15bd1afa97b77
