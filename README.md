# Oil Palm Fresh Fruit Bunch (FFB) Ripeness Classification with EfficientNetV2-S and Grad-CAM

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Inference%20API-009688.svg)](https://fastapi.tiangolo.com/)
[![Vercel](https://img.shields.io/badge/Vercel-Frontend-000000.svg)](https://vercel.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Computer Vision system for automated 6-class maturity grading of Oil Palm Fresh Fruit Bunches (FFB). The pipeline combines **EfficientNetV2-S** transfer learning, **Two-Phase Fine-Tuning** with discriminative learning rates, **Focal Loss** for class imbalance mitigation, **Grad-CAM** visual explainability, and a decoupled **FastAPI + Vercel** deployment architecture.

---

## Problem Statement and Industry Context

At Palm Oil Mills (PKS), maturity grading of incoming Fresh Fruit Bunches is still predominantly conducted through manual visual inspection. Manual sorting introduces subjectivity and operator fatigue, which directly impacts mill extraction efficiency and Crude Palm Oil (CPO) quality:

1. **Unripe and Underripe Bunches:** Contain incomplete oil formation, lowering overall Oil Extraction Rate (OER).
2. **Overripe and Rotten Bunches:** Trigger enzymatic hydrolysis that raises Free Fatty Acid (FFA) levels above commercial export thresholds (< 5%).
3. **Empty Bunches:** Absorb oil during sterilization and increase processing overhead.

This project provides an automated, objective, and visually interpretable grading solution suitable for integration into digital sorting workflows.

---

## Dataset and Target Classes

The dataset consists of labeled oil palm bunch images organized into 6 standard commercial maturity classes:

| Class | Visual Characteristics | Mill Quality Implication |
| :--- | :--- | :--- |
| `empty_bunch` | Stalk without attached fruitlets | Non-productive biomass |
| `overripe` | Dark reddish-black with extensive loose fruit detachment | High FFA risk; requires immediate milling |
| `ripe` | Bright orange-red fruitlets with optimal detachment | Ideal fraction for maximum CPO yield |
| `rotten` | Dark, soft, decaying or mold-affected texture | Severe quality degradation; reject line |
| `underripe` | Yellow-orange with dark unripe patches | Sub-optimal oil content |
| `unripe` | Deep purplish-black or greenish hard fruitlets | Minimal oil yield; subject to quality penalty |

**Split Summary and Data Integrity:**
- **Training Set:** 2,099 images (augmented dynamically during training + minority augmentation)
- **Validation Set:** 470 images
- **Test Set (Unseen):** 455 images
- **Leakage Verification:** Confirmed zero file overlap across Train, Validation, and Test splits.

---

## Methodology and Architecture

```text
Input Image (224 x 224 x 3)
          |
          v
EfficientNetV2-S Backbone (Pretrained ImageNet-21k, 1280-dim output)
          |
          v
Custom Classification Head:
Dropout(0.4) -> Linear(256) -> BatchNorm1d -> ReLU -> Linear(6)
          |
          v
6-Class Probabilities + Grad-CAM Spatial Attribution
```

1. **Two-Phase Transfer Learning:**
   - **Phase 1 (Feature Extraction):** Pretrained backbone frozen for 12 epochs; only the custom classification head is trained using `OneCycleLR` (max LR = 1e-3).
   - **Phase 2 (Fine-Tuning):** All layers unfrozen with **Discriminative Learning Rates** (backbone LR = 1e-5, head LR = 1e-4) and `CosineAnnealingLR` scheduling with Early Stopping (best checkpoint selected at epoch 27 with 78.51% Validation Accuracy and 0.7288 Validation Macro F1).
2. **Class Imbalance and Overfitting Mitigation:**
   - **Focal Loss** (gamma = 2.0, label smoothing = 0.1) combined with square-root smoothed class weights to prevent gradient instability on rare classes.
   - Dynamic training augmentations (`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomVerticalFlip`, `RandomRotation`, `ColorJitter`).
3. **Explainable AI (Grad-CAM):**
   - Computes target-class gradients against the final convolutional block (`backbone.blocks[-1][-1]`) to confirm predictions rely on fruitlet coloration and bunch texture rather than background artifacts.

---

## Evaluation Results (Unseen Test Set)

Performance was benchmarked on 455 unseen test images against a fairly trained hybrid **CNN Feature Extractor + SVM** baseline (trained strictly on training split features without validation leakage):

| Evaluation Metric | EfficientNetV2-S (Proposed) | SVM Baseline | Improvement |
| :--- | :---: | :---: | :---: |
| **Accuracy** | **76.48%** | 62.86% | **+13.63%** |
| **Macro F1-Score** | **0.7568** | 0.5244 | **+23.25%** |
| **Micro F1-Score** | **0.7648** | 0.6286 | **+13.63%** |
| **Cohen's Kappa** | **0.6912** | 0.4887 | **+0.2024** |

### Per-Class Breakdown (EfficientNetV2-S)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `empty_bunch` | 0.73 | **1.00** | 0.84 | 32 |
| `overripe` | **1.00** | 0.79 | 0.88 | 63 |
| `ripe` | 0.87 | 0.69 | 0.77 | 169 |
| `rotten` | 0.69 | 0.69 | 0.69 | 29 |
| `underripe` | 0.73 | 0.77 | 0.75 | 139 |
| `unripe` | 0.43 | **1.00** | 0.61 | 23 |

**Key Findings:**
- On the minority `rotten` class, the SVM baseline achieved only 10.34% recall, whereas EfficientNetV2-S increased detection recall to **68.97%** (F1-Score 0.69).
- Critical sorting classes `unripe` and `empty_bunch` achieved **100% recall**, preventing unripe bunches from entering the milling line undetected.

---

## Repository Structure

```text
.
├── api/
│   ├── Dockerfile                            # Container specification for Hugging Face Spaces / cloud deployment
│   ├── main.py                               # FastAPI inference server (/health, /predict)
│   ├── model.py                              # EfficientNetV2-S architecture and Grad-CAM attribution engine
│   └── requirements.txt                      # Backend Python dependencies
├── notebooks/
│   └── palm_ripeness_efficientnetv2.ipynb    # Full training, EDA, evaluation, and XAI experiment notebook
├── web/
│   ├── index.html                            # Static frontend interface for Vercel deployment
│   ├── styles.css                            # Dark-indigo glassmorphic theme and responsive layout
│   ├── app.js                                # Client-side upload, FastAPI integration, and preview mode
│   └── vercel.json                           # Vercel static deployment configuration
├── .gitignore                                # Excludes datasets, weights, local reports, and cache files
└── README.md                                 # Project documentation
```

---

## Local Setup and Deployment

### 1. Run Inference API Locally (FastAPI)

Place your trained weights (`best_phase2.pth`) inside `api/`, then run:

```bash
cd api
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 7860 --reload
```

API endpoints:
- `GET http://localhost:7860/health`
- `POST http://localhost:7860/predict` (multipart form-data with image `file`)

### 2. Run Web Frontend Locally

Open `web/index.html` using any static file server (e.g., VS Code Live Server or Python HTTP server):

```bash
cd web
python -m http.server 3000
```

Visit `http://localhost:3000` and enter `http://localhost:7860/predict` in the Inference API Endpoint bar to run live predictions with Grad-CAM overlays.

### 3. Production Deployment (Vercel + Hugging Face Spaces)

Because PyTorch exceeds Vercel's 250 MB serverless bundle limit, the application uses a decoupled production architecture:
- **Frontend (`web/`):** Deploy directly to **Vercel** by setting the project Root Directory to `web`.
- **Backend (`api/`):** Deploy as a Docker Space on **Hugging Face Spaces** (free 16 GB RAM CPU tier), upload `best_phase2.pth`, and connect the Space's `/predict` URL to the Vercel frontend.
