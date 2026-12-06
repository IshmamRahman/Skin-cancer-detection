# Knowing When to Refer: Uncertainty-Aware Skin Cancer Triage

A deep learning system that classifies dermoscopic skin lesion images as **benign** or **malignant**, and knows when it is **not sure**. Instead of forcing an answer on every image, it gives one of three outputs:

| Output | Meaning |
|---|---|
| ✅ **Benign** | Confident the lesion is benign |
| ⚠️ **Malignant** | Confident the lesion is malignant |
| 🩺 **Refer** | Uncertain, so the case is sent to a dermatologist for review |

Uncertain cases are routed to a human, and a statistical guarantee bounds the error rate of the cases the model reports automatically.

## How It Works

```
Dermoscopic image
   → Resize 224×224, ImageNet normalisation, 4-view test-time augmentation (flips)
   → Three pretrained backbones: ConvNeXt-Tiny · MaxViT-Tiny · Swin-Tiny
   → Soft-computing fusion of the three predictions (weights tuned by differential evolution)
   → Fuzzy triage: confidence + model disagreement → "defer degree"
   → Conformal risk control: cut-off decides report automatically vs refer
   → Benign / Malignant / Refer
```

### 1. Data and leakage-free splits
- **Dataset:** [HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) dermoscopic images, mapped to a binary task: melanoma (`mel`), basal cell carcinoma (`bcc`) and actinic keratosis (`akiec`) as **malignant**, all other classes as **benign**.
- **Lesion-level splits** (70% train / 15% validation / 15% test), stratified by class, so images of the same lesion never appear in both training and testing. Zero overlap is checked with assertions.

### 2. Training three backbones
- **Models:** ConvNeXt-Tiny, MaxViT-Tiny and Swin-Tiny, pretrained on ImageNet (via `timm`) with a dropout + linear head.
- **Class imbalance:** weighted random sampling and **focal loss**.
- **Augmentation:** flips, 90° rotations, colour jitter and random erasing.
- **Training:** AdamW with different learning rates for backbone and head, cosine learning-rate schedule, gradient clipping, **EMA (exponential moving average) weights**, and early stopping on validation AUROC.

### 3. Ensemble fusion
- Test-time augmentation averages predictions over 4 flipped views of each image.
- Fusion methods compared: simple average, AUROC-weighted average, logistic-regression stacking, a **Choquet integral** with a Sugeno fuzzy measure, and a weighted mean optimised by **differential evolution**. The fusion is selected on validation data only.
- **Temperature scaling** calibrates the probabilities (checked with ECE, Brier score and NLL, plus a reliability diagram).

### 4. Fuzzy triage and conformal risk control
- A zero-order **Takagi–Sugeno fuzzy inference system** combines prediction confidence and disagreement between the three models into a *defer degree*. Its rule base is adapted with **differential evolution**.
- A **Learn-then-Test conformal** procedure (Clopper–Pearson bounds, α = 0.10, δ = 0.05) picks the cut-off between "report automatically" and "refer", bounding the error rate of automatically reported cases.

### 5. Evaluation and explainability
- ROC curves, confusion matrices, model comparison, risk–coverage curves, a coverage sweep and clinical operating points
- 95% **bootstrap confidence intervals** and **DeLong tests** for AUROC comparisons
- **Grad-CAM** heatmaps showing which image regions drove each prediction
- **External validation** on the [PH2 dataset](https://www.kaggle.com/datasets/spacesurfer/ph2-dataset), images the models never saw during training

### 6. Deployment
The final cell packages the trained weights and a `deploy_config.json`, and exports a standalone `inference.py` module that returns benign / malignant / refer for a new image.

## Results

<!-- Add your final numbers from the notebook run here, for example:
| Metric | Value |
|---|---|
| Test AUROC (ensemble) | 0.xx |
| Accuracy | xx% |
| Coverage at the conformal operating point | xx% |
| Selective accuracy | xx% |
| PH2 external AUROC | 0.xx |
-->
*Results tables and figures are generated when the notebook runs (saved to `figures/`).*

## Tech Stack

Python · PyTorch · timm · torchvision · scikit-learn · SciPy · NumPy · pandas · Matplotlib · seaborn · pytorch-grad-cam · Kaggle (GPU)

## How to Run

1. Open the notebook on [Kaggle](https://www.kaggle.com) and add the input datasets:
   - HAM10000: `kmader/skin-cancer-mnist-ham10000`
   - PH2: `spacesurfer/ph2-dataset`
2. Turn on **GPU (T4)** and **Internet**.
3. Click **Run All**. Training takes several hours. To skip it, attach a previous output of this notebook as an input and saved weights are reused.

## Files

| File | Description |
|---|---|
| `skin_cancer_detection.ipynb` | Full pipeline: data splits, training, fusion, fuzzy triage, conformal control, evaluation, external validation and export |

> **Note:** if GitHub can't preview the notebook, download it and open it in Jupyter, Kaggle or Google Colab.

## Disclaimer

This is a research and educational project. It is **not a medical device** and must not be used for diagnosis. Always consult a qualified dermatologist.

## Author

**Ishmam Rahman Shuhan**
[Portfolio](https://ishmamrahman.github.io) · [LinkedIn](https://www.linkedin.com/in/ishmam-rahman-shuhan) · [GitHub](https://github.com/IshmamRahman)
