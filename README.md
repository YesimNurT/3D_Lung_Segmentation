# 3D Lung Segmentation with an Attention Residual U-Net

> Voxel-level lung segmentation from volumetric CT scans, trained with a weighted Dice/IoU loss to handle severe class imbalance.

![Dice](https://img.shields.io/badge/Test%20Dice-0.883-success?style=flat-square)
![IoU](https://img.shields.io/badge/Test%20IoU-0.791-success?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Medical Imaging](https://img.shields.io/badge/domain-Medical%20Imaging-2C5777)

<p align="center"><img src="assets/result.png" width="650"/></p>

## Overview
Automatic 3D segmentation of lungs from CT volumes, a key step for diagnosis, treatment planning,
and lung-function quantification. The pipeline loads NIfTI CT/mask pairs, applies HU windowing and
resampling, augments the data in 3D, and trains a volumetric encoder–decoder with attention gates.
A weighted loss addresses the ~9:1 background-to-foreground imbalance.

## Results
| Metric | Test score |
|--------|-----------|
| Dice (DSC) | **0.883** |
| IoU | **0.791** |

## Approach
- **Model:** Attention Residual 3D U-Net (residual blocks, attention gates on skip connections, LayerNorm, dropout, L2 regularization).
- **Loss:** Weighted Dice + IoU (foreground-weighted to counter imbalance).
- **Training:** Adam (lr tuned via grid search), `ReduceLROnPlateau`, `ModelCheckpoint`.
- **Augmentation:** 3D rotation, affine, and elastic deformation via a custom Keras `Sequence`.

## Dataset
**LCTSC** (Lung CT Segmentation Challenge) — 60 patient volumes (`ct.nii.gz` + `lung.nii.gz`),
resampled to 64×64×64 voxels, split 80/10/10.

## Tech stack
TensorFlow/Keras · nibabel · SciPy · NumPy · scikit-learn · Google Colab (GPU)

## Repository structure
```
3d_lung_segmentation_project.ipynb   # full pipeline: load → preprocess → train → evaluate
report.tex                           # LaTeX report
README.md
```

## How to run
1. Open `3d_lung_segmentation_project.ipynb` in Google Colab with a GPU runtime.
2. Point the data paths to your LCTSC NIfTI files.
3. Run all cells to preprocess, train, and evaluate.

## Authors
Yeşim Nur Tortop · Ediz Karaali · Buse Ercik
