# Chest X-Ray Pneumonia Classification

A reproducible PyTorch benchmark for binary classification of chest X-ray images as **NORMAL** or **PNEUMONIA**. The project compares a shallow CNN baseline against a ResNet-style architecture, studying the individual and combined contributions of data augmentation, residual connections, and cosine annealing learning rate scheduling.

---

## Problem

Pneumonia is a leading cause of mortality worldwide, and chest X-rays are the primary diagnostic tool. Automated classification can support clinicians by flagging cases for priority review. This project trains deep learning models on a publicly available dataset and rigorously measures the effect of three specific design choices on both accuracy and stability — particularly the tendency of shallow models to catastrophically misclassify the minority (NORMAL) class during training.

---

## Dataset

The [Kaggle Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia/data) dataset is used. The original train/val/test split has inconsistent class ratios and was replaced with a deterministic **80/10/10 re-split** (seed=42). Duplicate images (32 files, 0.55% of total) identified by MD5 hash were removed to prevent data leakage.

| Split | NORMAL | PNEUMONIA | Total | Ratio P/N |
|-------|--------|-----------|-------|-----------|
| Train | 1,264 | 3,403 | 4,667 | 2.69 |
| Val | 157 | 423 | 580 | 2.69 |
| Test | 157 | 420 | 577 | 2.67 |

**Dataset note:** The dataset is not redistributed in this repository. Download it directly from Kaggle using the API (see Quick Start).

---

## Repository Structure

```
xray-classification-benchmark/
│
├── README.md
├── requirements.txt
├── .gitignore
├── train.py                    # CLI entry point for end-to-end training runs
│
├── notebooks/
│   └── analysis.ipynb          # Clean analysis report — imports from src/
│
├── src/
│   ├── __init__.py
│   ├── data.py                 # Dataset class, transforms, dataloaders, class weights
│   ├── model.py                # SimpleModel (baseline) and ImprovedModel (ResNet-style)
│   ├── training.py             # Per-epoch train/validate loops, seed utility, full training loop
│   └── evaluation.py          # Metrics, confusion matrix, training-curve and ablation plots
│
├── data/                       # Place dataset here (not tracked by git)
│   └── chest_xray_dataset_new_split/
│       ├── train/ {NORMAL, PNEUMONIA}
│       ├── val/   {NORMAL, PNEUMONIA}
│       └── test/  {NORMAL, PNEUMONIA}
│
└── results/
    └── figures/                # Plots saved by notebook / CLI runs
```

---

## Quick Start

```bash
# 1. Clone and install dependencies
git clone https://github.com/<your-username>/xray-classification-benchmark.git
cd xray-classification-benchmark
pip install -r requirements.txt

# 2. Download dataset via Kaggle API (requires kaggle.json in ~/.config/kaggle/)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/ --unzip

# 3. Run the data re-split (this is handled by the notebook setup cells,
#    or you can replicate the re-split logic from notebooks/analysis.ipynb §1)

# 4a. Train the baseline model
python train.py --data-dir data/chest_xray_dataset_new_split

# 4b. Train the improved model (all three improvements combined)
python train.py \
    --data-dir data/chest_xray_dataset_new_split \
    --model improved \
    --augment \
    --epochs 25 \
    --scheduler cosine \
    --output-dir results

# 5. Open the analysis notebook
jupyter notebook notebooks/analysis.ipynb
```

---

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | *(required)* | Path to re-split dataset directory containing `train/`, `val/`, `test/` |
| `--batch-size` | `32` | Mini-batch size |
| `--augment` | `False` | Apply random augmentation to training split (flip, rotate, crop, jitter, affine) |
| `--num-workers` | `0` | DataLoader workers; use 0 for Jupyter / MPS |
| `--model` | `baseline` | `baseline` = SimpleModel (~422K params); `improved` = ImprovedModel (~11.2M params) |
| `--epochs` | `20` | Number of training epochs |
| `--lr` | `0.001` | Initial learning rate for Adam |
| `--scheduler` | `none` | `none` = fixed LR; `cosine` = CosineAnnealingLR(T_max=epochs, eta_min=1e-6) |
| `--seed` | `42` | Random seed for reproducibility |
| `--output-dir` | `results` | Directory for checkpoints, metrics JSON, and figures |
| `--run-name` | *(auto)* | Optional prefix for saved file names |

---

## Module Overview

| Module | Responsibility |
|--------|---------------|
| `src/data.py` | `ChestXrayDataset`, transform factories (`get_transforms`), `get_dataloaders`, `get_class_weights` |
| `src/model.py` | `SimpleModel` (4-block CNN baseline), `ResidualBlock`, `ImprovedModel` (ResNet-style) |
| `src/training.py` | `set_seed`, per-epoch `train_epoch` / `validate_epoch`, `run_training` (full loop with LR scheduling and checkpointing) |
| `src/evaluation.py` | `evaluate_model`, `plot_training_curves`, `plot_comparison`, `plot_confusion_matrix`, `plot_ablation_summary` |

---

## Key Results

| Model | Val Acc (best) | Val NORMAL Min | Train Class Gap | Configuration |
|-------|---------------|----------------|-----------------|---------------|
| Baseline | 97.59% (ep 9) | 0.64% | 0.13 pp | SimpleModel, fixed LR, 20 epochs |
| Aug Only | 96.21% (ep 15) | 10.83% | 1.35 pp | +augmentation only |
| ResNet Only | **97.59% (ep 15)** | **73.89%** | 0.26 pp | +architecture only |
| Scheduler Only | 97.41% (ep 17) | 0.00% | 0.43 pp | +scheduler only |
| **Combined** | 97.24% (ep 19) | 17.20% (ep9+: **≥97.45%**) | 0.56 pp | **all three improvements** |

The best combined model checkpoint (epoch 19) achieves **95.67% test accuracy** on the held-out test set (NORMAL: 94.30%, PNEUMONIA: 96.18%, class gap: 1.88 pp).

The three improvements are **synergistic and non-additive**. The ResNet architecture is the dominant single-ablation stability contributor (+73.25 pp val NORMAL floor lift in isolation). The scheduler worsens NORMAL stability when applied alone (0.00% floor vs 0.64% baseline) but prevents the ResNet-only's late-epoch overfitting in the combined model. Together, the three improvements uniquely achieve **sustained late-phase stability**: val NORMAL ≥97.45% from epoch 9 onward across all remaining epochs — something no individual ablation replicates.

---

## Reproducibility

All training runs use `set_seed(42)` which seeds Python `random`, NumPy, and PyTorch (CPU + all CUDA devices). The data re-split also uses seed 42, keeping the entire pipeline on a single, consistent seed. Results were obtained on Apple Silicon (MPS) and NVIDIA CUDA GPUs; minor floating-point differences across hardware are expected. No pretrained weights are used.

---

## References

1. Mooney, P. (2018). *Chest X-Ray Images (Pneumonia)*. Kaggle.
2. He et al. (2016). Deep Residual Learning for Image Recognition. *CVPR 2016*. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
3. Ioffe & Szegedy (2015). Batch Normalization. *ICML 2015*. [arXiv:1502.03167](https://arxiv.org/abs/1502.03167)
4. Loshchilov & Hutter (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *ICLR 2017*. [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)
5. Kingma & Ba (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*. [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
6. Srivastava et al. (2014). Dropout. *JMLR*, 15(1), 1929–1958.
