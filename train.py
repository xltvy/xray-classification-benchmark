"""
train.py — CLI entry point for end-to-end reproducible training runs.

Usage
-----
Baseline (SimpleModel, no augmentation, fixed LR):
    python train.py --data-dir data/chest_xray_dataset_new_split

Improved (ImprovedModel, augmentation, cosine annealing LR):
    python train.py \\
        --data-dir data/chest_xray_dataset_new_split \\
        --model improved \\
        --augment \\
        --epochs 25 \\
        --scheduler cosine \\
        --output-dir results

See ``python train.py --help`` for the full flag listing.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn as nn
import torch.optim as optim

# Ensure src/ is on the path when this script is run from the project root
sys.path.insert(0, os.path.dirname(__file__))

from src.data import get_class_weights, get_dataloaders
from src.evaluation import (
    evaluate_model,
    plot_confusion_matrix,
    plot_training_curves,
)
from src.model import ImprovedModel, SimpleModel
from src.training import run_training, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a chest X-ray classifier (NORMAL vs PNEUMONIA).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Data ──────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--data-dir", type=str, required=True,
        help="Path to the re-split dataset directory containing "
             "train/, val/, and test/ sub-folders.",
    )
    parser.add_argument(
        "--batch-size", type=int, default=32,
        help="Mini-batch size.",
    )
    parser.add_argument(
        "--augment", action="store_true",
        help="Apply random augmentation to the training split "
             "(Improvement 1: flip, rotate, crop, jitter, affine).",
    )
    parser.add_argument(
        "--num-workers", type=int, default=0,
        help="DataLoader worker processes.  Use 0 for Jupyter / MPS.",
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--model", type=str, default="baseline",
        choices=["baseline", "improved"],
        help="'baseline' = SimpleModel (4-block CNN, ~422 K params); "
             "'improved' = ImprovedModel (ResNet-style, ~11.2 M params).",
    )

    # ── Training ──────────────────────────────────────────────────────────────
    parser.add_argument(
        "--epochs", type=int, default=20,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-3,
        help="Initial learning rate for Adam.",
    )
    parser.add_argument(
        "--scheduler", type=str, default="none",
        choices=["none", "cosine"],
        help="'none' = fixed LR (baseline); "
             "'cosine' = CosineAnnealingLR(T_max=epochs, eta_min=1e-6) "
             "(Improvement 3).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for reproducibility.",
    )

    # ── Output ────────────────────────────────────────────────────────────────
    parser.add_argument(
        "--output-dir", type=str, default="results",
        help="Directory where checkpoints, metrics JSON, and figures are saved.",
    )
    parser.add_argument(
        "--run-name", type=str, default=None,
        help="Optional name for this run (used as prefix for saved files).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Setup ─────────────────────────────────────────────────────────────────
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)
    figures_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)

    run_prefix = args.run_name or f"{args.model}_aug{int(args.augment)}_sched{args.scheduler}"

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = get_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        augment=args.augment,
        num_workers=args.num_workers,
    )
    print(
        f"Dataset: {len(train_loader.dataset)} train | "
        f"{len(val_loader.dataset)} val | "
        f"{len(test_loader.dataset)} test"
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    if args.model == "baseline":
        model = SimpleModel(num_classes=2).to(device)
    else:
        model = ImprovedModel(num_classes=2).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {model.__class__.__name__}  ({n_params:,} trainable parameters)")

    # ── Loss: class-weighted CrossEntropy to handle the ~2.7:1 imbalance ─────
    class_weights = get_class_weights(train_loader.dataset, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print(f"Class weights: NORMAL={class_weights[0]:.4f}, PNEUMONIA={class_weights[1]:.4f}")

    # ── Optimiser & scheduler ─────────────────────────────────────────────────
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    scheduler = None
    if args.scheduler == "cosine":
        # CosineAnnealingLR reduces LR from initial value to eta_min following
        # a cosine curve over T_max epochs.  The same configuration used in
        # Q4 (T_max=num_epochs, eta_min=1e-6) enabled smooth convergence in
        # the complex augmented + deep-network optimisation landscape.
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-6
        )

    # ── Training ──────────────────────────────────────────────────────────────
    checkpoint_path = os.path.join(args.output_dir, f"{run_prefix}_best.pth")
    history = run_training(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=args.epochs,
        device=device,
        scheduler=scheduler,
        save_path=checkpoint_path,
    )

    # ── Plot training curves ──────────────────────────────────────────────────
    curves_path = os.path.join(figures_dir, f"{run_prefix}_training_curves.png")
    plot_training_curves(
        history,
        title=f"Training Curves — {run_prefix}",
        save_path=curves_path,
    )
    print(f"Training curves saved: {curves_path}")

    # ── Final evaluation on the test set ──────────────────────────────────────
    print("\nLoading best checkpoint for test evaluation...")
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    results = evaluate_model(model, test_loader, device)
    print("\n=== TEST SET RESULTS ===")
    print(f"  Overall Accuracy : {results['accuracy']:.4f}")
    print(f"  NORMAL Accuracy  : {results['normal_accuracy']:.4f}")
    print(f"  PNEUMONIA Accuracy: {results['pneumonia_accuracy']:.4f}")
    print(f"\nClassification Report:\n{results['report']}")

    # Confusion matrix figure
    cm_path = os.path.join(figures_dir, f"{run_prefix}_confusion_matrix.png")
    plot_confusion_matrix(
        results["confusion_matrix"],
        title=f"Confusion Matrix — {run_prefix}",
        save_path=cm_path,
    )
    print(f"Confusion matrix saved: {cm_path}")

    # ── Save metrics to JSON ───────────────────────────────────────────────────
    metrics = {
        "run_name": run_prefix,
        "model": args.model,
        "augment": args.augment,
        "scheduler": args.scheduler,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "test_accuracy": results["accuracy"],
        "test_normal_accuracy": results["normal_accuracy"],
        "test_pneumonia_accuracy": results["pneumonia_accuracy"],
        "best_val_acc": max(history["val_acc"]),
        "best_val_epoch": int(history["val_acc"].index(max(history["val_acc"])) + 1),
        "val_normal_min": min(history["val_normal"]),
    }
    metrics_path = os.path.join(args.output_dir, f"{run_prefix}_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()
