"""
src/training.py — Training and validation loops.

Responsibilities
----------------
* set_seed         – Sets random seeds for Python, NumPy, and PyTorch.
* train_epoch      – Runs one training epoch; returns loss, accuracy, and
                     per-class accuracy for both classes.
* validate_epoch   – Runs one validation/test epoch (no_grad); same returns.

Design decisions preserved from the original notebook
------------------------------------------------------
* Per-class accuracy is tracked every epoch to monitor the minority-class
  (NORMAL) learning trajectory, which was the primary indicator of model
  instability in the baseline.
* Loss is averaged per batch (running_loss / len(loader)) rather than per
  sample, consistent with the improved training loop introduced in Q4.
* The training loop steps the LR scheduler *after* the validation pass,
  at the end of each epoch — the standard placement for epoch-level schedulers
  such as CosineAnnealingLR.
"""

import random
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility.

    Sets seeds for Python's built-in ``random``, NumPy, and PyTorch (CPU and,
    if available, all CUDA devices).  The default seed value of 42 is used
    throughout the project, consistent with the 80/10/10 re-split seed.

    Parameters
    ----------
    seed : int
        The seed value to apply.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> tuple[float, float, list[float]]:
    """Run one forward–backward pass over the training set.

    Parameters
    ----------
    model : nn.Module
        The model to train (set to train mode internally).
    loader : DataLoader
        Training DataLoader.
    criterion : nn.Module
        Loss function (e.g. weighted CrossEntropyLoss).
    optimizer : optim.Optimizer
        Optimiser (e.g. Adam).
    device : torch.device
        Target device for tensors.

    Returns
    -------
    avg_loss : float
        Mean batch loss over the epoch.
    accuracy : float
        Overall accuracy in [0, 1].
    class_accuracies : list[float]
        Per-class accuracy [NORMAL_acc, PNEUMONIA_acc], each in [0, 1].
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    class_correct = [0, 0]
    class_total = [0, 0]

    pbar = tqdm(loader, desc="Train", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        for i in range(labels.size(0)):
            label = labels[i].item()
            class_total[label] += 1
            if predicted[i] == labels[i]:
                class_correct[label] += 1

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = running_loss / len(loader)
    accuracy = correct / total
    class_accuracies = [
        class_correct[c] / class_total[c] if class_total[c] > 0 else 0.0
        for c in range(2)
    ]
    return avg_loss, accuracy, class_accuracies


def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[float]]:
    """Run one evaluation pass over a validation or test set.

    Identical in structure to :func:`train_epoch` but runs under
    ``torch.no_grad()`` and does not update parameters.

    Parameters
    ----------
    model : nn.Module
        The model to evaluate (set to eval mode internally).
    loader : DataLoader
        Validation or test DataLoader.
    criterion : nn.Module
        Loss function.
    device : torch.device
        Target device.

    Returns
    -------
    avg_loss : float
    accuracy : float
    class_accuracies : list[float]
        [NORMAL_acc, PNEUMONIA_acc].
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    class_correct = [0, 0]
    class_total = [0, 0]

    with torch.no_grad():
        pbar = tqdm(loader, desc="Val  ", leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            for i in range(labels.size(0)):
                label = labels[i].item()
                class_total[label] += 1
                if predicted[i] == labels[i]:
                    class_correct[label] += 1

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = running_loss / len(loader)
    accuracy = correct / total
    class_accuracies = [
        class_correct[c] / class_total[c] if class_total[c] > 0 else 0.0
        for c in range(2)
    ]
    return avg_loss, accuracy, class_accuracies


def run_training(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    num_epochs: int,
    device: torch.device,
    scheduler: Optional[object] = None,
    save_path: Optional[str] = None,
) -> dict:
    """Full training loop with optional LR scheduling and checkpoint saving.

    Tracks training and validation metrics per epoch.  Saves the model
    checkpoint that achieves the highest validation accuracy (the best
    checkpoint, not the last epoch) when ``save_path`` is provided.

    Parameters
    ----------
    model : nn.Module
    train_loader : DataLoader
    val_loader : DataLoader
    criterion : nn.Module
    optimizer : optim.Optimizer
    num_epochs : int
    device : torch.device
    scheduler : optional LR scheduler
        Any scheduler with a ``.step()`` method (called after each epoch).
        Pass ``None`` for a fixed learning rate (baseline configuration).
    save_path : str, optional
        If given, the best checkpoint is written to this path.

    Returns
    -------
    history : dict
        Keys: ``train_loss``, ``train_acc``, ``train_normal``,
        ``train_pneumonia``, ``val_loss``, ``val_acc``, ``val_normal``,
        ``val_pneumonia``, ``lr`` (list of per-epoch LR values).
    """
    history: dict = {
        "train_loss": [], "train_acc": [], "train_normal": [], "train_pneumonia": [],
        "val_loss":   [], "val_acc":   [], "val_normal":   [], "val_pneumonia":   [],
        "lr": [],
    }

    best_val_acc = 0.0
    best_epoch = 0

    for epoch in range(num_epochs):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\nEpoch {epoch + 1}/{num_epochs}  |  LR: {current_lr:.2e}")

        train_loss, train_acc, train_cls = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_acc, val_cls = validate_epoch(
            model, val_loader, criterion, device
        )

        if scheduler is not None:
            scheduler.step()

        # Record history
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["train_normal"].append(train_cls[0])
        history["train_pneumonia"].append(train_cls[1])
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_normal"].append(val_cls[0])
        history["val_pneumonia"].append(val_cls[1])
        history["lr"].append(current_lr)

        print(
            f"  Train  loss={train_loss:.4f}  acc={train_acc:.4f}"
            f"  N={train_cls[0]:.4f}  P={train_cls[1]:.4f}"
        )
        print(
            f"  Val    loss={val_loss:.4f}  acc={val_acc:.4f}"
            f"  N={val_cls[0]:.4f}  P={val_cls[1]:.4f}"
        )

        # Save best checkpoint based on validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch + 1
            if save_path is not None:
                torch.save(model.state_dict(), save_path)
                print(f"  ✓ Best model saved  (val_acc={best_val_acc:.4f})")

    print(f"\nTraining complete.  Best val_acc={best_val_acc:.4f} at epoch {best_epoch}.")
    return history
