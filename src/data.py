"""
src/data.py — Data loading, preprocessing, and augmentation.

Responsibilities
----------------
* ChestXrayDataset  – torch Dataset that loads JPEG/PNG images from a
                      directory tree of the form  <root>/<split>/<class>/*.
* get_transforms    – Returns train (optionally augmented) and eval transforms.
* get_dataloaders   – Wraps datasets in DataLoaders.
* get_class_weights – Computes inverse-frequency class weights for a dataset,
                      used to counteract the ~2.7:1 Pneumonia:Normal imbalance.

------------------------------------------------------
* All images are converted to RGB on load so that the ~19 grayscale Pneumonia
  images do not break the expected 3-channel tensor shape.
* Resize target is 224×224 to match the input stride of both model variants.
* Normalisation uses ImageNet statistics (mean=[0.485,0.456,0.406],
  std=[0.229,0.224,0.225]) because per-channel intensity analysis showed no
  systematic brightness bias between classes, making dataset-specific stats
  unnecessary.
* Augmentation parameters (crop scale, rotation, jitter, affine) simulate
  real-world variation in patient positioning and radiograph exposure that was
  identified as the source of baseline validation instability.
* num_workers defaults to 0 and pin_memory to False for compatibility with
  Jupyter notebooks and Apple Silicon MPS devices.
"""

import os
from collections import Counter

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# ImageNet normalisation constants (used for both train and eval transforms)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
CLASS_TO_IDX = {"NORMAL": 0, "PNEUMONIA": 1}


class ChestXrayDataset(Dataset):
    """PyTorch Dataset for the Chest X-Ray (Pneumonia) image collection.

    Expects the following directory layout produced by the data re-split step::

        <root_dir>/
            train/
                NORMAL/   *.jpeg | *.jpg | *.png
                PNEUMONIA/ ...
            val/
                ...
            test/
                ...

    Parameters
    ----------
    root_dir : str
        Path to the directory containing ``train``, ``val``, and ``test``
        sub-folders.
    split : str
        One of ``"train"``, ``"val"``, or ``"test"``.
    transform : callable, optional
        torchvision transform applied to each image after loading.
    """

    _VALID_EXTENSIONS = (".png", ".jpg", ".jpeg")

    def __init__(self, root_dir: str, split: str = "train", transform=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform

        self.images: list[str] = []
        self.labels: list[int] = []

        for cls in CLASS_NAMES:
            class_path = os.path.join(root_dir, split, cls)
            class_idx = CLASS_TO_IDX[cls]
            for img_name in os.listdir(class_path):
                if img_name.lower().endswith(self._VALID_EXTENSIONS):
                    self.images.append(os.path.join(class_path, img_name))
                    self.labels.append(class_idx)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        image = Image.open(self.images[idx])

        # Convert to RGB so that the ~19 grayscale Pneumonia images produce
        # a consistent 3-channel tensor expected by both model variants.
        if image.mode != "RGB":
            image = image.convert("RGB")

        label = self.labels[idx]

        if self.transform is not None:
            image = self.transform(image)

        return image, label

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    @property
    def class_counts(self) -> dict[str, int]:
        """Return {class_name: count} for this split."""
        counter = Counter(self.labels)
        return {name: counter[idx] for name, idx in CLASS_TO_IDX.items()}

    def __repr__(self) -> str:  # pragma: no cover
        counts = self.class_counts
        return (
            f"ChestXrayDataset(split='{self.split}', "
            f"total={len(self)}, "
            f"NORMAL={counts['NORMAL']}, PNEUMONIA={counts['PNEUMONIA']})"
        )


# ---------------------------------------------------------------------------
# Transform factories
# ---------------------------------------------------------------------------


def get_transforms(augment: bool = False):
    """Return a (train_transform, eval_transform) pair.

    Parameters
    ----------
    augment : bool
        When *True* the training transform includes random augmentations that
        simulate real-world variation in patient positioning and X-ray exposure.
        The augmentation pipeline was designed to address the severe validation
        instability (NORMAL accuracy ranging 16 – 99 %) observed in the
        baseline trained without augmentation.

        Augmentation choices:
        * ``RandomResizedCrop(224, scale=(0.85, 1.0))`` — mild zoom variation.
        * ``RandomHorizontalFlip(p=0.5)``               — bilateral symmetry.
        * ``RandomRotation(15)``                         — patient tilt.
        * ``ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1)`` —
          radiograph exposure and contrast variation.
        * ``RandomAffine(degrees=0, translate=(0.1, 0.1))`` — small shifts
          from variable positioning.

        When *False* the training transform is identical to the eval transform
        (resize + to-tensor + normalise), matching the baseline setup.

    Returns
    -------
    train_transform : torchvision.transforms.Compose
    eval_transform  : torchvision.transforms.Compose
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    eval_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    if augment:
        train_transform = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                # Mild zoom to simulate variation in field-of-view
                transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
                # Chest is bilaterally symmetric — horizontal flip is valid
                transforms.RandomHorizontalFlip(p=0.5),
                # Patient positioning can vary by ±15° on a plain film
                transforms.RandomRotation(degrees=15),
                # Exposure and contrast variation across different scanners
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.1
                ),
                # Small spatial shifts from non-centred patient positioning
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
                transforms.ToTensor(),
                normalize,
            ]
        )
    else:
        train_transform = eval_transform

    return train_transform, eval_transform


# ---------------------------------------------------------------------------
# DataLoader factory
# ---------------------------------------------------------------------------


def get_dataloaders(
    root_dir: str,
    batch_size: int = 32,
    augment: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Build and return (train_loader, val_loader, test_loader).

    Parameters
    ----------
    root_dir : str
        Path containing ``train/``, ``val/``, and ``test/`` sub-folders.
    batch_size : int
        Mini-batch size.  32 gives ~146 batches/epoch with the cleaned dataset
        (~4,667 training images) and fits comfortably in GPU memory.
    augment : bool
        Whether to apply random augmentations to the training split.
    num_workers : int
        Passed to DataLoader.  Defaults to 0 for Jupyter / MPS compatibility.
    pin_memory : bool
        Passed to DataLoader.  Defaults to False for MPS compatibility.

    Returns
    -------
    train_loader, val_loader, test_loader : DataLoader
    """
    train_transform, eval_transform = get_transforms(augment=augment)

    train_dataset = ChestXrayDataset(root_dir, "train", transform=train_transform)
    val_dataset = ChestXrayDataset(root_dir, "val", transform=eval_transform)
    test_dataset = ChestXrayDataset(root_dir, "test", transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Class-weight helper
# ---------------------------------------------------------------------------


def get_class_weights(dataset: ChestXrayDataset, device: torch.device) -> torch.Tensor:
    """Compute inverse-frequency class weights to mitigate the ~2.7:1 imbalance.

    The formula used is::

        weight_c = N_total / (num_classes * N_c)

    where ``N_total`` is the total number of training samples and ``N_c`` is
    the number of samples in class ``c``.  For the cleaned training split
    (1,264 NORMAL, 3,403 PNEUMONIA) this yields approximately
    [1.84, 0.69] for [NORMAL, PNEUMONIA].

    Without class weighting, a model predicting PNEUMONIA for every sample
    achieves ~73 % accuracy while NORMAL recall collapses to 0 %.

    Parameters
    ----------
    dataset : ChestXrayDataset
        The training dataset (weights are derived from its class distribution).
    device : torch.device
        The device on which the returned tensor should reside.

    Returns
    -------
    weights : torch.Tensor of shape (2,)
    """
    counts = dataset.class_counts
    n_total = len(dataset)
    n_classes = len(CLASS_NAMES)

    weights = torch.tensor(
        [
            n_total / (n_classes * counts["NORMAL"]),
            n_total / (n_classes * counts["PNEUMONIA"]),
        ],
        dtype=torch.float32,
        device=device,
    )
    return weights
