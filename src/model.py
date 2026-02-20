"""
src/model.py — Model architectures.

Provides two models used in this benchmark:

SimpleModel (baseline)
    A shallow 4-block CNN with BatchNorm, Global Average Pooling, and Dropout.
    422,530 trainable parameters.  Chosen as a baseline because it is easy to
    implement, converges reliably, and performs well above random chance on the
    binary classification task.

ImprovedModel (ResNet-style)
    An 8-block residual network with ~11.2 M parameters, modelled after the
    ResNet-18 family.  Skip connections address the vanishing-gradient problem
    that prevents naive deep CNNs from outperforming their shallower counterparts,
    and the increased depth provides the representational capacity needed to close
    the 6.77 pp training-accuracy gap between classes observed in the baseline.

----------------------------------------------------------
* Both models use ``nn.AdaptiveAvgPool2d((1, 1))`` (Global Average Pooling)
  rather than a large flattened FC layer.  This reduces parameters by >100 K
  and makes the models agnostic to input resolution above their minimum stride.
* The baseline uses a 256→128 fully-connected head with Dropout(0.5).
* The improved model uses a single linear head from 512 → num_classes,
  mirroring the ResNet-18 design.
* Residual skip connections use a 1×1 Conv + BatchNorm projection when
  spatial dimensions or channel depth change across a block boundary.
* ``bias=False`` is used in convolutional layers that are immediately followed
  by BatchNorm, as is conventional (the BN affine parameters subsume the bias).
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Baseline model
# ---------------------------------------------------------------------------


class SimpleModel(nn.Module):
    """Shallow 4-block CNN baseline for chest X-ray classification.

    Architecture::

        Conv(3→32, 3×3) → BN → ReLU → MaxPool(2×2)
        Conv(32→64, 3×3) → BN → ReLU → MaxPool(2×2)
        Conv(64→128, 3×3) → BN → ReLU → MaxPool(2×2)
        Conv(128→256, 3×3) → BN → ReLU → MaxPool(2×2)
        AdaptiveAvgPool(1×1)   # Global Average Pooling — collapses 14×14 to 1×1
        Flatten
        Linear(256→128) → ReLU → Dropout(0.5)
        Linear(128→num_classes)

    The doubling feature-map depth (32→64→128→256) follows the standard
    convention of compensating for spatial resolution reduction with increased
    channel capacity, allowing early layers to detect edges and textures while
    deeper layers identify higher-level pneumonia indicators.

    Global Average Pooling reduces the parameter count by >100 K compared with
    a flattened FC layer, while Dropout(0.5) provides additional regularisation.

    Parameters
    ----------
    num_classes : int
        Number of output classes.  Defaults to 2 (NORMAL / PNEUMONIA).
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Global Average Pooling: reduces 14×14 feature maps to 1×1 scalars,
        # removing >100 K parameters vs. a fully-connected flattening layer.
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            # Randomly zeroes 50 % of neurons during training to prevent
            # co-adaptation among specific neuron combinations.
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ---------------------------------------------------------------------------
# Improved model — ResNet-style
# ---------------------------------------------------------------------------


class ResidualBlock(nn.Module):
    """Basic residual block with an optional projection shortcut.

    Main path::

        Conv(in→out, 3×3, stride) → BN → ReLU → Conv(out→out, 3×3) → BN

    Skip path::

        identity  (when in_channels == out_channels and stride == 1)
        Conv(in→out, 1×1, stride) → BN  (otherwise, to match dimensions)

    The output is ``ReLU(main_path + skip_path)``.

    Skip connections allow gradients to flow directly through identity mappings,
    mitigating the vanishing-gradient problem that would otherwise prevent
    training of networks deeper than ~6–8 layers.

    Parameters
    ----------
    in_channels : int
        Number of input feature-map channels.
    out_channels : int
        Number of output feature-map channels.
    stride : int
        Stride applied to the first convolution (and the skip projection).
        Use stride > 1 to spatially downsample.
    """

    def __init__(
        self, in_channels: int, out_channels: int, stride: int = 1
    ) -> None:
        super().__init__()

        self.main = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, stride=stride, padding=1, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

        # Projection shortcut: needed whenever spatial size or channel depth
        # changes so that the skip and main tensors are compatible for addition.
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1, stride=stride, bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Sequential()  # identity

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.main(x) + self.skip(x))


class ImprovedModel(nn.Module):
    """ResNet-18-inspired model for chest X-ray classification.

    Architecture::

        Conv(3→64, 7×7, stride=2) → BN → ReLU → MaxPool(3×3, stride=2)
        Layer1:  2 × ResidualBlock(64→64,  stride=1)
        Layer2:  2 × ResidualBlock(64→128, stride=2)
        Layer3:  2 × ResidualBlock(128→256, stride=2)
        Layer4:  2 × ResidualBlock(256→512, stride=2)
        AdaptiveAvgPool(1×1)
        Flatten
        Linear(512→num_classes)

    8 residual blocks containing 16 convolutional layers in total.
    Approximately 11.2 M trainable parameters.

    Motivation: The shallow baseline exhibited a persistent 6.77 pp gap between
    training NORMAL (91.38 %) and PNEUMONIA (98.15 %) accuracy, indicating
    insufficient representational capacity.  The deeper residual network closes
    this gap to <0.14 pp in isolation, demonstrating that increased depth —
    when combined with skip connections to prevent gradient vanishing — provides
    the capacity for balanced class learning.

    Parameters
    ----------
    num_classes : int
        Number of output classes.  Defaults to 2 (NORMAL / PNEUMONIA).
    """

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()

        # Stem: large-receptive-field initial convolution, as in ResNet
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(64, 64, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(256, 512, num_blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    @staticmethod
    def _make_layer(
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        stride: int,
    ) -> nn.Sequential:
        """Stack ``num_blocks`` residual blocks.

        The first block may downsample spatially (stride > 1); subsequent
        blocks always use stride 1.
        """
        layers = [ResidualBlock(in_channels, out_channels, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x
