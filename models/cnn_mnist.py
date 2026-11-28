# models/cnn_mnist.py

from __future__ import annotations

import torch
import torch.nn as nn


class CNNMnist(nn.Module):
    """
    A simple CNN for MNIST classification.

    Input:
        x: [B, 1, 28, 28]

    Output:
        logits: [B, 10]
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.25) -> None:
        super().__init__()

        # Feature extractor
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 28x28 -> 14x14

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),   # 14x14 -> 7x7
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(128, num_classes),
        )

        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: input tensor of shape [B, 1, 28, 28]

        Returns:
            logits: tensor of shape [B, num_classes]
        """
        x = self.features(x)
        logits = self.classifier(x)
        return logits

    def _initialize_weights(self) -> None:
        """
        Initialize model weights for more stable training.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


def get_model(num_classes: int = 10, dropout: float = 0.25) -> CNNMnist:
    """
    Factory function to create the MNIST CNN model.
    """
    return CNNMnist(num_classes=num_classes, dropout=dropout)


if __name__ == "__main__":
    # Simple shape test
    model = get_model()
    x = torch.randn(8, 1, 28, 28)
    y = model(x)

    print(model)
    print(f"Input shape : {x.shape}")
    print(f"Output shape: {y.shape}")  # expected: [8, 10]