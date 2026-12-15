
import torch
import torch.nn as nn


class CancerClassifier(nn.Module):
    """
    Fully connected neural network for binary classification.
    """

    def __init__(
        self,
        input_features: int = 30,
        num_classes: int = 2,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 64),
            nn.ReLU(),

            nn.Dropout(p=0.2),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


if __name__ == "__main__":

    model = CancerClassifier()

    # Create a batch of 32 samples with 30 features each.
    sample_input = torch.randn(32, 30)

    # Forward propagation.
    output = model(sample_input)

    print("Model architecture:")
    print(model)

    print("\nInput shape:", sample_input.shape)
    print("Output shape:", output.shape)

    print("\nTotal parameters:",
          sum(p.numel() for p in model.parameters()))

    print("\nOutput logits:")
    print(output[:5])
