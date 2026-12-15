
import random
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from src.data import prepare_data
from src.model import CancerClassifier


RANDOM_SEED = 42
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001


def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def create_loaders(data):
    train_dataset = TensorDataset(
        torch.from_numpy(data["X_train"]),
        torch.from_numpy(data["y_train"])
    )

    val_dataset = TensorDataset(
        torch.from_numpy(data["X_val"]),
        torch.from_numpy(data["y_val"])
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return train_loader, val_loader


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0

    for inputs, labels in loader:
        optimizer.zero_grad()

        outputs = model(inputs)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate_validation(model, loader, criterion):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for inputs, labels in loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item()

    return total_loss / len(loader)


def main():
    set_seed()

    data = prepare_data()

    input_features = data["X_train"].shape[1]
    num_classes = len(data["target_names"])

    model = CancerClassifier(
        input_features=input_features,
        num_classes=num_classes
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    train_loader, val_loader = create_loaders(data)

    history = {
        "train_loss": [],
        "val_loss": []
    }

    print("Starting training...")

    for epoch in range(EPOCHS):
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer
        )

        val_loss = evaluate_validation(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "input_features": input_features,
            "num_classes": num_classes,
            "epoch": EPOCHS,
            "history": history
        },
        "artifacts/model_checkpoint.pth"
    )

    print("\nTraining complete.")
    print("Checkpoint saved to artifacts/model_checkpoint.pth")


if __name__ == "__main__":
    main()
