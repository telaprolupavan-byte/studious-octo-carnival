
import torch
import matplotlib.pyplot as plt
from pathlib import Path

checkpoint = torch.load(
    "artifacts/model_checkpoint.pth",
    map_location="cpu"
)

history = checkpoint["history"]

plt.figure(figsize=(9, 5))

plt.plot(history["train_loss"], label="Training Loss")
plt.plot(history["val_loss"], label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid(True)

Path("reports").mkdir(exist_ok=True)

plt.savefig("reports/loss_curve.png", dpi=150)
plt.close()

print("Loss curve saved to reports/loss_curve.png")
