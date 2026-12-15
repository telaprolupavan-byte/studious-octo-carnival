
import json
import torch
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from src.data import prepare_data
from src.model import CancerClassifier


CHECKPOINT_PATH = Path("artifacts/model_checkpoint.pth")
REPORT_PATH = Path("reports/evaluation_report.json")


def load_model(checkpoint):
    model = CancerClassifier(
        input_features=checkpoint["input_features"],
        num_classes=checkpoint["num_classes"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


def evaluate_model(model, X_test, y_test):
    X_test_tensor = torch.from_numpy(X_test)

    with torch.no_grad():
        logits = model(X_test_tensor)
        predictions = torch.argmax(logits, dim=1)

    y_pred = predictions.numpy()
    y_true = y_test

    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=[0, 1],
            zero_division=0
        )
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["malignant", "benign"],
        output_dict=True,
        zero_division=0
    )

    return {
        "accuracy": float(accuracy),
        "classes": {
            "malignant": {
                "precision": float(precision[0]),
                "recall": float(recall[0]),
                "f1_score": float(f1[0]),
                "support": int(support[0])
            },
            "benign": {
                "precision": float(precision[1]),
                "recall": float(recall[1]),
                "f1_score": float(f1[1]),
                "support": int(support[1])
            }
        },
        "macro_average": {
            "precision": float(
                report["macro avg"]["precision"]
            ),
            "recall": float(
                report["macro avg"]["recall"]
            ),
            "f1_score": float(
                report["macro avg"]["f1-score"]
            )
        },
        "confusion_matrix": matrix.tolist()
    }


def main():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu"
    )

    model = load_model(checkpoint)

    data = prepare_data()

    results = evaluate_model(
        model,
        data["X_test"],
        data["y_test"]
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with REPORT_PATH.open("w") as file:
        json.dump(results, file, indent=4)

    print("\nTEST SET EVALUATION")
    print("=" * 40)

    print(f"Accuracy: {results['accuracy']:.4f}")

    for class_name, metrics in results["classes"].items():
        print(f"\n{class_name.upper()}")

        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-score:  {metrics['f1_score']:.4f}")
        print(f"Support:   {metrics['support']}")

    print("\nConfusion Matrix:")
    print(np.array(results["confusion_matrix"]))

    print("\nMacro F1:",
          f"{results['macro_average']['f1_score']:.4f}")

    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
