
import torch
from src.model import CancerClassifier


def test_model_output_shape():
    model = CancerClassifier(input_features=30, num_classes=2)
    inputs = torch.randn(32, 30)

    outputs = model(inputs)

    assert outputs.shape == (32, 2)


def test_model_output_is_finite():
    model = CancerClassifier()
    inputs = torch.randn(32, 30)

    outputs = model(inputs)

    assert torch.isfinite(outputs).all()


def test_model_backward_pass():
    model = CancerClassifier()
    inputs = torch.randn(32, 30)
    labels = torch.randint(0, 2, (32,))

    criterion = torch.nn.CrossEntropyLoss()
    outputs = model(inputs)
    loss = criterion(outputs, labels)

    loss.backward()

    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
