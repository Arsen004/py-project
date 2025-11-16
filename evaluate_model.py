"""evaluate_model.py
Simple evaluation script for the trained ResNet18 CIFAR-10 model.
Run from the repository root (c:\ai-project\backend) with your Python environment
that has torch and torchvision installed.

Example (PowerShell):
    python .\evaluate_model.py --model-path .\resnet18_cifar10.pth

The script prints overall accuracy, per-class accuracy and the confusion row for 'cat'.
"""
import argparse
import torch
from torch.utils.data import DataLoader
import torchvision
from ml_model import load_model, transform, CIFAR10_CLASSES


def evaluate(model, device, batch_size=100):
    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=False, transform=transform)
    loader = DataLoader(testset, batch_size=batch_size, shuffle=False)

    model.to(device)
    model.eval()

    confusion = torch.zeros(10, 10, dtype=torch.int64)
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            preds = outputs.argmax(dim=1)
            for t, p in zip(targets.view(-1), preds.view(-1)):
                confusion[t.long(), p.long()] += 1

    total = confusion.sum().item()
    correct = torch.trace(confusion).item()
    acc = 100. * correct / total if total > 0 else 0.0
    per_class_acc = (confusion.diag().float() / confusion.sum(1).float()) * 100

    print(f"Overall accuracy: {acc:.2f}%")
    for i, cname in enumerate(CIFAR10_CLASSES):
        count = int(confusion[i].sum().item())
        acc_i = float(per_class_acc[i].item()) if count > 0 else 0.0
        print(f"{cname}: {acc_i:.2f}% ({count} samples)")

    print("Confusion row for 'cat' (true=cat, predicted counts for classes 0..9):")
    print(confusion[3].tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-path', type=str, default='./resnet18_cifar10.pth', help='Path to model weights')
    parser.add_argument('--batch-size', type=int, default=100)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Ensure model is loaded via ml_model.load_model() which searches the local file
    model = load_model()

    # If user passed a custom model path, try to load it
    if args.model_path and args.model_path != './resnet18_cifar10.pth':
        try:
            model.load_state_dict(torch.load(args.model_path, map_location=device))
            print(f'Loaded model weights from {args.model_path}')
        except Exception as e:
            print(f'Warning: could not load provided model path: {e}')

    evaluate(model, device, batch_size=args.batch_size)


if __name__ == '__main__':
    main()
