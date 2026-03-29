"""Test script for STL-10 classification submission."""
import argparse

import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import STL10

from model import load_model

torch.manual_seed(42)


def main():
    parser = argparse.ArgumentParser(description="Test STL-10 model")
    parser.add_argument("--test-data", type=str, required=True, help="Path to dataset directory")
    parser.add_argument("--model-path", type=str, default="model_compressed.pth")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2471, 0.2435, 0.2616)),
    ])

    test_dataset = STL10(root=args.test_data, split="test", download=False, transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4)

    model = load_model(args.model_path).to(device)
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = 100.0 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Correct: {correct}/{total}")


if __name__ == "__main__":
    main()
