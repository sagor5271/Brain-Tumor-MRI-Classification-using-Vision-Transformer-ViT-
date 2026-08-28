"""
train.py
Fine-tunes a pretrained Vision Transformer (vit_base_patch16_224) on the
4-class Brain Tumor MRI dataset (glioma, meningioma, no_tumor, pituitary).

Expected data layout (ImageFolder format):
    data/
    ├── train/
    │   ├── glioma/
    │   ├── meningioma/
    │   ├── no_tumor/
    │   └── pituitary/
    └── test/
        ├── glioma/
        ├── meningioma/
        ├── no_tumor/
        └── pituitary/

Usage
-----
    python src/train.py --data_dir data --epochs 5 --batch_size 32
"""

import os
import argparse
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm

from utils import get_device, evaluate, plot_training_curves, plot_confusion_matrix, CLASS_NAMES, IMG_SIZE

MODELS_DIR = "models"
RESULTS_DIR = "results"


def get_dataloaders(data_dir: str, batch_size: int):
    """Build train/test dataloaders with standard ImageNet normalization for ViT."""
    mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]  # timm ViT default normalization

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
    test_dataset = datasets.ImageFolder(os.path.join(data_dir, "test"), transform=test_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    return train_loader, test_loader, train_dataset.classes


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train a ViT brain tumor classifier.")
    parser.add_argument("--data_dir", default="data", help="Path to the ImageFolder-structured dataset")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    device = get_device()
    print(f"Using device: {device}")

    train_loader, test_loader, class_names = get_dataloaders(args.data_dir, args.batch_size)
    print(f"Classes: {class_names}")
    print(f"Train samples: {len(train_loader.dataset)} | Test samples: {len(test_loader.dataset)}")

    # Pretrained ViT-Base/16, fine-tuned with a new classification head for 4 classes
    model = timm.create_model("vit_base_patch16_224", pretrained=True, num_classes=len(class_names))
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    best_test_acc = 0.0

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device)
        test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        print(f"Epoch {epoch}/{args.epochs} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "vit_brain_tumor.pth"))

    # Save class names + training history for reuse in predict.py / reporting
    with open(os.path.join(MODELS_DIR, "class_names.json"), "w") as f:
        json.dump(class_names, f)
    with open(os.path.join(RESULTS_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    plot_training_curves(history, save_path=os.path.join(RESULTS_DIR, "loss_accuracy_curves.png"))

    # Final evaluation + confusion matrix using the best saved model
    model.load_state_dict(torch.load(os.path.join(MODELS_DIR, "vit_brain_tumor.pth"), map_location=device))
    _, _, preds, labels = evaluate(model, test_loader, criterion, device)
    plot_confusion_matrix(labels, preds, class_names=class_names,
                           save_path=os.path.join(RESULTS_DIR, "confusion_matrix.png"))

    print(f"\nBest test accuracy: {best_test_acc:.4f}")
    print(f"Model saved to: {MODELS_DIR}/vit_brain_tumor.pth")


if __name__ == "__main__":
    main()
