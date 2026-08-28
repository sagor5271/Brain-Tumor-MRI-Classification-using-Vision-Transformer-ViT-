# Brain Tumor MRI Classification using Vision Transformer (ViT)
# Author: Md Sagor Hossain

import os
import json
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


# =========================
# Setup
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

DATA_DIR = "/content/drive/MyDrive/brain_tumor_data"
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 3e-5

mean = [0.5, 0.5, 0.5]
std = [0.5, 0.5, 0.5]


# =========================
# Data loading & augmentation
# =========================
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

train_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "train"),
    transform=train_transform
)

test_dataset = datasets.ImageFolder(
    os.path.join(DATA_DIR, "test"),
    transform=test_transform
)

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2
)

class_names = train_dataset.classes

print("Classes:", class_names)
print("Train samples:", len(train_dataset), "| Test samples:", len(test_dataset))


# =========================
# Sample training batch
# =========================
images, labels = next(iter(train_loader))

fig, axes = plt.subplots(1, min(6, len(images)), figsize=(15, 3))

for i in range(min(6, len(images))):
    img = images[i].permute(1, 2, 0).numpy() * 0.5 + 0.5
    axes[i].imshow(img)
    axes[i].set_title(class_names[labels[i]])
    axes[i].axis("off")

plt.suptitle("Sample training batch")
plt.tight_layout()
plt.show()


# =========================
# Model — pretrained ViT-Base/16
# =========================
model = timm.create_model(
    "vit_base_patch16_224",
    pretrained=True,
    num_classes=len(class_names)
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

print("Model loaded.")


# =========================
# Training / evaluation
# =========================
def train_one_epoch(model, dataloader):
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


@torch.no_grad()
def evaluate(model, dataloader):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for images, labels in dataloader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += labels.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    return total_loss / total, correct / total, all_preds, all_labels


# =========================
# Train
# =========================
history = {
    "train_loss": [],
    "train_acc": [],
    "test_loss": [],
    "test_acc": []
}

best_test_acc = 0.0
os.makedirs("models", exist_ok=True)

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_one_epoch(model, train_loader)
    test_loss, test_acc, _, _ = evaluate(model, test_loader)

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["test_loss"].append(test_loss)
    history["test_acc"].append(test_acc)

    print(
        f"Epoch {epoch}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
        f"Test Loss: {test_loss:.4f} Acc: {test_acc:.4f}"
    )

    if test_acc > best_test_acc:
        best_test_acc = test_acc
        torch.save(model.state_dict(), "models/vit_brain_tumor.pth")

with open("models/class_names.json", "w") as f:
    json.dump(class_names, f, indent=2)

print(f"\nBest test accuracy: {best_test_acc:.4f}")


# =========================
# Training curves
# =========================
epochs_range = range(1, EPOCHS + 1)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

axes[0].plot(epochs_range, history["train_loss"], marker="o", label="Train Loss")
axes[0].plot(epochs_range, history["test_loss"], marker="o", label="Test Loss")
axes[0].set_title("Loss per Epoch")
axes[0].set_xlabel("Epoch")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(epochs_range, history["train_acc"], marker="o", label="Train Acc")
axes[1].plot(epochs_range, history["test_acc"], marker="o", label="Test Acc")
axes[1].set_title("Accuracy per Epoch")
axes[1].set_xlabel("Epoch")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
os.makedirs("results", exist_ok=True)
plt.savefig("results/loss_accuracy_curves.png", dpi=150)
plt.show()


# =========================
# Confusion matrix & report
# =========================
model.load_state_dict(
    torch.load("models/vit_brain_tumor.pth", map_location=device)
)
model.eval()

_, _, preds, labels = evaluate(model, test_loader)

cm = confusion_matrix(labels, preds)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)
plt.title("Confusion Matrix — vit_base_patch16_224")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)
plt.show()

print(classification_report(labels, preds, target_names=class_names))


# =========================
# Sample prediction
# =========================
model.eval()

idx = random.randint(0, len(test_dataset) - 1)
image, true_label = test_dataset[idx]

with torch.no_grad():
    logits = model(image.unsqueeze(0).to(device))
    pred_label = logits.argmax(dim=1).item()

img_show = image.permute(1, 2, 0).numpy() * 0.5 + 0.5

plt.figure(figsize=(4, 4))
plt.imshow(img_show)
plt.title(
    f"True: {class_names[true_label]} | "
    f"Pred: {class_names[pred_label]}"
)
plt.axis("off")
plt.savefig(
    "results/sample_prediction.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()


# =========================
# Conclusion
# =========================
print("\nTraining and evaluation completed.")
print("Best test accuracy:", f"{best_test_acc:.4f}")
print("Model: vit_base_patch16_224")
print("Classes:", class_names)
