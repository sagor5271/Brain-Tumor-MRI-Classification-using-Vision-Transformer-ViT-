"""
predict.py
Loads the fine-tuned ViT model and predicts the tumor class for a single MRI image.

Usage
-----
    python src/predict.py --image path/to/scan.jpg
    python src/predict.py --image path/to/scan.jpg --model models/vit_brain_tumor.pth
"""

import argparse
import json
import os

import torch
import timm
from PIL import Image
from torchvision import transforms

from utils import get_device, IMG_SIZE

MODELS_DIR = "models"


def load_model(model_path: str, class_names: list, device):
    model = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=len(class_names))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def preprocess_image(image_path: str):
    mean, std = [0.5, 0.5, 0.5], [0.5, 0.5, 0.5]
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


def predict(image_path: str, model_path: str = None):
    device = get_device()

    with open(os.path.join(MODELS_DIR, "class_names.json")) as f:
        class_names = json.load(f)

    model_path = model_path or os.path.join(MODELS_DIR, "vit_brain_tumor.pth")
    model = load_model(model_path, class_names, device)

    input_tensor = preprocess_image(image_path).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0]
        pred_idx = probs.argmax().item()

    predicted_class = class_names[pred_idx]
    confidence = probs[pred_idx].item()

    print(f"Predicted class: {predicted_class}  (confidence: {confidence:.2%})")
    print("\nClass probabilities:")
    for name, p in sorted(zip(class_names, probs.tolist()), key=lambda x: -x[1]):
        print(f"  {name:12s} {p:.2%}")

    return predicted_class, confidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict brain tumor class from an MRI image.")
    parser.add_argument("--image", required=True, help="Path to the MRI image")
    parser.add_argument("--model", default=None, help="Path to a trained model checkpoint (optional)")
    args = parser.parse_args()

    predict(args.image, args.model)
