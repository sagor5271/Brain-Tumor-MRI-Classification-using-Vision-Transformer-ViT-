# 🧠 Brain Tumor MRI Classification using Vision Transformer (ViT)

A deep learning project that classifies brain MRI scans into four categories — **glioma**, **meningioma**, **pituitary tumor**, and **no tumor** — using a fine-tuned Vision Transformer (`vit_base_patch16_224`).

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Overview

Early and accurate classification of brain tumors from MRI scans plays a critical role in diagnosis and treatment planning. This project fine-tunes a pretrained **Vision Transformer (ViT-Base/16)** on a labeled brain MRI dataset to automatically classify scans into four classes, achieving **99.2% test accuracy**.

## 📊 Dataset

- **Classes:** `glioma`, `meningioma`, `pituitary`, `no_tumor`
- **Format:** MRI scans (axial, sagittal, and coronal views), organized in `ImageFolder` layout
- **Source:** Brain Tumor MRI Dataset *(update with the exact Kaggle/source link used)*

```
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
```

**Sample training batch:**


<img width="1489" height="296" alt="sample_training_batch" src="https://github.com/user-attachments/assets/d406b8b3-d4a4-4121-a354-6b32193affae" />


## 🧠 Methodology

1. **Data Loading & Augmentation** — images resized to 224×224, random flip/rotation for training
2. **Model** — pretrained `vit_base_patch16_224` (Vision Transformer, ImageNet-pretrained) fine-tuned with a new 4-class head
3. **Training** — 5 epochs, AdamW optimizer, cross-entropy loss, train/test loss & accuracy tracked per epoch
4. **Evaluation** — confusion matrix, per-class precision/recall/F1, qualitative prediction samples

## 📈 Results

### Training Curves


<img width="1189" height="390" alt="loss_accuracy_curves" src="https://github.com/user-attachments/assets/f4d35cc3-8662-4a21-9868-d84af6d0e1fe" />


The model converges quickly, reaching **98.8%+ train accuracy** by epoch 3 and **99.2% test accuracy** by epoch 5, with test loss stabilizing around 0.035 — indicating minimal overfitting.

### Confusion Matrix


<img width="477" height="390" alt="confusion_matrix" src="https://github.com/user-attachments/assets/e3143950-da87-47a1-b8a7-4f9c315e3790" />


| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Glioma | 0.996 | 0.980 | 0.988 | 254 |
| Meningioma | 0.990 | 0.993 | 0.992 | 306 |
| No Tumor | 1.000 | 1.000 | 1.000 | 140 |
| Pituitary | 0.987 | 0.997 | 0.992 | 300 |
| **Overall Accuracy** |99.32 | 99.25| **99.2%** | 1000 |

### Sample Prediction


<img width="389" height="411" alt="sample_prediction" src="https://github.com/user-attachments/assets/28163e35-3c8d-48f2-a5d8-b6d17d9a18d8" />


## 🛠️ Tech Stack

- **Language:** Python 3.9+
- **Framework:** PyTorch, `timm` (PyTorch Image Models — pretrained ViT backbone)
- **Libraries:** torchvision, matplotlib, seaborn, scikit-learn, Pillow
- **Model:** `vit_base_patch16_224` (Vision Transformer)
- **Environment:** Google Colab (GPU runtime recommended)

## 📂 Project Structure

```
Brain-Tumor-MRI-Classification-ViT/
│
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
│
├── data/                    ← not tracked in git; see Dataset section
│
├── notebooks/
│   └── brain_tumor_vit_classification.ipynb
│
├── src/
│   ├── utils.py
│   ├── train.py
│   └── predict.py
│
├── models/                  ← created by train.py (vit_brain_tumor.pth, class_names.json)
│
└── results/
    ├── sample_training_batch.png
    ├── confusion_matrix.png
    ├── sample_prediction.png
    └── loss_accuracy_curves.png
```

## ⚙️ Installation & Usage

```bash
git clone https://github.com/sagor5271/Brain-Tumor-MRI-Classification-ViT.git
cd Brain-Tumor-MRI-Classification-ViT
pip install -r requirements.txt
```

**Run in Google Colab (recommended — GPU):**
Open the notebook directly here → [Colab Notebook](https://colab.research.google.com/drive/1AyhdxqolvTbnn0nCGeGxiu5k5Mnajs8X?usp=sharing)
Or upload `notebooks/brain_tumor_vit_classification.ipynb` to Colab, set **Runtime → GPU**, update the `DATA_DIR` path, and run all cells.

**Train locally / on a GPU machine:**
```bash
python src/train.py --data_dir data --epochs 5 --batch_size 32
```
This saves the best model to `models/vit_brain_tumor.pth`, class labels to `models/class_names.json`, and evaluation plots to `results/`.

**Predict on a new MRI scan:**
```bash
python src/predict.py --image path/to/scan.jpg
```

## 🚀 Future Work

- Grad-CAM / attention-map visualizations for model interpretability
- Comparison against CNN baselines (ResNet, EfficientNet)
- Validation on external, multi-institution MRI datasets
- Deployment as a simple web demo (Streamlit/Flask)

## 👤 Author

**Md Sagor Hossain**
Biomedical Engineering, Islamic University, Bangladesh
📧 sagor.bme.iu@gmail.com
🔗 [LinkedIn](https://www.linkedin.com/in/md-sagor-hossain-8471ab336)

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

This model is developed for research and educational purposes only. It is **not** intended for clinical diagnostic use.
