# Part 2: Computer Vision Problem Formulation and CNN Prototype

## Overview
This project formulates a **multi-class image classification** problem from an image dataset and trains a CNN prototype to solve it.

**Dataset source:** [Google Drive Shared Folder](https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing)  
Place the dataset folder (with class-named sub-directories) in the same directory as `notebook.ipynb` before running. If no dataset is found the notebook automatically falls back to CIFAR-10 for demonstration.

---

## Repository Structure
```
part-2-cnn-computer-vision/
├── README.md
├── notebook.ipynb
├── requirements.txt
├── sample_predictions/
│   └── prediction_outputs.png
└── results/
    ├── accuracy_loss_curves.png
    ├── confusion_matrix.png
    ├── class_distribution.png
    └── sample_images.png
```

---

## Problem Identification

**Problem type:** Image Classification  
Each image belongs to a single class label. The goal is to assign the correct label. No bounding-box localisation or per-pixel segmentation is required, making a CNN with a softmax output the natural choice.

---

## Approach

### Dataset Exploration
- Counted images per class and visualised the distribution.
- Displayed sample images from each class.
- Checked for class imbalance.

### Image Preprocessing
- Resized all images to a fixed size (64×64 for file-based datasets; 32×32 for CIFAR-10 demo).
- Normalised pixel values to [0, 1].
- Applied data augmentation (random rotations, shifts, horizontal flips) to combat overfitting.
- Split into 80% train / 20% validation.

### CNN Architecture

| Layer | Details |
|---|---|
| Conv2D + BN | 32 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D + BN | 64 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Conv2D + BN | 128 filters, 3×3, ReLU |
| MaxPooling2D | 2×2 |
| Flatten | — |
| Dense + Dropout | 256 units, ReLU, Dropout 0.4 |
| Dense (output) | N classes, Softmax |

Optimiser: Adam (lr=0.001) | Loss: Sparse Categorical Cross-entropy

### Training
- EarlyStopping (patience=10) and ReduceLROnPlateau callbacks.
- Accuracy/loss curves saved.

### Evaluation
- Confusion matrix and classification report on the validation/test set.
- Sample predictions visualised with ground-truth vs predicted labels.

---

## CNN Concepts Explained

### Convolution
A learnable filter slides over the image producing a feature map that highlights local patterns (edges, textures, shapes).

### Pooling
Max-Pooling down-samples feature maps to reduce computation and introduce translation invariance.

### ReLU
`max(0, x)` — cheap, avoids vanishing gradients, produces sparse activations that focus on relevant features.

### CNNs vs. Feed-Forward Networks for Images
- **Parameter sharing**: one filter used everywhere → far fewer parameters.
- **Local connectivity**: exploits spatial locality of visual features.
- **Hierarchical learning**: low-level → high-level features across layers.

---

## Business Use Case: Healthcare – Skin Lesion Classification

A CNN-based classifier trained on dermoscopic images helps dermatologists triage skin lesions as benign or malignant, enabling early detection and reducing diagnostic workload.

| Aspect | Detail |
|---|---|
| Problem | Classify skin lesion images (benign vs malignant) |
| Users | Dermatologists, GP clinics, mobile screening apps |
| Benefit | Faster triage, earlier detection, reduced specialist load |
| Architecture | Transfer learning on EfficientNet / ResNet50 |
| Key Metric | Sensitivity ≥ 90%, AUC-ROC |

---

## How to Run

```bash
git clone <repo-url>
cd part-2-cnn-computer-vision
pip install -r requirements.txt
# Place dataset folder here (or CIFAR-10 will be used)
jupyter notebook notebook.ipynb
```
