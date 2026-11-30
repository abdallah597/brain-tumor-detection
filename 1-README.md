# Brain Tumor MRI Classification

**Author:** Abdallah Sayed

Deep learning project that classifies brain MRI images into four classes: **glioma, meningioma, pituitary tumor, and no tumor**. It compares a custom CNN trained from scratch with MobileNetV2 transfer learning, and uses Grad-CAM to show which image regions drive the transfer model's predictions.

## Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle (masoudnickparvar), downloaded in the notebook with `kagglehub`.

- 7,200 images in total, 4 classes
- Training folder: 5,600 images (4,480 used for training, 1,120 for validation, 80/20 split, seed 42)
- Testing folder: 1,600 images
- Images resized to 224x224, batch size 32

The data is not stored in this repo.

## Models

1. **Custom CNN**: two Conv2D + MaxPooling blocks (32 and 64 filters) with dropout, a Dense(128) layer, and a 4-way softmax. Adam, sparse categorical cross-entropy, up to 15 epochs with early stopping on validation loss (patience 3).
2. **MobileNetV2 transfer learning**: frozen ImageNet-pretrained base, global average pooling, dropout 0.3, and a 4-way softmax. Up to 10 epochs with early stopping (patience 2).

## Results

Accuracy on the 1,600-image test set, as printed in the notebook:

| Model | Test accuracy |
|---|---|
| Custom CNN | 84.81% |
| MobileNetV2 (transfer learning) | 86.00% |

The notebook also includes training curves, a confusion matrix for MobileNetV2, and a Grad-CAM heatmap example. Results come from a single run (Google Colab, T4 GPU) and will vary slightly between runs.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook brain_tumor_detection.ipynb
```

The first cell downloads the dataset with `kagglehub` (a Kaggle account or API credentials may be required). A GPU is recommended for training.

## Files

- `brain_tumor_detection.ipynb`: full notebook (data loading, CNN, MobileNetV2, evaluation, Grad-CAM) with saved outputs
- `requirements.txt`: Python dependencies
