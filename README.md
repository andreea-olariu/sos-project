# Self-Organizing Systems Project – UPB

## Dataset Overview

The dataset contains **131,600 grayscale images** distributed across **47 classes**. Each image has a resolution of **28 × 28 pixels**.

### Dataset Split

| Dataset | Number of Images | Percentage |
|---|---:|---:|
| Training | 112,800 | 85.71% |
| Testing | 18,800 | 14.29% |

### Class Distribution

The dataset is balanced, with an equal number of samples for each class.

| Metric | Training Set | Testing Set |
|---|---:|---:|
| Number of classes | 47 | 47 |
| Images per class | 2,400 | 400 |
| Total images | 112,800 | 18,800 |

### Image Specifications

| Property | Training Set | Testing Set |
|---|---|---|
| Image resolution | 28 × 28 | 28 × 28 |
| Image dimensions | 2D | 2D |
| Number of channels | 1 (grayscale) | 1 (grayscale) |

### Class Labels

The dataset contains 47 classes, with labels ranging from `0` to `46`.

Each class has:
- **2,400 training samples**
- **400 testing samples**

### Dataset Summary

- **Total samples:** 131,600
- **Number of classes:** 47
- **Training/testing split:** 85.71% / 14.29%
- **Image resolution:** 28 × 28 pixels
- **Image type:** Grayscale
- **Class distribution:** Balanced

The balanced class distribution ensures that each category contributes equally to the training and testing datasets, reducing potential class imbalance bias during model training and evaluation.