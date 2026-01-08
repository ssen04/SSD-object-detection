# SSD Object Detection - Assignment 3

## Overview
This project implements a **custom SSD (Single Shot Multibox Detector)** for detecting 4 classes: person, cat, dog, and background. The model generates bounding boxes and class confidence scores for objects in images, with visualization of predictions for evaluation.

Due to ZIP file size limits for Canvas submission, **test results can be found here**:  
[Google Drive Test Results](https://drive.google.com/drive/folders/1hMC4Igl4etzaSG4NPkHDwy1EmcvvxI6p?usp=sharing)

## How to Run

1. **Update Directory Paths**  
   In `main.py` and `utils.py`, replace the hardcoded dataset path:
   with your local dataset directory.  
- `main.py`: lines 53, 54, 56, 57, 60, 269, 295  
- `utils.py`: line 404  

Or use your editor’s search & replace function (Ctrl+F or Cmd+F) to update all occurrences.

2. **Run Training and Evaluation**
- Train and validate the model:
  ```
  python main.py
  ```
- Evaluate the model on test images:
  ```
  python main.py --test
  ```
Test mode will generate predicted bounding boxes with class labels and confidence scores.

## Model Details
- **Input Image Size:** 320×320  
- **Backbone:** Convolutional layers with BatchNorm and ReLU, reducing spatial size from 320×320 → 10×10, 5×5, 3×3, 1×1 while increasing depth from 3→512 channels  
- **Multi-scale Feature Maps:** Extracts features at multiple resolutions for varying object sizes  
- **Prediction Heads:** Separate layers for bounding box and class confidence predictions  
- **Bounding Boxes:** 540 default boxes per image across all feature maps  
- **Loss Function:**  
- Classification: Binary Cross-Entropy  
- Bounding Box Regression: Smooth L1 Loss on positive-object boxes  
- Total Loss = Classification Loss + Bounding Box Regression Loss  
- **Non-Maximum Suppression (NMS):** Removes redundant predictions with IoU > 0.5

## Data Augmentation
Implemented using **Albumentations**:
- Horizontal and vertical flips  
- BBox-safe random crops  
- Resizing to 320×320  
- Robust handling for bounding boxes that are cropped out  

## Evaluation
- **Confidence Threshold:** 0.8 for cleanest results  
- **Performance:** Works best for clearly visible objects (people) in simple backgrounds. Fails for occluded, small, or sideways-facing objects.  
- **Metrics:** Precision, recall, and mAP calculated with `generate_mAP()` in `utils.py`  
- **Visualization:** `visualize_pred()` shows ground truth (blue) and predicted boxes (red), along with class labels and confidence scores  

## Notes
- Training on Mac MPS takes ~15 minutes per epoch; limited training may affect generalization  
- Longer training, larger datasets, and stronger augmentation could improve results  
- Code paths must be updated to match your local environment before running
