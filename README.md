# tumor_detection
Brain Tumor Segmentation using ResUNet An end-to-end deep learning project for brain tumor segmentation from MRI images using ResUNet, custom data generators, and Focal Tversky loss, with visualization of predicted masks against ground truth.

# 🧠 Brain Tumor Segmentation using ResUNet

This project implements an **AI-based brain tumor segmentation system** using **ResUNet** on MRI brain images.  
The goal is to accurately identify and segment tumor regions at the **pixel level** and visualize the results by comparing **ground truth masks** with **AI-predicted masks**.

---

## 📌 Project Overview

Brain tumor segmentation is a critical task in medical image analysis.  
This project uses **deep learning** to automate tumor localization from MRI scans, helping improve accuracy and efficiency in diagnosis support systems.

### Key Features
- ResUNet-based segmentation model
- Custom data generator for efficient image loading
- Focal Tversky loss to handle class imbalance
- Absolute path handling for robust file loading
- Visualization of predictions vs ground truth

---

Healthcare AI Datasets/
│
├── Brain_MRI/
│ ├── TCGA_xxxx_xxxxxxxx/
│ │ ├── image_1.tif
│ │ ├── image_1_mask.tif
│ │ ├── image_2.tif
│ │ ├── image_2_mask.tif
│ │ └── ...
│
├── main.ipynb
├── utilities.py


Each MRI image has a corresponding **binary mask** indicating tumor regions.

---

## 🧠 Model Details

- **Architecture**: ResUNet  
- **Task**: Binary Image Segmentation  
- **Input Size**: 256 × 256 × 3  
- **Output Size**: 256 × 256 × 1  

---

## 🧪 Loss Functions

To address class imbalance in medical images, the following loss functions are used:

- **Tversky Loss**
- **Focal Tversky Loss**

These loss functions improve segmentation performance by penalizing false negatives more strongly.

---

## ⚙️ Custom Data Generator

A custom data generator is implemented using `tf.keras.utils.Sequence` to:
- Load large MRI images efficiently
- Ensure correct image–mask pairing
- Reduce memory usage
- Support batch-wise training

**Generator Output**


---

## 🔍 Prediction Pipeline

The trained model predicts tumor regions on unseen MRI images.  
The pipeline outputs:
- Image ID
- Predicted tumor mask
- Tumor presence indicator (`has_mask`)

---

## 📊 Visualization

Results are visualized in a grid format showing:

1. Original Brain MRI  
2. Ground Truth Mask  
3. AI Predicted Mask  
4. MRI with Ground Truth Overlay  
5. MRI with AI Predicted Overlay  

**Overlay Colors**
- 🔴 Red → Ground Truth Tumor
- 🟢 Green → AI Predicted Tumor

---

## 🚀 How to Run the Project

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/brain-tumor-segmentation.git
cd brain-tumor-segmentation
pip install -r requirements.txt


## 🗂️ Dataset Structure

