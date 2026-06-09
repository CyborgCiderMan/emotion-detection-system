# 😊 Emotion Detection System

## Overview

This project implements a Deep Learning based Emotion Detection System using PyTorch and the FER2013 dataset.

A custom Convolutional Neural Network (CNN) was designed and trained from scratch to classify facial expressions into seven emotion categories.

The project includes:

* Data preprocessing and augmentation
* Train/Validation/Test pipeline
* Custom CNN architecture
* Mixed Precision Training (AMP)
* AdamW Optimizer
* Learning Rate Scheduling
* Early Stopping
* Checkpoint Saving
* SafeTensor Model Serialization
* Performance Evaluation and Visualization

---

## Dataset

FER2013 Dataset

Emotion Classes:

* Angry
* Disgust
* Fear
* Happy
* Neutral
* Sad
* Surprise

Image Size:

48 × 48 grayscale facial images

---

## Technologies Used

### Programming Language

* Python

### Deep Learning Framework

* PyTorch

### Libraries

* TorchVision
* NumPy
* Pandas
* Matplotlib
* Seaborn
* Pillow
* SafeTensors

---

## Model Architecture

Custom CNN implemented using PyTorch `nn.Module`.

Architecture:

Input (1×48×48)

↓

Conv2D (32)

↓

Conv2D (64)

↓

Conv2D (128)

↓

Conv2D (256)

↓

Fully Connected Layer (512)

↓

Output Layer (7 Classes)

---

## Training Configuration

Optimizer:

AdamW

Loss Function:

CrossEntropyLoss

Scheduler:

ReduceLROnPlateau

Mixed Precision:

Automatic Mixed Precision (AMP)

Regularization:

* Dropout
* Weight Decay
* Data Augmentation

---

## Results

### Validation Accuracy

63.84%

### Test Accuracy

63.04%

### Classification Performance

Strong Performance:

* Happy
* Surprise
* Neutral

Challenging Classes:

* Fear
* Disgust

These classes are commonly difficult due to visual similarity and class imbalance in FER2013.

---

## Features

* Custom CNN Architecture
* GPU Accelerated Training
* Automatic Mixed Precision
* Learning Rate Scheduling
* Early Stopping
* Checkpoint Saving
* SafeTensor Model Saving
* Confusion Matrix Visualization
* Per-Class Accuracy Analysis
* Single Image Inference

---

## Repository Structure

emotion-detection-system/

├── app/

├── data/

│   ├── train/

│   ├── val/

│   └── test/

├── images/

│   ├── accuracy_curve.png

│   ├── loss_curve.png

│   ├── confusion_matrix.png

│   └── per_class_accuracy.png

├── models/

│   ├── best_model.pt

│   ├── best_model.safetensors

│   └── checkpoint.pt

├── notebooks/

│   └── emotion_detection.ipynb

├── README.md

└── requirements.txt

---

## Future Improvements

### Model Improvements

* Class Weighted Loss
* Focal Loss
* Stronger Data Augmentation
* Residual CNN Architecture
* EfficientNet-Based Classifier
* Vision Transformer (ViT)
* Hyperparameter Optimization

### Dataset Improvements

* FER+
* RAF-DB
* AffectNet

### Deployment Improvements

* Real-Time Webcam Emotion Detection
* Face Detection using OpenCV
* Streamlit Web Application
* FastAPI Backend
* Docker Deployment

### Advanced Features

* Multi-Face Emotion Detection
* Emotion Tracking Over Time
* Emotion Analytics Dashboard
* Emotion Detection from Video Streams

---

## Key Learnings

* Computer Vision
* Deep Learning
* CNN Architecture Design
* Mixed Precision Training
* Model Evaluation
* PyTorch Training Pipelines
* Performance Optimization

---

## Author

Built as a Computer Vision and Deep Learning portfolio project demonstrating end-to-end model development, training, evaluation, and deployment preparation using PyTorch.
