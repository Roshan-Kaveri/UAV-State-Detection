# UAV Detection Project

## Description

This project implements a **machine learning–based UAV (drone) detection system** using time-series data. A 1D Convolutional Neural Network (CNN) is trained to classify UAV activity into multiple classes based on temporal feature patterns.

The project is intended for **academic and research purposes** and demonstrates end-to-end ML workflow: preprocessing, sequence generation, model training, and evaluation.

---

## Tech Stack

* Python
* TensorFlow / Keras
* Pandas, NumPy
* Scikit-learn
* Matplotlib

---

## Approach

* Load and preprocess UAV time-series data
* Encode labels and handle class imbalance using augmentation and class weights
* Convert data into fixed-length sequences
* Train a 1D CNN for multi-class classification
* Evaluate using accuracy, confusion matrix, and classification report

---

## Model

* Conv1D layers for temporal feature extraction
* Global Average Pooling
* Fully connected layers with Dropout
* Softmax output for multi-class prediction

---
