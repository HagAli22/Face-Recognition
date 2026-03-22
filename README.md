# Face Recognition using ArcFace and MTCNN

A real-time facial recognition pipeline built with Python, utilizing MTCNN for highly accurate face detection and ArcFace/TensorFlow for robust facial feature extraction and classification.

## Overview

This project implements an end-to-end computer vision system capable of detecting, extracting, and classifying faces from video streams. 

### Key Features:
- **Face Detection:** Uses **MTCNN** (Multi-task Cascaded Convolutional Networks) via PyTorch to accurately locate and crop faces from video frames.
- **Data Processing:** Automates the extraction and saving of Region of Interest (ROI) images using **OpenCV**.
- **Face Recognition:** Leverages deep learning models deployed via **TensorFlow/Keras** (employing ArcFace methodologies) to classify and verify identities.

## Technologies Used
- Python
- OpenCV
- PyTorch (MTCNN)
- TensorFlow / Keras
- NumPy, Pandas, Matplotlib

## Usage

1. **Face Data Extraction:** The script reads a video file (e.g., `20251118_174259.mp4`), detects faces using MTCNN, and saves the cropped faces into a designated data folder (e.g., `data Recognition/`).
2. **Model Training:** Captured face images are resized and preprocessed to train the Keras/TensorFlow classification model.
3. **Recognition:** The trained model predicts and verifies identities from the processed dataset.
