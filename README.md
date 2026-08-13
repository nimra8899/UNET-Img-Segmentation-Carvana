# 🚗 Carvana U-Net Image Segmentation

A deep learning web application that uses a **U-Net model built with PyTorch** to perform image segmentation on car images from the **Carvana Image Masking Challenge** dataset.

The application provides a simple web interface where users can upload a car image and generate its segmentation mask.

---

## 📌 Project Overview

Image segmentation is a computer vision task where each pixel in an image is classified according to the object it belongs to.

In this project, a **U-Net convolutional neural network** is trained to identify the pixels belonging to a car.

The trained model is integrated into a **FastAPI** application that allows users to:

1. Upload a car image.
2. Send the image to the trained U-Net model.
3. Generate a binary segmentation mask.
4. View the original image and predicted mask.

---

## ✨ Features

- 🚗 Car image segmentation
- 🧠 U-Net deep learning architecture
- 🔥 PyTorch implementation
- ⚡ FastAPI backend
- 🖼️ Image upload through a web interface
- 🎭 Binary segmentation mask generation
- 📐 Automatic image preprocessing
- 🔄 Mask resized back to the original image dimensions
- 💻 CPU/GPU support
- 🌐 Ready for deployment

---

## 🖥️ Application

The application provides a simple interface for uploading a car image.

### Upload Image

Users can select a car image and click **"Segment Image"**.

### Segmentation Result

The application displays:

- Original car image
- Predicted segmentation mask

The white region represents the detected car while the black region represents the background.

---

## 🏗️ Project Structure

```text
UNET-Img-Segmentation-Carvana/
│
├── app.py
├── model.py
├── best_model.pth
├── requirements.txt
├── README.md
├── .gitignore
├── .gitattributes
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
