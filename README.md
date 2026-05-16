# Deepfake Detection

This repository contains a PyTorch-based deep learning project to detect deepfake images. It features a complete pipeline from model training to a fully functional interactive web application with explainability.

The application leverages **MTCNN** for face detection, **InceptionResnetV1** for classification, and **Grad-CAM** to visualize which parts of the face the model focuses on when making a prediction.

## Features

- **Face Detection:** Automatically extracts faces from uploaded images using MTCNN.
- **Deepfake Classification:** Classifies the extracted face as "Real" or "Fake" using a fine-tuned InceptionResnetV1 model.
- **Explainable AI (Grad-CAM):** Generates a heatmap overlay on the face to visually explain the model's prediction.
- **Interactive Web Interface:** Provides an easy-to-use Gradio web app for real-time inference.
- **Training Pipeline:** Includes a script to fine-tune the model on your own dataset.

## Project Structure

- `Deepfake_detection.py`: The main script that runs the Gradio web application for inference. It handles image upload, face extraction, prediction, and Grad-CAM visualization.
- `train.py`: The training script used to fine-tune the pre-trained InceptionResnetV1 model on a dataset of real and fake faces.
- `requirements.txt`: List of dependencies required to run the project.

## Dataset

The dataset used to train this model is the **Deepfake Dataset** by Aryan Singh, available on Kaggle:
[https://www.kaggle.com/datasets/aryansingh16/deepfake-dataset](https://www.kaggle.com/datasets/aryansingh16/deepfake-dataset)

To train the model yourself, download the dataset and extract it. Update the dataset paths in `train.py` to point to your local `train` and `valid` directories.

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Neha140506/deep-fake-detection.git
   cd deep-fake-detection
   ```

2. **Install the dependencies:**
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The project requires PyTorch. Ensure you install the version compatible with your CUDA version if you plan to use GPU acceleration).*

## Usage

### 1. Training the Model

If you want to train or fine-tune the model yourself:

1. Download the dataset from Kaggle.
2. Open `train.py` and modify the dataset paths (`root=r"..."`) to match the location of your downloaded dataset.
3. Run the training script:
   ```bash
   python train.py
   ```
4. The trained model weights will be saved as `trainedmodel++.pth`.

### 2. Running the Web Application

To use the deepfake detection web app:

1. Ensure you have the trained model weights. Update the `checkpoint` path in `Deepfake_detection.py` to point to your `.pth` file.
2. Run the Gradio app:
   ```bash
   python Deepfake_detection.py
   ```
3. Open the provided local URL (usually `http://127.0.0.1:7860/`) in your browser.
4. Upload an image. The app will output the confidence scores for "Real" and "Fake", along with a Grad-CAM explainability heatmap overlaid on the detected face.

## Technologies Used

- **PyTorch** & **Torchvision**: For model building, training, and transformations.
- **facenet-pytorch**: For MTCNN face detection and InceptionResnetV1 architecture.
- **pytorch-grad-cam**: For model explainability heatmaps.
- **Gradio**: For building the interactive web UI.
- **OpenCV** & **Pillow**: For image processing.
