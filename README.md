# Emotion Recognition Using Hybrid Deep Learning and Multimodal Fusion

## 1. Project Overview

This project presents a deep learning-based **multimodal emotion recognition system** that identifies human emotions from video recordings by combining visual information (facial expressions and movements) with audio information (speech characteristics).

Human emotions are expressed through multiple behavioral signals. Relying on only facial expressions or speech may not capture the complete emotional context. This project explores hybrid deep learning architectures that extract complementary information from video and audio and combine these features using attention-based and gated fusion techniques.

The project uses the **CREMA-D (Crowd-sourced Emotional Multimodal Actors Dataset)** and investigates multiple architectures, including:

- Vision Transformer (ViT)
- 3D Convolutional Neural Network (R3D-18)
- Convolutional Recurrent Neural Network (CRNN)
- Cross-Modal Attention
- Gated Multimodal Unit (GMU)
- Stacked Ensemble Learning

## 2. Project Objectives

- Develop deep learning models for recognizing emotions from audio-visual video data.
- Extract spatial and temporal features from facial expressions and video sequences.
- Learn emotional characteristics from speech signals using audio feature extraction.
- Explore attention-based and gated multimodal fusion techniques.
- Compare individual model architectures and investigate ensemble learning.
- Evaluate model performance using classification and statistical evaluation metrics.

## 3. Dataset

This project uses the **CREMA-D dataset**, which contains audio-visual recordings of actors expressing different emotions.

**Dataset Source:** [CREMA-D GitHub Repository](https://github.com/CheyneyComputerScience/CREMA-D)

The implementation retrieves video data from the CREMA-D repository's `VideoFlash` directory. The notebooks parse emotion labels from video filenames and prepare the corresponding data for model training and evaluation.

### Emotion Classes

| Label | Emotion |
|---|---|
| ANG | Angry |
| DIS | Disgust |
| FEA | Fear |
| HAP | Happy |
| NEU | Neutral |
| SAD | Sad |

## 4. System Architecture and Models

The repository contains five Jupyter notebooks implementing different deep learning architectures.

### 4.1 ViT-CNN-Based Audio-Visual Emotion Recognition

**Notebook:** `video-emotion-vit-cnn.ipynb`

This model uses a Vision Transformer (ViT-B/16) for visual feature extraction and a CNN-based audio encoder for speech feature learning.

**Key Components:**

- Video frames are sampled from input clips.
- ViT-B/16 extracts spatial features from individual frames.
- A temporal Transformer learns relationships across video frames.
- CNN layers extract acoustic patterns from Mel spectrograms.
- Cross-modal attention combines visual and audio representations.
- The fused representation is used for emotion classification.

### 4.2 R3D-18 and CRNN with GMU Fusion

**Notebook:** `video-emotion-r3d-18-crnn.ipynb`

This architecture combines a 3D CNN-based video encoder with an audio-based CRNN network.

**Key Components:**

- R3D-18 extracts spatial and temporal features from video sequences.
- CNN layers extract local features from log-Mel spectrograms.
- Bidirectional GRU layers learn temporal relationships in speech features.
- Attention-based pooling generates an audio representation.
- The Gated Multimodal Unit (GMU) adaptively combines audio and visual features.
- The fused representation is passed to the emotion classification layer.

### 4.3 R3D-18, CRNN, and GMU Fusion Model

**Notebook:** `video-emotion-gmu-fusion.ipynb`

This notebook implements an audio-visual emotion recognition model using R3D-18 for video feature extraction and CRNN for audio feature extraction.

The GMU learns modality-dependent gates to determine how visual and audio information contribute to the final fused representation. This allows the model to adaptively combine information from both modalities before emotion classification.

### 4.4 Stacked Ensemble Emotion Classification

**Notebook:** `video-emotion-stacking-model.ipynb`

This notebook explores a stacked ensemble architecture that combines predictions from two complementary models:

- **Model A:** ViT-based video feature extraction with cross-modal attention.
- **Model B:** R3D-18 video feature extraction with CRNN audio processing and GMU fusion.

The notebook uses Group K-Fold validation based on actor groups to generate out-of-fold predictions. A Logistic Regression meta-classifier combines predictions from the base models to produce the final emotion classification.

### 4.5 Audio-Visual Emotion Recognition

**Notebook:** `video-emotion.ipynb`

This notebook implements an audio-visual emotion recognition pipeline using a ViT-B/16-based video encoder, temporal Transformer layers, and an audio CNN branch.

It includes:

- Data acquisition
- Exploratory data analysis
- Data preprocessing
- Visual and audio feature extraction
- Model training
- Model evaluation

## 5. Repository Structure

```text
Emotion-Recognition-Using-Hybrid-Deep-Learning-and-Multimodal-Fusion/
│
├── video-emotion.ipynb
├── video-emotion-vit-cnn.ipynb
├── video-emotion-r3d-18-crnn.ipynb
├── video-emotion-gmu-fusion.ipynb
├── video-emotion-stacking-model.ipynb
│
└── README.md
```

## 6. Technologies and Libraries

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch, Torchvision |
| Data Processing | NumPy, Pandas |
| Video Processing | OpenCV |
| Audio Processing | Librosa |
| Machine Learning | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Progress Monitoring | TQDM |
| Development Environment | Jupyter Notebook, Kaggle Notebook |

## 7. Installation and Requirements

A GPU-enabled environment is recommended because training video-based deep learning architectures can require substantial computational resources.

### Recommended Environment

- Python 3.x
- Jupyter Notebook or Kaggle Notebook
- NVIDIA GPU with CUDA support (recommended)
- Internet access for downloading CREMA-D video data and pretrained model weights
- Sufficient storage for downloaded videos, extracted features, caches, and model checkpoints

### Install Required Libraries

Run the following command in a notebook cell or terminal:

```bash
pip install numpy pandas matplotlib seaborn opencv-python librosa tqdm scikit-learn requests
```

Install PyTorch and Torchvision using the installation command appropriate for your system and CUDA version:

[PyTorch Installation Guide](https://pytorch.org/get-started/locally/)

The notebooks use pretrained Torchvision model weights, which may be downloaded automatically during execution.

## 8. How to Run the Project

### Run Locally Using Jupyter Notebook

**Step 1: Clone the repository**

```bash
git clone https://github.com/Varu1801/Emotion-Recognition-Using-Hybrid-Deep-Learning-and-Multimodal-Fusion.git
```

**Step 2: Navigate to the project directory**

```bash
cd Emotion-Recognition-Using-Hybrid-Deep-Learning-and-Multimodal-Fusion
```

**Step 3: Install the required Python libraries**

```bash
pip install numpy pandas matplotlib seaborn opencv-python librosa tqdm scikit-learn requests
```

Configure a compatible PyTorch and Torchvision environment.

**Step 4: Launch Jupyter Notebook**

```bash
jupyter notebook
```

**Step 5: Open the notebook**

Select the notebook you want to execute from the Jupyter interface.

**Step 6: Execute the notebook**

Run the cells sequentially, starting from the first cell. The notebook code handles CREMA-D video data retrieval and preprocessing.

**Note:** GPU acceleration is strongly recommended. Running the training workflows on a CPU may take considerably longer. The ensemble notebook is particularly computationally intensive.

## 9. Data Processing and Evaluation

The notebooks implement the following stages of the emotion recognition pipeline:

1. **Data Acquisition:** Retrieve CREMA-D video clips and associated metadata.
2. **Exploratory Data Analysis:** Examine emotion distributions and dataset characteristics.
3. **Preprocessing:** Sample video frames, resize images, extract audio, and generate Mel spectrogram representations.
4. **Feature Extraction:** Learn visual and audio representations using the selected deep learning architectures.
5. **Feature Fusion:** Combine audio and visual features using attention-based or GMU-based approaches.
6. **Model Training:** Train the selected architectures using the prepared training data.
7. **Evaluation:** Assess model predictions on validation and held-out test data.

### Evaluation Metrics

The implementation evaluates model performance using metrics such as:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Classification Report

## 10. Expected Outputs

Depending on the notebook executed, the outputs include:

- Exploratory data analysis visualizations.
- Emotion class distribution plots.
- Training and validation performance.
- Model evaluation metrics.
- Confusion matrices and classification reports.
- Comparative performance visualizations.
- Trained model checkpoints and cached feature files.

The notebooks save intermediate data and model artifacts in their configured working directories.


## 11. Author

**Varalakshmi Devi Mangari Kurva**

Graduate Project – Master of Science in Computer Engineering

California State University, Northridge

---

*This repository contains the implementation notebooks associated with the graduate project "Emotion Recognition Using Hybrid Deep Learning and Multimodal Fusion."*
