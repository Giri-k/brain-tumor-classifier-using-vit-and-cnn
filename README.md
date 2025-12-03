# Brain Tumor Classification from MRI Images

A comprehensive deep learning project for classifying brain tumors from MRI images using multiple architectures including CNNs and Vision Transformers. This project implements baseline models, transfer learning approaches, and explainable AI techniques to classify brain MRI scans into four categories: glioma, meningioma, no tumor, and pituitary tumor.

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Features](#features)
- [Models Implemented](#models-implemented)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Technologies Used](#technologies-used)

## 🎯 Overview

This project implements and compares multiple deep learning architectures for brain tumor classification from MRI images. The workflow includes:

1. **Data Analysis**: Exploratory data analysis of the MRI dataset
2. **Baseline Model**: Custom CNN architecture as a baseline
3. **Transfer Learning**: Fine-tuning pretrained models (ResNet50, VGG16, ViT)
4. **Model Evaluation**: Comprehensive testing and comparison of all models
5. **Explainable AI**: Grad-CAM visualizations to understand model decisions
6. **Data Augmentation**: Visualization and implementation of augmentation techniques

## 📊 Dataset

The project uses the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle, which contains MRI images classified into four categories:

- **Glioma**: A type of tumor that occurs in the brain and spinal cord
- **Meningioma**: A tumor that arises from the meninges
- **No Tumor**: Healthy brain scans without tumors
- **Pituitary**: Tumors in the pituitary gland

The dataset is split into:
- **Training**: Used for model training (80% train, 20% validation split)
- **Testing**: Separate test set for final evaluation

## 📁 Project Structure

```
ml project/
├── download_kaggle_ds.ipynb          # Download dataset from Kaggle
├── data_analysis.ipynb               # Exploratory data analysis
├── baseline_cnn.ipynb                # Custom CNN baseline model
├── transfer_lerning_training_model.ipynb  # Train transfer learning models
├── transfer_learning_testing_model.ipynb  # Test and compare all models
├── visualize_augmentation.ipynb      # Visualize data augmentation
├── xai.ipynb                         # Explainable AI with Grad-CAM
└── README.md                         # This file
```

## ✨ Features

- **Multiple Architectures**: Comparison of CNN and Transformer-based models
- **Transfer Learning**: Fine-tuning pretrained models for better performance
- **Data Augmentation**: Medical-image appropriate augmentation techniques
- **Model Comparison**: Side-by-side evaluation of different architectures
- **Explainable AI**: Grad-CAM heatmaps to visualize model attention
- **Comprehensive Metrics**: Classification reports, confusion matrices, and accuracy comparisons

## 🤖 Models Implemented

### 1. Baseline CNN (`baseline_cnn.ipynb`)
- Custom simple CNN architecture
- 3 convolutional blocks with max pooling
- Fully connected classifier with dropout
- **Test Accuracy**: ~94.7%

### 2. Transfer Learning Models (`transfer_lerning_training_model.ipynb`)

#### ResNet50
- Pretrained ResNet50 with fine-tuning
- Freezes early layers, unfreezes layer4
- **Validation Accuracy**: ~98%

#### VGG16
- Pretrained VGG16 with fine-tuning
- Freezes feature extractor, trains classifier
- **Validation Accuracy**: ~96%

#### Vision Transformer (ViT)
- Google's ViT-Base pretrained model
- Fine-tuned for 4-class classification
- Transformer-based architecture

### 3. Model Variants Tested
- Models trained with and without data augmentation
- Pretrained vs. from-scratch training
- Comprehensive comparison in `transfer_learning_testing_model.ipynb`

## 🚀 Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for training)
- Jupyter Notebook

### Required Packages

```bash
pip install torch torchvision
pip install transformers
pip install matplotlib seaborn scikit-learn
pip install pillow numpy
pip install grad-cam
```

Or install all at once:

```bash
pip install torch torchvision transformers matplotlib seaborn scikit-learn pillow numpy grad-cam
```

### Dataset Setup

1. Run `download_kaggle_ds.ipynb` to download the dataset from Kaggle
2. The dataset will be extracted into `Training/` and `Testing/` directories

**Note**: You may need Kaggle API credentials to download the dataset. Set up your Kaggle API key as described in the [Kaggle API documentation](https://www.kaggle.com/docs/api).

## 📖 Usage

### 1. Data Analysis
```python
# Run data_analysis.ipynb
# Analyzes class distribution, pixel intensity, and average images
```

### 2. Train Baseline Model
```python
# Run baseline_cnn.ipynb
# Trains a custom CNN and saves to saved_models/simple_cnn_brain_tumor.pth
```

### 3. Train Transfer Learning Models
```python
# Run transfer_lerning_training_model.ipynb
# Trains ResNet50, VGG16, and ViT models
# Models saved to saved_models_without_augment/
```

### 4. Evaluate Models
```python
# Run transfer_learning_testing_model.ipynb
# Tests all trained models and generates comparison metrics
```

### 5. Visualize Augmentations
```python
# Run visualize_augmentation.ipynb
# Shows how data augmentation transforms the images
```

### 6. Explainable AI
```python
# Run xai.ipynb
# Generates Grad-CAM heatmaps showing model attention
```

## 📈 Results

### Baseline CNN Performance
- **Overall Accuracy**: 94.74%
- **Per-class Performance**:
  - Glioma: 95.00% recall
  - Meningioma: 84.31% recall
  - No Tumor: 99.75% recall
  - Pituitary: 98.33% recall

### Transfer Learning Models
- **ResNet50**: Achieved ~98% validation accuracy
- **VGG16**: Achieved ~96% validation accuracy
- **ViT**: Transformer-based model for comparison

*Note: Specific test set results may vary. Run the notebooks to see current performance metrics.*

## 🛠️ Technologies Used

- **PyTorch**: Deep learning framework
- **Torchvision**: Pre-trained models and data utilities
- **Transformers (Hugging Face)**: Vision Transformer implementation
- **Grad-CAM**: Explainable AI visualization
- **Matplotlib & Seaborn**: Visualization
- **Scikit-learn**: Evaluation metrics
- **NumPy & PIL**: Image processing

## 📝 Notes

- All models use ImageNet normalization statistics
- Images are resized to 224x224 pixels
- Training uses Adam optimizer with learning rate 1e-4
- Models are trained for 10 epochs (configurable)
- GPU acceleration is automatically detected and used if available

## 🔬 Data Augmentation

The project implements medical-image appropriate augmentations:
- **RandomHorizontalFlip**: Mirrors brain scans (tumors can appear on either side)
- **RandomRotation**: Simulates slight head tilt in MRI scanner
- **RandomAffine**: Simulates off-center positioning or zoom variations

Color jitter is intentionally avoided as pixel intensity is crucial for medical imaging.

## 🎓 Explainable AI

The `xai.ipynb` notebook uses Grad-CAM to visualize which regions of the MRI images the models focus on when making predictions. This helps:
- Validate that models are looking at relevant regions
- Build trust in model predictions
- Identify potential biases or issues

## 📄 License

This project is for educational and research purposes. Please ensure you comply with the dataset's license terms from Kaggle.

## 🤝 Contributing

Feel free to fork this project and submit pull requests for improvements.

## 📧 Contact

For questions or issues, please open an issue in the repository.

---

**Disclaimer**: This project is for educational purposes only. It should not be used for actual medical diagnosis without proper validation and regulatory approval.

