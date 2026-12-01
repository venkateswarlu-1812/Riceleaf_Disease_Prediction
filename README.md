# 🌾 Rice Leaf Disease Classification Using Deep Learning

![Python](https://img.shields.io/badge/Python-3.x-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Google Colab](https://img.shields.io/badge/Google-Colab-yellow)
![Gradio](https://img.shields.io/badge/Gradio-Web%20Application-green)

## 📌 Project Overview

**Project ID: PRCP-1001 — Rice Leaf Disease Detection**

Rice leaf diseases significantly affect crop quality and agricultural productivity. Traditional disease identification relies on manual inspection, which can be time-consuming and requires expertise.

This project implements a deep learning-based image classification system to identify three major rice leaf diseases. Six deep learning architectures are trained and compared to identify a suitable classification model. The selected model is integrated into an interactive Gradio interface for image-based disease prediction.

## 🎯 Project Objectives

- Develop an automated rice leaf disease classification system.
- Perform comprehensive data cleaning, preprocessing and exploratory data analysis.
- Train and compare six deep learning architectures.
- Analyse the impact of different data augmentation techniques.
- Evaluate model performance using multiple classification metrics.
- Develop a user-friendly interface for disease prediction.

## 📂 Dataset Description

The recorded cleaned dataset contains 119 rice leaf images distributed across three disease categories.

| Disease | Number of Images |
|---|---:|
| Bacterial Leaf Blight | 40 |
| Brown Spot | 40 |
| Leaf Smut | 39 |
| **Total** | **119** |

### Dataset Splitting

| Dataset | Percentage | Recorded Images |
|---|---:|---:|
| Training | 60% | 71 |
| Validation | 20% | 24 |
| Testing | 20% | 24 |

Stratified group-based splitting is implemented to maintain class balance and reduce potential data leakage.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| TensorFlow & Keras | Deep learning model development |
| NumPy | Numerical computations |
| Pandas | Data manipulation and analysis |
| Matplotlib & Seaborn | Data visualization |
| Scikit-learn | Dataset splitting and evaluation |
| Pillow | Image processing |
| ImageHash | Duplicate image detection |
| Gradio | Interactive prediction interface |
| Google Colab | GPU-based model training |

## 🔄 Project Workflow

```text
Dataset Collection
        ↓
Data Cleaning
        ↓
Image Preprocessing
        ↓
Exploratory Data Analysis
        ↓
Train / Validation / Test Split
        ↓
Data Augmentation
        ↓
Training Six Deep Learning Models
        ↓
Performance Evaluation
        ↓
Best Model Selection
        ↓
Augmentation Analysis
        ↓
Gradio Prediction Interface
```

## 🧹 Data Cleaning and Preprocessing

The following techniques are implemented to improve data quality and model reliability:

- Detection and removal of corrupted or unreadable images.
- Exact duplicate detection using pixel hashing.
- Near-duplicate detection and grouping using difference hashing.
- Conversion of images into RGB format.
- Resizing all images to 224 × 224 pixels.
- Architecture-specific normalization within each model.
- Data leakage verification across dataset splits.

## 📊 Exploratory Data Analysis

Exploratory data analysis is performed to understand the dataset characteristics before training.

The analysis includes class distribution, sample image visualization, original image dimensions, aspect ratio distribution, colour intensity and brightness analysis.

These observations help identify potential challenges related to image quality, class imbalance and preprocessing.

## 🧠 Deep Learning Models

Six deep learning architectures are implemented and compared.

| Model | Training Approach |
|---|---|
| Custom CNN | Training from scratch |
| MobileNetV2 | Transfer learning |
| EfficientNetB0 | Transfer learning |
| DenseNet121 | Transfer learning |
| MobileNetV3Small | Transfer learning |
| ResNet50V2 | Transfer learning |

The Custom CNN serves as the baseline model, while the remaining five architectures utilize ImageNet-pretrained feature extractors with frozen backbone layers and trainable classification heads.

## ⚙️ Model Training Configuration

| Parameter | Configuration |
|---|---|
| Input image size | 224 × 224 × 3 |
| Number of classes | 3 |
| Epochs | 40 per experiment |
| Batch size | 16 |
| Initial learning rate | 0.001 |
| Optimizer | Adam |
| Output activation | Softmax |
| Dropout | 0.4 |
| Early stopping | Disabled |
| Model checkpoint | Best validation loss |
| Learning rate scheduler | ReduceLROnPlateau |

All models are configured to complete 40 epochs without early stopping. The best validation-loss checkpoint is retained for evaluation.

## 🔬 Data Augmentation Experiments

MobileNetV2 is used to analyse the impact of four different augmentation strategies.

| Experiment | Augmentation Techniques |
|---|---|
| Experiment 1 | No augmentation |
| Experiment 2 | Horizontal and vertical flipping |
| Experiment 3 | Flipping, rotation and zoom |
| Experiment 4 | Geometric transformations, brightness and contrast |

All experiments use consistent dataset splits, random seeds and training configurations to improve comparison reliability.

## 📈 Model Performance Evaluation

The models are evaluated using the following performance metrics:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Classification Report
- Confusion Matrix
- Training and Validation Loss
- Training and Validation Accuracy
- Model Parameter Count
- Training Time

The final model is selected based on validation macro F1-score, with validation loss used to resolve ties. The held-out test dataset is used to assess generalization performance.

Final performance scores are generated automatically when the updated notebook is executed.

## 💻 Prediction and Deployment

The selected model is integrated into a Gradio-based interactive web interface.

The application allows users to:

1. Upload a rice leaf image.
2. Preprocess the uploaded image automatically.
3. Predict the rice leaf disease category.
4. Display classification scores for all three diseases.

The application is designed as an educational prototype for automated agricultural disease identification.

## 📁 Project Structure

```text
RiceLeaf-Disease-Classification/
│
├── RiceLeaf_Prediction_Updated.ipynb
├── README.md
│
├── Dataset/
│   ├── Bacterial Leaf Blight/
│   ├── Brown Spot/
│   └── Leaf Smut/
│
└── Outputs/
    ├── Trained Models
    ├── Performance Metrics
    ├── Confusion Matrices
    ├── Training Curves
    └── Augmentation Results
```

The above represents the logical project structure. Actual dataset folder names and generated output paths can be configured in the notebook.

## 🚀 How to Run the Project

1. Download the project notebook.
2. Open the notebook in Google Colab.
3. Upload the rice leaf dataset to Google Drive.
4. Enable GPU acceleration using **Runtime → Change runtime type → T4 GPU**.
5. Mount Google Drive and configure the dataset and output directory paths.
6. Execute all notebook cells sequentially.
7. Review model comparison and augmentation results.
8. Run the Gradio interface to classify rice leaf images.

### Required Libraries

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn pillow imagehash gradio
```

## 🚧 Challenges Faced

- Limited dataset availability increased the possibility of overfitting.
- Duplicate and similar images required careful identification to reduce data leakage.
- Different image dimensions and aspect ratios created preprocessing challenges.
- Different pretrained architectures required model-specific normalization techniques.
- Model generalization required regularization, learning-rate scheduling and best-model checkpoint selection.

## 🔮 Future Enhancements

- Expand the dataset with diverse real-world agricultural images.
- Include healthy rice leaves and additional disease categories.
- Implement stratified cross-validation for more reliable evaluation.
- Explore fine-tuning of pretrained model layers.
- Integrate Grad-CAM for explainable disease predictions.
- Investigate aspect-ratio-preserving image preprocessing.
- Develop a mobile-friendly application for field-level disease detection.

## 📝 Conclusion

This project demonstrates the application of deep learning techniques for automated rice leaf disease classification. Six architectures are trained and evaluated to identify a suitable model based on validation performance. Data cleaning, preprocessing, augmentation and regularization techniques are incorporated to improve model reliability. The selected model is integrated into an interactive Gradio interface for image-based prediction. Further improvements in dataset diversity and model validation could support more reliable real-world agricultural applications.

---

**Domain:** Artificial Intelligence | Deep Learning | Computer Vision | Agriculture

**Project Type:** Multiclass Image Classification

**Keywords:** Rice Leaf Disease Detection, CNN, Transfer Learning, MobileNetV2, EfficientNetB0, DenseNet121, MobileNetV3Small, ResNet50V2, TensorFlow, Gradio.
