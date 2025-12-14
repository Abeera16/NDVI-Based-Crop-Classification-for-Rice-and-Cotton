# 🌾 NDVI-Based Crop Classification Using Machine Learning

A comprehensive machine learning project for classifying crops (Rice and Cotton) using NDVI (Normalized Difference Vegetation Index) time-series data with an interactive dashboard for model evaluation.

## 📋 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dashboard](#dashboard)
- [Models](#models)
- [Dataset](#dataset)

## 🎯 Overview

This project implements multiple machine learning models to classify crops based on NDVI values collected over 12 time periods. The system includes:
- Multiple supervised learning models (Random Forest, SVM, XGBoost, Bagging)
- Unsupervised learning models (K-Means, DBSCAN, Hierarchical, Gaussian Mixture)
- Interactive web dashboard for model evaluation
- Comprehensive preprocessing pipeline
- Visualization and evaluation tools

## ✨ Features

### Core Features
- ✅ Multiple ML model implementations
- ✅ Automated data preprocessing (scaling, encoding, SMOTE, outlier removal)
- ✅ Cross-validation and hyperparameter tuning
- ✅ Model persistence (saved as .pkl files)
- ✅ Comprehensive evaluation metrics

### Dashboard Features
- 🎨 Interactive web interface built with Streamlit
- 📤 Upload raw test data (CSV format)
- 🤖 Select from trained models
- 🔄 Automatic preprocessing pipeline
- 📊 Real-time evaluation metrics
- 📈 Interactive visualizations (confusion matrix, metrics, feature importance)
- 💾 Download predictions as CSV
- ⚠️ Error handling and validation

## 📁 Project Structure

```
ml-sem-project/
├── app.py                          # Main dashboard application
├── dashboard.py                    # Alternative dashboard
├── requirements.txt                # Core dependencies
├── requirements_dashboard.txt      # Dashboard dependencies
├── README.md                       # This file
│
├── data/
│   ├── raw/                       # Raw datasets
│   │   └── Crop-dataset.zip
│   └── processed/                 # Preprocessed datasets
│
├── models/                        # Trained models (.pkl files)
│   ├── bagging_best_2021_22.pkl
│   ├── bagging_default_2021_22.pkl
│   ├── rf_best_2021_22.pkl
│   ├── rf_default_2021_22.pkl
│   ├── svm_best_2021_22.pkl
│   ├── svm_default_2021_22.pkl
│   ├── xgb_best_2021_22.pkl
│   └── xgb_default_2021_22.pkl
│
├── src/                           # Source code modules
│   ├── evaluation.py              # Evaluation metrics
│   ├── feature_extraction.py     # Feature engineering
│   ├── plots.py                  # Visualization functions
│   ├── preprocessing.py          # Data preprocessing
│   └── utils.py                  # Utility functions
│
├── scripts/                       # Preprocessing scripts
│   ├── preprocess.py             # Main preprocessing pipeline
│   └── unsupervised_models.py    # Unsupervised learning
│
└── run_*.py                       # Model training scripts
    ├── run_bagging_model.py
    ├── run_rf_model.py
    ├── run_svm_model.py
    ├── run_xgb_model.py
    ├── run_kmeans_model.py
    ├── run_dbscan_model.py
    ├── run_hierarchical_model.py
    └── run_gaussian_mixture_model.py
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Step 1: Clone the Repository
```bash
cd ml-sem-project
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

#### For Model Training:
```bash
pip install -r requirements.txt
```

#### For Dashboard:
```bash
pip install -r requirements_dashboard.txt
```

#### Or Install All:
```bash
pip install -r requirements.txt
pip install -r requirements_dashboard.txt
```

## 💻 Usage

### Training Models

Run individual model training scripts:

```bash
# Random Forest
python run_rf_model.py

# Support Vector Machine
python run_svm_model.py

# XGBoost
python run_xgb_model.py

# Bagging Classifier
python run_bagging_model.py

# Unsupervised Models
python run_kmeans_model.py
python run_dbscan_model.py
python run_hierarchical_model.py
python run_gaussian_mixture_model.py
```

Each script will:
1. Load and preprocess data
2. Train default model
3. Perform grid search for hyperparameter tuning
4. Train best model
5. Save models to `models/` directory
6. Display evaluation metrics and visualizations

## 🎨 Dashboard

### Starting the Dashboard

```bash
streamlit run app.py
```

The dashboard will open in your default browser at `http://localhost:8501`

### Using the Dashboard

1. **Select Model**: Choose a trained model from the sidebar dropdown
2. **Upload Data**: Upload your test data CSV file
   - Must contain NDVI01-NDVI12 columns
   - Must contain 'label' column with 'rice' or 'cotton'
3. **View Preprocessing**: Check data validation and preprocessing steps
4. **Run Evaluation**: Click "Run Model Evaluation" button
5. **Analyze Results**: Explore metrics, confusion matrix, and visualizations
6. **Download Predictions**: Export predictions as CSV

### Dashboard Features

#### 📊 Metrics Display
- Accuracy
- Precision
- Recall
- F1-Score

#### 📈 Visualizations
- **Confusion Matrix**: Interactive heatmap
- **Classification Report**: Detailed per-class metrics
- **Class-wise Metrics**: Bar charts comparing performance
- **Predictions Table**: Sample predictions with confidence scores
- **Feature Importance**: Ranking of NDVI features (for tree-based models)

#### 🔧 Preprocessing Pipeline
The dashboard automatically applies:
1. ✅ Label Encoding (cotton=0, rice=1)
2. ✅ Standard Scaling (mean=0, std=1)
3. ❌ NO SMOTE (not applied to test data)
4. ❌ NO Outlier Removal (not applied to test data)

### Sample Test Data Format

```csv
NDVI01,NDVI02,NDVI03,NDVI04,NDVI05,NDVI06,NDVI07,NDVI08,NDVI09,NDVI10,NDVI11,NDVI12,label
0.45,0.48,0.51,0.54,0.57,0.60,0.58,0.55,0.52,0.49,0.46,0.43,cotton
0.52,0.55,0.58,0.61,0.64,0.67,0.65,0.62,0.59,0.56,0.53,0.50,rice
```

## 🤖 Models

### Supervised Learning Models

| Model | Default | Best (Tuned) | Features |
|-------|---------|--------------|----------|
| Random Forest | ✅ | ✅ | Feature importance, robust |
| SVM | ✅ | ✅ | Kernel-based, high accuracy |
| XGBoost | ✅ | ✅ | Gradient boosting, fast |
| Bagging | ✅ | ✅ | Ensemble method |

### Unsupervised Learning Models
- K-Means Clustering
- DBSCAN
- Hierarchical Clustering
- Gaussian Mixture Model

### Model Performance
Models are trained on 2021-22 data and tested on 2023 data, with additional splits for comprehensive evaluation.

## 📊 Dataset

### Data Description
- **Source**: NDVI time-series data for Rice and Cotton crops
- **Years**: 2021, 2022, 2023
- **Features**: 12 NDVI measurements (NDVI01-NDVI12)
- **Classes**: Rice, Cotton
- **Format**: CSV files

### Data Splits
1. **2021-22 Train → 2023 Test**
2. **2022-23 Train → 2021 Test**
3. **2021-23 Train → 2022 Test**

### Preprocessing Steps

#### Training Data:
1. Outlier removal using IQR method
2. SMOTE for class balancing
3. Standard scaling
4. Label encoding

#### Test Data:
1. Standard scaling (using training scaler)
2. Label encoding (using training encoder)
3. NO outlier removal
4. NO SMOTE

## 🛠️ Error Handling

The dashboard includes comprehensive error handling:
- ✅ File validation
- ✅ Column validation
- ✅ Label validation
- ✅ Model loading errors
- ✅ Prediction errors
- ✅ Data format errors

## 📝 Requirements

### Core Dependencies
```
pandas>=1.5.0
numpy>=1.23.0
scikit-learn>=1.3.0
xgboost>=1.7.0
matplotlib>=3.6.0
seaborn>=0.12.0
imbalanced-learn>=0.10.0
```

### Dashboard Dependencies
```
streamlit>=1.28.0
plotly>=5.17.0
```

## 🎓 Academic Context

This project is designed as a Proof of Concept (POC) for academic purposes, demonstrating:
- ✅ User input mechanism (file upload)
- ✅ Model prediction output (real-time evaluation)
- ✅ Visualization component (interactive charts)
- ✅ Error handling (comprehensive validation)
- ✅ Reproducible setup (documentation and requirements)

## 📧 Support

For issues or questions:
1. Check the error messages in the dashboard
2. Verify your data format matches the sample
3. Ensure all dependencies are installed
4. Check that model files exist in the `models/` directory

## 📄 License

This project is for academic and educational purposes.

---

**Built with ❤️ for Crop Classification Research**
