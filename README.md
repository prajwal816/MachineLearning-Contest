# Machine Learning Projects with Comprehensive Evaluation

This repository contains three comprehensive machine learning projects with detailed evaluation metrics including confusion matrices, F1 scores, accuracy, and other performance measures.

## Projects Overview

### 1. Ecommerce Customer Analysis (Streamlit App)

- **Dataset**: Ecommerce Customers.csv
- **Algorithm**: Random Forest Regressor / Linear Regression
- **Framework**: Streamlit
- **Features**: Interactive web app with real-time predictions and visualizations

### 2. Advertising Sales Prediction (Flask App)

- **Dataset**: Advertising.csv
- **Algorithm**: Linear Regression / Random Forest Regressor
- **Framework**: Flask
- **Features**: REST API with web interface for model training and predictions

### 3. Titanic Survival Prediction (Jupyter Notebook)

- **Dataset**: titanic.csv
- **Algorithm**: Decision Tree Classifier
- **Framework**: Jupyter Notebook
- **Features**: Comprehensive analysis with detailed evaluation metrics

## Installation

1. Install required packages:

```bash
pip install -r requirements.txt
```

## Usage

### Task 1: Ecommerce Customer Analysis (Streamlit)

```bash
streamlit run ecommerce_streamlit_app.py
```

- Features comprehensive model evaluation with R², RMSE, MAE, MSE
- Interactive visualizations for prediction vs actual values
- Feature importance analysis for Random Forest
- Real-time predictions with custom input values

### Task 2: Advertising Sales Prediction (Flask)

```bash
python advertising_flask_app.py
```

- Access the web interface at `http://localhost:5000`
- Train models via web interface
- Get detailed performance metrics
- Make predictions through REST API or web form

### Task 3: Titanic Analysis (Jupyter Notebook)

```bash
jupyter notebook titanic_decision_tree_analysis.ipynb
```

- Complete analysis with Decision Tree Classifier
- Detailed confusion matrix analysis
- Comprehensive evaluation metrics (accuracy, precision, recall, F1-score, ROC-AUC)
- Feature importance and decision tree visualization
- Hyperparameter tuning with GridSearchCV

## Evaluation Metrics Included

All projects include comprehensive evaluation metrics:

### Classification Metrics (Titanic)

- **Confusion Matrix**: Detailed breakdown with counts and percentages
- **Accuracy Score**: Overall correctness of predictions
- **Precision Score**: True positives / (True positives + False positives)
- **Recall Score**: True positives / (True positives + False negatives)
- **F1 Score**: Harmonic mean of precision and recall
- **ROC AUC Score**: Area under the ROC curve
- **Classification Report**: Detailed per-class metrics
- **Cross-validation scores**: 5-fold CV for robust evaluation

### Regression Metrics (Ecommerce & Advertising)

- **R² Score**: Coefficient of determination
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MSE**: Mean Square Error
- **Prediction vs Actual plots**: Visual evaluation
- **Residuals analysis**: Error distribution analysis

## Key Features

### Comprehensive Analysis

- Detailed exploratory data analysis (EDA)
- Feature engineering and preprocessing
- Model comparison and optimization
- Hyperparameter tuning

### Visualizations

- Confusion matrices (counts and percentages)
- ROC curves and Precision-Recall curves
- Feature importance plots
- Prediction vs actual scatter plots
- Residuals analysis plots

### Interactive Applications

- Streamlit app with real-time model training
- Flask web application with REST API
- Jupyter notebook with step-by-step analysis

## Project Structure

```
├── ecommerce_streamlit_app.py      # Streamlit application
├── advertising_flask_app.py        # Flask application
├── templates/
│   └── index.html                  # Flask web interface
├── titanic_decision_tree_analysis.ipynb  # Jupyter notebook
├── requirements.txt                # Python dependencies
├── README.md                      # This file
├── Ecommerce Customers.csv        # Dataset 1
├── Advertising.csv                # Dataset 2
└── titanic.csv                    # Dataset 3
```

## Results Summary

Each project provides detailed performance metrics and insights:

1. **Ecommerce**: Predicts yearly customer spending with high accuracy
2. **Advertising**: Forecasts sales based on advertising spend across different media
3. **Titanic**: Classifies passenger survival with interpretable decision tree rules

All models include comprehensive evaluation metrics to assess performance from multiple perspectives, ensuring robust and reliable machine learning solutions.
