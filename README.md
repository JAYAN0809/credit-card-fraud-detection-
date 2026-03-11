# Credit Card Fraud Detection using Machine Learning

## Overview
This project builds a machine learning model to detect fraudulent credit card transactions. The model analyzes patterns in transaction data and predicts whether a transaction is fraudulent or legitimate.

The system uses data preprocessing, feature engineering, class imbalance handling, and an XGBoost machine learning model to identify fraud.

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SMOTE
- Matplotlib

---

## Machine Learning Workflow

1. Data Loading  
2. Data Cleaning  
3. Feature Engineering  
4. Handling Imbalanced Data using SMOTE  
5. Training XGBoost Model  
6. Model Evaluation  
7. Threshold Tuning  
8. Feature Importance Visualization  

---

## Features Used

The model uses multiple features from the dataset including:

- Merchant category (`category`)
- Transaction amount (`amt`)
- Transaction time (`unix_time`)
- Customer location (`lat`, `long`)
- Merchant location (`merch_lat`, `merch_long`)
- Distance between customer and merchant
- City population (`city_pop`)
- Merchant identifier (`merchant`)
- Job type (`job`)
- Gender (`gender`)

A new feature called **distance** was created to calculate the geographical distance between the customer and merchant.

---

## Handling Imbalanced Data

Fraud datasets are highly imbalanced. In this dataset:

- Normal transactions ≈ 99%
- Fraud transactions ≈ 1%

To address this issue, the **SMOTE (Synthetic Minority Over-sampling Technique)** method was used to balance the dataset before training the model.

---

## Model Used

The project uses **XGBoost (Extreme Gradient Boosting)** which is one of the most powerful algorithms for tabular data.

XGBoost was chosen because it:

- Handles large datasets efficiently
- Captures complex relationships between features
- Performs well with structured data
- Provides feature importance for interpretation

---

## Model Performance

Final model performance after threshold tuning:

- Accuracy: ~99%
- Fraud Recall: ~65%
- Fraud Precision: ~38%

The model successfully detects the majority of fraudulent transactions while maintaining high accuracy.

---

## Feature Importance

The model identifies the most important features used for fraud detection.

Top features include:

- Merchant category
- Transaction amount
- Transaction time
- City population
- Merchant
- Customer location
- Distance between customer and merchant

Feature importance was visualized using the XGBoost importance plot.

---

## How to Run the Project

### Install dependencies

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost matplotlib
```

### Run the program

```bash
python fraud_detection.py
```

The program will:

- Train the fraud detection model
- Evaluate model performance
- Display fraud prediction results
- Show feature importance visualization

---

## Dataset

The dataset contains over **1.2 million credit card transactions** including both legitimate and fraudulent transactions.

Target variable:

```
is_fraud
```

Values:
- `0` → Legitimate transaction
- `1` → Fraudulent transaction

---

## Project Structure

```
credit-card-fraud-detection
│
├── fraud_detection.py
├── README.md
└── .gitignore
```

Dataset files were excluded from the repository because they are large.

---

## Author

JAYAN
