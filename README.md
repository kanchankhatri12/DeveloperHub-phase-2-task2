# Customer Churn Prediction Pipeline

A production-ready machine learning pipeline that predicts customer churn for telecommunications companies using the Telco Customer Churn dataset.

## Project Overview

This project implements an end-to-end machine learning pipeline that predicts whether a customer will churn (cancel service). The pipeline handles data preprocessing, model training, hyperparameter tuning, and exports a production-ready model using Scikit-learn's Pipeline API.

## Dataset

The Telco Customer Churn dataset contains customer information for a telecommunications company.

Dataset Statistics:
- Total samples: 7,043 customers
- Features: 21 attributes
- Target variable: Churn (Yes/No)
- Churn rate: Approximately 26.5%

Features include:
- Customer demographics (gender, senior citizen, partner, dependents)
- Account information (tenure, contract type, payment method)
- Service usage (phone, internet, streaming services)
- Charges (monthly charges, total charges)

## Models Implemented

- Logistic Regression
- Random Forest Classifier

Both models are implemented using Scikit-learn pipelines with comprehensive preprocessing.

## Pipeline Architecture

The pipeline consists of three main components:

1. Preprocessing Pipeline
   - Numerical features: Median imputation + Standard scaling
   - Categorical features: Constant imputation + One-hot encoding

2. Model Pipeline
   - Combines preprocessing with classifier
   - Supports multiple algorithms

3. Hyperparameter Tuning
   - GridSearchCV with 5-fold cross-validation
   - Optimization metric: ROC-AUC

## Performance Metrics

Best Model Performance (after tuning):

| Metric | Score |
|--------|-------|
| Accuracy | 0.81 |
| Precision | 0.65 |
| Recall | 0.58 |
| F1-Score | 0.61 |
| ROC-AUC | 0.84 |

## Requirements

Python >= 3.8
scikit-learn >= 1.0.0
pandas >= 1.3.0
numpy >= 1.21.0
matplotlib >= 3.4.0
seaborn >= 0.11.0
joblib >= 1.1.0

## Installation

1. Clone the repository:
git clone https://github.com/khatrikanchan12/DeveloperHub-phase-2-task2.git
cd customer-churn-prediction

2. Install dependencies:
pip install -r requirements.txt

## Usage

### Running the Complete Pipeline

Open and run the Jupyter notebook:
jupyter notebook churn_prediction_pipeline.ipynb

Run all cells sequentially to:
- Load and explore data
- Preprocess features
- Train models
- Tune hyperparameters
- Evaluate performance
- Export the pipeline

### Using the Exported Pipeline

import joblib
import pandas as pd

Load the pipeline
pipeline = joblib.load('churn_prediction_pipeline.pkl')

Predict for a single customer
customer_data = pd.DataFrame({
    'gender': ['Male'],
    'SeniorCitizen': [0],
    'Partner': ['Yes'],
    'Dependents': ['No'],
    'tenure': [24],
    'PhoneService': ['Yes'],
    'InternetService': ['DSL'],
    'Contract': ['Month-to-month'],
    'MonthlyCharges': [65.5],
    'TotalCharges': [1572.0]
})

prediction = pipeline.predict(customer_data)
probability = pipeline.predict_proba(customer_data)

print(f"Churn Prediction: {'Yes' if prediction[0] == 1 else 'No'}")
print(f"Churn Probability: {probability[0][1]:.2f}")

### Production Prediction Class

from churn_predictor import ChurnPredictor

Initialize predictor
predictor = ChurnPredictor('churn_prediction_pipeline.pkl')

Single prediction
result = predictor.predict_single(customer_dict)
print(result['churn_prediction'], result['churn_probability'])

Batch prediction
batch_results = predictor.predict_batch(customers_df)

## Hyperparameter Tuning

### Logistic Regression Parameters Tuned
- C: [0.01, 0.1, 1, 10, 100]
- penalty: ['l1', 'l2']
- solver: ['liblinear', 'saga']

### Random Forest Parameters Tuned
- n_estimators: [100, 200, 300]
- max_depth: [10, 20, 30, None]
- min_samples_split: [2, 5, 10]
- min_samples_leaf: [1, 2, 4]
- class_weight: ['balanced', None]

## Project Structure

customer-churn-prediction/
│
├── churn_prediction_pipeline.ipynb    Main implementation notebook
├── requirements.txt                   Python dependencies
├── README.md                          Project documentation
│
├── outputs/                           Generated files
│   ├── churn_prediction_pipeline.pkl  Complete ML pipeline
│   ├── preprocessor.pkl               Preprocessing pipeline
│   ├── model_metadata.json            Model configuration
│   └── model_report.json              Performance report
│
└── src/                               Source code
    ├── churn_predictor.py             Production prediction class
    └── utils.py                       Utility functions

## Output Files

After running the pipeline, the following files are generated:

1. churn_prediction_pipeline.pkl
   - Complete pipeline including preprocessing and model
   - Ready for production deployment

2. preprocessor.pkl
   - Preprocessing pipeline only
   - Can be used independently for feature transformation

3. model_metadata.json
   - Model configuration
   - Feature lists
   - Best parameters
   - Performance metrics

4. model_report.json
   - Detailed performance analysis
   - Confusion matrix values
   - Business metrics

## Evaluation Metrics

The pipeline calculates the following metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Cross-validation scores
- Confusion matrix

## Business Insights

The model provides actionable insights:
- Identification of high-risk customers
- Feature importance analysis
- Cost-benefit analysis for retention programs
- Churn driver identification

## Deployment Options

### Local Deployment

from flask import Flask, request, jsonify
import joblib

app = Flask(__name__)
model = joblib.load('churn_prediction_pipeline.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    prediction = model.predict([data])
    return jsonify({'churn': int(prediction[0])})

### Batch Processing

def process_customers(customer_file):
    df = pd.read_csv(customer_file)
    predictions = pipeline.predict(df)
    df['Churn_Prediction'] = predictions
    df.to_csv('predictions_output.csv', index=False)

## Model Validation

The pipeline includes comprehensive validation:
- Train-test split (80-20)
- Cross-validation (5-fold)
- Performance comparison between models
- Statistical significance testing

## Limitations

- Requires all features to be present for prediction
- Assumes data distribution similar to training data
- Model may need retraining with new data over time
- Binary classification only (churn vs no churn)

## Future Improvements

- Implement deep learning models (MLP, TabNet)
- Add feature selection techniques
- Implement model drift detection
- Create API wrapper for easy integration
- Add A/B testing framework
- Implement explainable AI (SHAP, LIME)

## Troubleshooting

Common Issues:

1. Missing Values Error
   - Ensure all required features are provided
   - Check for unexpected null values

2. Feature Mismatch
   - Verify column names match exactly
   - Check data types of categorical variables

3. Memory Issues
   - Reduce batch size for predictions
   - Use chunking for large datasets


