# Telco Customer Churn Predictor

A clean, production-ready Gradio web application for predicting customer churn in telecommunications.

## Project Structure

```
Telco-Customer-Churn-ML/
├── data/
│   ├── Customer Churn.csv                    # Iranian churn dataset
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Telco dataset (used for training)
├── models/
│   ├── churn_model_tuned.pkl                 # Trained RandomForest pipeline (tuned for recall)
│   └── meta_tuned.pkl                        # Model metadata (feature columns)
├── src/
│   └── gradio_app.py                         # Main Gradio web interface
├── scripts/
│   ├── train_model_tune.py                   # Training script with hyperparameter tuning
│   └── evaluate_model.py                     # Model evaluation with ROC/confusion matrix
├── outputs/                                  # Generated visualizations (ROC, confusion matrix)
├── notebooks/                                # Jupyter notebooks for analysis
├── requirements.txt                          # Python dependencies
└── README_CLEAN.md                           # This file
```

## Quick Start

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib gradio
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

### 2. Run the Gradio App

```bash
cd "c:\Users\tejas\OneDrive\Desktop\pbl\Telco-Customer-Churn-ML"
python src\gradio_app.py
```

The app will start at: **http://localhost:7860**

## Model Performance

- **Accuracy**: 77.5%
- **Recall (Churn)**: 73.26% - Catches 73% of customers who will actually churn
- **Precision (Churn)**: 55% - When predicting churn, 55% are correct
- **ROC AUC**: 0.82 - Good discriminative ability

The model is optimized for **high recall** to minimize missing actual churners, making it suitable for retention campaigns.

## Files You Need

### Essential Files (for running the app):
1. `src/gradio_app.py` - Web interface
2. `models/churn_model_tuned.pkl` - Trained model
3. `models/meta_tuned.pkl` - Model metadata
4. `data/WA_Fn-UseC_-Telco-Customer-Churn.csv` - Dataset (reference only)

### Optional Files (for retraining/evaluation):
- `scripts/train_model_tune.py` - Retrain the model with hyperparameter tuning
- `scripts/evaluate_model.py` - Generate ROC curves and performance metrics

## Retraining the Model

If you want to retrain the model:

```bash
python scripts\train_model_tune.py
```

This will:
- Load the dataset
- Run RandomizedSearchCV to optimize for recall
- Save the tuned model to `models/churn_model_tuned.pkl`
- Print performance metrics

## Evaluating the Model

To generate ROC curves and confusion matrices:

```bash
python scripts\evaluate_model.py
```

Outputs will be saved to the `outputs/` folder.

## Features Used

The model uses the following customer features:
- **Demographics**: Gender, Senior Citizen, Partner, Dependents
- **Services**: Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device Protection, Tech Support, Streaming TV, Streaming Movies
- **Account**: Contract Type, Paperless Billing, Payment Method
- **Usage**: Tenure (months), Monthly Charges, Total Charges

## Technology Stack

- **ML Framework**: scikit-learn (RandomForest with balanced class weights)
- **Web Interface**: Gradio
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn

## License

This project uses the Telco Customer Churn dataset for educational purposes.
