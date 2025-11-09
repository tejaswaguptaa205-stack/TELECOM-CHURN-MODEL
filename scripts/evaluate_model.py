import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import seaborn as sns

# Paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, 'data', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
MODEL_PATH = os.path.join(ROOT, 'models', 'churn_model.pkl')
OUTPUT_DIR = os.path.join(ROOT, 'outputs')

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load data
print('Loading dataset...')
df = pd.read_csv(DATA_PATH)

# Clean TotalCharges
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Drop customerID
if 'customerID' in df.columns:
    df = df.drop(columns=['customerID'])

# Target
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Features / Target split
X = df.drop('Churn', axis=1)
y = df['Churn']

# Load trained pipeline
print('Loading trained model...')
pipeline = joblib.load(MODEL_PATH)

# Split (same as training)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Get predictions
print('Generating predictions...')
y_pred = pipeline.predict(X_test)
y_pred_proba = pipeline.predict_proba(X_test)[:, 1]

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

print(f'\nROC AUC Score: {roc_auc:.4f}')

# Plot ROC curve
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.3)
plt.tight_layout()

roc_path = os.path.join(OUTPUT_DIR, 'roc_curve.png')
plt.savefig(roc_path, dpi=300, bbox_inches='tight')
print(f'ROC curve saved to: {roc_path}')
plt.show()

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
plt.ylabel('Actual', fontsize=12)
plt.xlabel('Predicted', fontsize=12)
plt.tight_layout()

cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
plt.savefig(cm_path, dpi=300, bbox_inches='tight')
print(f'Confusion matrix saved to: {cm_path}')
plt.show()

# Classification Report
print('\n' + '='*60)
print('Classification Report:')
print('='*60)
print(classification_report(y_test, y_pred, target_names=['No Churn', 'Churn']))

# Additional metrics
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print('\n' + '='*60)
print('Model Performance Metrics:')
print('='*60)
print(f'Accuracy:  {accuracy:.4f}')
print(f'Precision: {precision:.4f}')
print(f'Recall:    {recall:.4f}')
print(f'F1 Score:  {f1:.4f}')
print(f'ROC AUC:   {roc_auc:.4f}')
print('='*60)
