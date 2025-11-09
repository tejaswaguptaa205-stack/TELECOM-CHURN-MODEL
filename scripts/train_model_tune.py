import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, recall_score
from scipy.stats import randint

# Paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, 'data', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
MODEL_DIR = os.path.join(ROOT, 'models')
MODEL_PATH = os.path.join(MODEL_DIR, 'churn_model_tuned.pkl')
META_PATH = os.path.join(MODEL_DIR, 'meta_tuned.pkl')

os.makedirs(MODEL_DIR, exist_ok=True)

print('Loading dataset from', DATA_PATH)
df = pd.read_csv(DATA_PATH)

# Clean TotalCharges
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
if df['TotalCharges'].isnull().any():
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

# Drop customerID
if 'customerID' in df.columns:
    df = df.drop(columns=['customerID'])

# Map target
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# Split
X = df.drop('Churn', axis=1)
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

# Identify columns
categorical_cols = X_train.select_dtypes(include=['object']).columns.tolist()
numeric_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
print('Categorical cols:', categorical_cols)
print('Numeric cols:', numeric_cols)

# Encoder compatibility for sklearn versions
try:
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
cat_transformer = Pipeline(steps=[('onehot', ohe)])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', cat_transformer, categorical_cols)
])

# Base pipeline
pipeline = Pipeline([('preproc', preprocessor), ('clf', RandomForestClassifier(random_state=42))])

# Parameter distributions
param_dist = {
    'clf__n_estimators': randint(100, 500),
    'clf__max_depth': [None, 10, 20, 30, 40],
    'clf__min_samples_split': randint(2, 11),
    'clf__min_samples_leaf': randint(1, 6),
    'clf__class_weight': [None, 'balanced']
}

# Randomized search optimizing recall for positive class (churn)
rs = RandomizedSearchCV(pipeline, param_distributions=param_dist, n_iter=25, scoring='recall', cv=3, n_jobs=-1, verbose=2, random_state=42)

print('Starting RandomizedSearchCV (this may take several minutes)...')
rs.fit(X_train, y_train)

print('\nBest params:')
print(rs.best_params_)
print(f"Best cross-val recall: {rs.best_score_:.4f}")

# Evaluate on test set
best = rs.best_estimator_
y_pred = best.predict(X_test)
y_proba = best.predict_proba(X_test)[:,1]
recall = recall_score(y_test, y_pred)
print(f"\nTest recall: {recall:.4f}")
print('\nClassification report:')
print(classification_report(y_test, y_pred, target_names=['No Churn','Churn']))

# Save model and metadata
joblib.dump(best, MODEL_PATH)
meta = {'categorical_cols': categorical_cols, 'numeric_cols': numeric_cols}
joblib.dump(meta, META_PATH)
print(f'Best model saved to {MODEL_PATH}')
print(f'Metadata saved to {META_PATH}')
