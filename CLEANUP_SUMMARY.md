# Project Cleanup Summary

## ✅ Cleaned Project Structure

Your project is now clean and minimal! Here's what's left:

### Essential Files (Required to run the app):

```
Telco-Customer-Churn-ML/
├── data/
│   ├── Customer Churn.csv                    # Iranian dataset
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv  # Main dataset (used by model)
│
├── models/
│   ├── churn_model_tuned.pkl                 # Trained model (optimized for recall)
│   └── meta_tuned.pkl                        # Feature metadata
│
├── src/
│   └── gradio_app.py                         # ⭐ Main Gradio web interface
│
├── scripts/
│   ├── train_model_tune.py                   # Retrain model (optional)
│   └── evaluate_model.py                     # Generate metrics (optional)
│
├── outputs/                                  # ROC curves and confusion matrices
├── notebooks/                                # Analysis notebooks
├── requirements.txt                          # Dependencies
└── README_CLEAN.md                           # Documentation
```

## 🗑️ Removed Files

The following unnecessary files were removed:

### From `scripts/`:
- ❌ test_fastapi.py
- ❌ test_model.py
- ❌ test_pipeline_phase1_data_features.py
- ❌ test_pipeline_phase2_modeling.py
- ❌ prepare_processed_data.py
- ❌ run_pipeline.py
- ❌ train_model.py (old non-tuned version)

### From `models/`:
- ❌ churn_model.pkl (old non-tuned model)
- ❌ meta.pkl (old metadata)

### From `src/`:
- ❌ app.py (empty file)
- ❌ app/ (entire directory)
- ❌ data/ (entire directory)
- ❌ features/ (entire directory)
- ❌ models/ (entire directory)
- ❌ serving/ (entire directory)
- ❌ utils/ (entire directory)

## 🚀 How to Run

### Start the Gradio App:
```bash
cd "c:\Users\tejas\OneDrive\Desktop\pbl\Telco-Customer-Churn-ML"
python src\gradio_app.py
```

Then open: **http://localhost:7860**

### Optional: Retrain the Model:
```bash
python scripts\train_model_tune.py
```

### Optional: Evaluate Model:
```bash
python scripts\evaluate_model.py
```

## 📦 Dependencies

Only these packages are needed:
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn
- joblib
- gradio

Install with:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib gradio
```

## ✨ Current Status

✅ Project is clean and minimal
✅ Gradio app is running at http://localhost:7860
✅ Model is optimized for high recall (73% churn detection)
✅ Only essential files remain
✅ Easy to understand and maintain

Total files kept: **3 main files** (gradio_app.py, churn_model_tuned.pkl, meta_tuned.pkl) + 2 optional scripts + data
