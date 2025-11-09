import os
import joblib
import pandas as pd
import gradio as gr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, 'models', 'churn_model_tuned.pkl')
META_PATH = os.path.join(ROOT, 'models', 'meta_tuned.pkl')

# Load trained pipeline
pipeline = joblib.load(MODEL_PATH)
meta = joblib.load(META_PATH)

# Define the theme for dark mode
dark_theme = gr.themes.Base(
    primary_hue=gr.themes.Color(
        c50="#EBEFFF",
        c100="#D3DAFE",
        c200="#A5B4FE",
        c300="#7B93FD",
        c400="#647BFD",
        c500="#2e3ac9",
        c600="#2D31A6",
        c700="#2D2D84",
        c800="#2A2A64",
        c900="#2A2A4A",
        c950="#1a1b26",
    ),
    secondary_hue=gr.themes.Color(
        c50="#576b95",
        c100="#2e3ac9",
        c200="#2e3ac9",
        c300="#2e3ac9",
        c400="#2e3ac9",
        c500="#2e3ac9",
        c600="#2e3ac9",
        c700="#2e3ac9",
        c800="#2e3ac9",
        c900="#2e3ac9",
        c950="#1a1b26",
    ),
    neutral_hue=gr.themes.Color(
        c50="#f9fafb",
        c100="#f3f4f6",
        c200="#e5e7eb",
        c300="#d1d5db",
        c400="#9ca3af",
        c500="#6b7280",
        c600="#4b5563",
        c700="#374151",
        c800="#1f2937",
        c900="#111827",
        c950="#0f1117",
    ),
    spacing_size=gr.themes.sizes.spacing_md,
    radius_size=gr.themes.sizes.radius_md,
    text_size=gr.themes.sizes.text_lg,
)

categorical_cols = meta['categorical_cols']
numeric_cols = meta['numeric_cols']

# Build a function that accepts UI inputs and predicts churn

def predict_churn(gender, SeniorCitizen, Partner, Dependents, tenure, PhoneService, MultipleLines,
                  InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport,
                  StreamingTV, StreamingMovies, Contract, PaperlessBilling, PaymentMethod,
                  MonthlyCharges, TotalCharges):
    # Create a one-row dataframe matching training columns
    row = { }
    for c in numeric_cols:
        row[c] = 0.0
    for c in categorical_cols:
        row[c] = ''

    # Fill with provided inputs
    row.update({
        'gender': gender,
        'SeniorCitizen': int(SeniorCitizen),
        'Partner': Partner,
        'Dependents': Dependents,
        'tenure': int(tenure),
        'PhoneService': PhoneService,
        'MultipleLines': MultipleLines,
        'InternetService': InternetService,
        'OnlineSecurity': OnlineSecurity,
        'OnlineBackup': OnlineBackup,
        'DeviceProtection': DeviceProtection,
        'TechSupport': TechSupport,
        'StreamingTV': StreamingTV,
        'StreamingMovies': StreamingMovies,
        'Contract': Contract,
        'PaperlessBilling': PaperlessBilling,
        'PaymentMethod': PaymentMethod,
        'MonthlyCharges': float(MonthlyCharges),
        'TotalCharges': float(TotalCharges),
    })

    df_row = pd.DataFrame([row])
    proba = pipeline.predict_proba(df_row)[0][1]
    
    # Debug: print the probability
    print(f"Churn probability: {proba:.4f}")
    
    if proba >= 0.5:
        return f"Likely to churn\n(Confidence: {proba*100:.1f}%)"
    else:
        return f"Not likely to churn\n(Confidence: {(1-proba)*100:.1f}%)"

# Build Gradio inputs (some representative options from the Telco dataset)

gender_input = gr.Radio(['Male', 'Female'], label='Gender')
Senior_input = gr.Checkbox(label='Senior Citizen')
Partner_input = gr.Radio(['Yes', 'No'], label='Partner')
Dependents_input = gr.Radio(['Yes', 'No'], label='Dependents')
tenure_input = gr.Slider(0, 72, value=12, label='Tenure (months)')
PhoneService_input = gr.Radio(['Yes', 'No'], label='PhoneService')
MultipleLines_input = gr.Radio(['No', 'Yes', 'No phone service'], label='MultipleLines')
InternetService_input = gr.Radio(['DSL', 'Fiber optic', 'No'], label='InternetService')
OnlineSecurity_input = gr.Radio(['Yes', 'No', 'No internet service'], label='OnlineSecurity')
OnlineBackup_input = gr.Radio(['Yes', 'No', 'No internet service'], label='OnlineBackup')
DeviceProtection_input = gr.Radio(['Yes', 'No', 'No internet service'], label='DeviceProtection')
TechSupport_input = gr.Radio(['Yes', 'No', 'No internet service'], label='TechSupport')
StreamingTV_input = gr.Radio(['Yes', 'No', 'No internet service'], label='StreamingTV')
StreamingMovies_input = gr.Radio(['Yes', 'No', 'No internet service'], label='StreamingMovies')
Contract_input = gr.Radio(['Month-to-month', 'One year', 'Two year'], label='Contract')
Paperless_input = gr.Radio(['Yes', 'No'], label='PaperlessBilling')
Payment_input = gr.Dropdown(['Electronic check','Mailed check','Bank transfer (automatic)','Credit card (automatic)'], label='PaymentMethod')
Monthly_input = gr.Number(value=70.0, label='MonthlyCharges')
Total_input = gr.Number(value=2000.0, label='TotalCharges')

# Create interface with dark theme
with gr.Blocks(theme=dark_theme) as iface:
    gr.Markdown(
        """# Telco Churn Predictor
        Fill in the customer details to get a churn prediction."""
    )
    
    with gr.Row():
        with gr.Column(scale=2):
            # Customer Demographics
            gender = gr.Dropdown(choices=["Female", "Male"], value="Female", label="Gender")
            senior = gr.Checkbox(label="Senior Citizen")
            partner = gr.Dropdown(choices=["Yes", "No"], value="Yes", label="Partner")
            dependents = gr.Dropdown(choices=["Yes", "No"], value="Yes", label="Dependents")
            
            # Services
            phone = gr.Dropdown(choices=["Yes", "No"], value="Yes", label="Phone Service")
            multiple_lines = gr.Dropdown(
                choices=["No", "Yes", "No phone service"], 
                value="No", 
                label="Multiple Lines"
            )
            internet = gr.Dropdown(
                choices=["DSL", "Fiber optic", "No"], 
                value="Fiber optic", 
                label="Internet Service"
            )
            security = gr.Dropdown(
                choices=["Yes", "No", "No internet service"], 
                value="Yes", 
                label="Online Security"
            )
            backup = gr.Dropdown(
                choices=["Yes", "No", "No internet service"], 
                value="Yes", 
                label="Online Backup"
            )
            protection = gr.Dropdown(
                choices=["Yes", "No", "No internet service"], 
                value="Yes", 
                label="Device Protection"
            )
            support = gr.Dropdown(
                choices=["Yes", "No", "No internet service"], 
                value="Yes", 
                label="Tech Support"
            )
            tv = gr.Dropdown(
                choices=["Yes", "No", "No internet service"], 
                value="No", 
                label="Streaming TV"
            )
            movies = gr.Dropdown(
                choices=["Yes", "No", "No internet service"], 
                value="No", 
                label="Streaming Movies"
            )
            
            # Contract & Billing
            contract = gr.Dropdown(
                choices=["Month-to-month", "One year", "Two year"], 
                value="Two year", 
                label="Contract"
            )
            paperless = gr.Dropdown(
                choices=["Yes", "No"], 
                value="Yes", 
                label="Paperless Billing"
            )
            payment = gr.Dropdown(
                choices=[
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)"
                ],
                value="Credit card (automatic)",
                label="Payment Method"
            )
            
            # Numeric inputs
            tenure = gr.Number(value=36, label="Tenure (months)")
            monthly_charges = gr.Number(value=70, label="Monthly Charges")
            total_charges = gr.Number(value=2500, label="Total Charges")

        with gr.Column(scale=1):
            output = gr.Textbox(label="output", interactive=False, lines=2)
            predict_btn = gr.Button("Predict", variant="primary")
            flag_btn = gr.Button("Flag", variant="secondary")
            flag_output = gr.Textbox(label="Flagged Status", value="", visible=False)
            
    def flag_prediction(current_output):
        if current_output:
            return "✓ Prediction flagged for review"
        return ""
            
    predict_btn.click(
        fn=predict_churn,
        inputs=[
            gender, senior, partner, dependents, tenure,
            phone, multiple_lines, internet, security, backup,
            protection, support, tv, movies, contract,
            paperless, payment, monthly_charges, total_charges
        ],
        outputs=output
    )
    
    flag_btn.click(
        fn=flag_prediction,
        inputs=[output],
        outputs=flag_output
    ).then(
        fn=lambda: gr.update(visible=True),
        outputs=flag_output
    )

if __name__ == "__main__":
    iface.launch(server_name="0.0.0.0", server_port=7860)
