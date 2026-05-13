import os
import sys
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
import joblib

# Setup paths
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)

# -----------------------------
# Load Model + Artifacts
# -----------------------------
def load_model():
    try:
   
        project_root = os.path.dirname(os.path.abspath(__file__))
        models_path = os.path.join(project_root, "models")

        model         = joblib.load(os.path.join(models_path, "loan_model.pkl"))
        scaler        = joblib.load(os.path.join(models_path, "scaler.pkl"))
        label_encoders= joblib.load(os.path.join(models_path, "label_encoders.pkl"))
        feature_names = joblib.load(os.path.join(models_path, "feature_names.pkl"))

        print("✅ Model loaded successfully.")
        return model, scaler, label_encoders, feature_names
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None, None


model, scaler, label_encoders, feature_names = load_model()

# Pre-compute feature importances (static, done once)
FEATURE_IMPORTANCE = {}
if model is not None and hasattr(model, "feature_importances_"):
    importances = model.feature_importances_
    FEATURE_IMPORTANCE = dict(zip(feature_names, [round(float(v)*100, 2) for v in importances]))
    FEATURE_IMPORTANCE = dict(sorted(FEATURE_IMPORTANCE.items(), key=lambda x: x[1], reverse=True))

# Load dataset stats once for dashboard KPIs
DATASET_STATS = {}
def load_dataset_stats():
    global DATASET_STATS
    try:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data_path    = os.path.join(project_root, "data", "loan_data.csv")
        df = pd.read_csv(data_path)
        df.columns = df.columns.str.strip()
        total        = len(df)
        approved_col = df['loan_status'].str.strip().str.lower() == 'approved'
        approved     = int(approved_col.sum())
        rejected     = total - approved
        avg_income   = int(df['income_annum'].mean())
        avg_loan     = int(df['loan_amount'].mean())
        avg_cibil    = int(df['cibil_score'].mean())
        approval_rate= round(approved / total * 100, 1)

        DATASET_STATS = {
            "total":         total,
            "approved":      approved,
            "rejected":      rejected,
            "approval_rate": approval_rate,
            "avg_income":    avg_income,
            "avg_loan":      avg_loan,
            "avg_cibil":     avg_cibil,
        }
    except Exception as e:
        print(f"⚠️  Could not load dataset stats: {e}")
        DATASET_STATS = {
            "total": 4269, "approved": 2656, "rejected": 1613,
            "approval_rate": 62.2, "avg_income": 5000000,
            "avg_loan": 10000000, "avg_cibil": 600
        }

load_dataset_stats()


# -----------------------------
# AI Explanation Generator
# -----------------------------
def generate_explanation(input_data, approved, confidence_pct):
    """Generate a human-readable AI explanation for the prediction."""
    reasons_pos, reasons_neg = [], []

    cibil = int(input_data.get("cibil_score", 0))
    income = int(input_data.get("income_annum", 0))
    loan_amt = int(input_data.get("loan_amount", 0))
    loan_term = int(input_data.get("loan_term", 12))
    education = str(input_data.get("education", "")).lower()
    self_emp = str(input_data.get("self_employed", "")).lower()
    dependents = int(input_data.get("no_of_dependents", 0))
    res_assets = int(input_data.get("residential_assets_value", 0))
    bank_assets = int(input_data.get("bank_asset_value", 0))
    lux_assets = int(input_data.get("luxury_assets_value", 0))
    total_assets = res_assets + bank_assets + lux_assets + int(input_data.get("commercial_assets_value", 0))

    # CIBIL Score
    if cibil >= 750:
        reasons_pos.append(("Excellent CIBIL score", f"Score of {cibil} signals strong credit discipline"))
    elif cibil >= 650:
        reasons_pos.append(("Good CIBIL score", f"Score of {cibil} meets credit requirements"))
    else:
        reasons_neg.append(("Low CIBIL score", f"Score of {cibil} raises repayment risk concerns"))

    # Income
    if income >= 8000000:
        reasons_pos.append(("Strong annual income", f"₹{income:,} demonstrates excellent earning capacity"))
    elif income >= 4000000:
        reasons_pos.append(("Adequate annual income", f"₹{income:,} meets income eligibility criteria"))
    else:
        reasons_neg.append(("Lower annual income", f"₹{income:,} may limit loan eligibility"))

    # Loan-to-income ratio
    lti = loan_amt / income if income > 0 else 99
    if lti < 3:
        reasons_pos.append(("Low loan-to-income ratio", f"Loan is {lti:.1f}x of annual income — very manageable"))
    elif lti < 6:
        reasons_pos.append(("Moderate loan burden", f"Loan is {lti:.1f}x of annual income"))
    else:
        reasons_neg.append(("High loan burden", f"Loan is {lti:.1f}x of annual income — elevated risk"))

    # Assets
    if total_assets > loan_amt * 2:
        reasons_pos.append(("Strong asset backing", f"Total assets of ₹{total_assets:,} well exceed the loan"))
    elif total_assets > loan_amt:
        reasons_pos.append(("Adequate asset coverage", f"Assets of ₹{total_assets:,} cover the loan amount"))
    else:
        reasons_neg.append(("Insufficient asset cover", f"Assets of ₹{total_assets:,} are below the loan amount"))

    # Education
    if "graduate" in education and "not" not in education:
        reasons_pos.append(("Graduate education", "Higher qualification correlates with stable employment"))
    else:
        reasons_neg.append(("Non-graduate profile", "May indicate lower earning potential in some sectors"))

    # Self-employment
    if "yes" in self_emp:
        reasons_neg.append(("Self-employed status", "Variable income can increase perceived risk"))
    else:
        reasons_pos.append(("Salaried employment", "Regular income is viewed favorably by lenders"))

    # Dependents
    if dependents <= 2:
        reasons_pos.append(("Low financial dependents", f"{dependents} dependent(s) — lower household burden"))
    else:
        reasons_neg.append(("High financial dependents", f"{dependents} dependents increase living expense burden"))

    # Summary sentence
    if approved:
        summary = (f"Loan approval chances are high ({confidence_pct:.0f}%) because the applicant has "
                   f"{'strong income stability' if income >= 5000000 else 'adequate income'} and "
                   f"{'an excellent' if cibil >= 750 else 'a good'} credit history.")
    else:
        summary = (f"Loan was not approved ({confidence_pct:.0f}% confidence) primarily due to "
                   f"{'a low CIBIL score' if cibil < 650 else 'high loan burden relative to income'}. "
                   f"Improving credit score or reducing requested loan amount may help.")

    return {
        "summary": summary,
        "positive": reasons_pos,
        "negative": reasons_neg
    }


# -----------------------------
# Home Route
# -----------------------------
@app.route('/')
def home():
    if model is None:
        return render_template('error.html', message="Model not loaded. Please run train.py first.")

    sample_data = {
        'no_of_dependents': 2,
        'education': 'Graduate',
        'self_employed': 'No',
        'income_annum': 7000000,
        'loan_amount': 3000000,
        'loan_term': 12,
        'cibil_score': 750,
        'residential_assets_value': 3000000,
        'commercial_assets_value': 2000000,
        'luxury_assets_value': 10000000,
        'bank_asset_value': 5000000
    }

    education_options  = ["Graduate", "Not Graduate"]
    employment_options = ["Yes", "No"]

    return render_template(
        'index.html',
        sample=sample_data,
        education_options=education_options,
        employment_options=employment_options,
        features=feature_names,
        stats=DATASET_STATS,
        feature_importance=FEATURE_IMPORTANCE
    )


# -----------------------------
# Predict Route
# -----------------------------
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "Model not loaded", 500

    try:
        input_data = {}
        for feature in feature_names:
            input_data[feature] = request.form.get(feature)

        df = pd.DataFrame([input_data])

        # Normalize + encode categorical
        for col in ["education", "self_employed"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.lower()
                allowed  = label_encoders[col].classes_
                if df[col].iloc[0] not in allowed:
                    return render_template(
                        "error.html",
                        message=f"Invalid value '{df[col].iloc[0]}' for {col}. Allowed: {list(allowed)}"
                    )
                df[col] = label_encoders[col].transform(df[col])

        # Numeric conversion
        numeric_cols = [f for f in feature_names if f not in ['education', 'self_employed']]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col])

        scaled_input = scaler.transform(df[feature_names])

        pred_class  = model.predict(scaled_input)[0]
        proba       = model.predict_proba(scaled_input)[0]
        pred_label  = label_encoders['loan_status'].inverse_transform([pred_class])[0]

        approved_idx = list(label_encoders['loan_status'].classes_).index('approved') \
                       if 'approved' in label_encoders['loan_status'].classes_ else pred_class
        approve_prob = float(proba[approved_idx]) * 100
        reject_prob  = 100 - approve_prob
        confidence_pct = float(proba[pred_class]) * 100
        confidence   = f"{confidence_pct:.1f}%"

        approved = (pred_label == 'approved')

        # AI Explanation
        explanation = generate_explanation(input_data, approved, confidence_pct)

        # Feature importance for this prediction (global, from RF)
        fi = {k: v for k, v in list(FEATURE_IMPORTANCE.items())[:6]}

        result = {
            'prediction':    pred_label,
            'confidence':    confidence,
            'confidence_pct': round(confidence_pct, 1),
            'approve_prob':  round(approve_prob, 1),
            'reject_prob':   round(reject_prob, 1),
            'approved':      approved,
        }

        return render_template(
            'result.html',
            result=result,
            input_data=input_data,
            explanation=explanation,
            feature_importance=fi,
            stats=DATASET_STATS
        )

    except Exception as e:
        return render_template('error.html', message=f"Prediction error: {e}")


# -----------------------------
# API: Dataset Stats (JSON)
# -----------------------------
@app.route('/api/stats')
def api_stats():
    return jsonify(DATASET_STATS)


# -----------------------------
# Run the App
# -----------------------------
if __name__ == '__main__':
    print("=" * 50)
    print("  LoanIQ — AI Loan Eligibility Dashboard")
    print("  Server: http://localhost:5000")
    print("=" * 50)
    app.run(debug=True, port=5000)
