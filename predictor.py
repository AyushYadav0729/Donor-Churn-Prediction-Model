import joblib
import pandas as pd

from feature_eng import create_features

MODEL = joblib.load("donor_churn_model.pkl")
FEATURE_NAMES = joblib.load("feature_names.pkl")

def get_risk_level(score):
    if score >= 0.80:
        return "Very High"
    elif score >= 0.60:
        return "High"
    elif score >= 0.40:
        return "Medium"
    else:
        return "Low"

def predict_churn(df, snapshot_date):
    features = create_features(df  ,snapshot_date, training=False)
    donor_ids = features["DonorID"]

    X = features.drop(columns=["DonorID"])

    X = X[FEATURE_NAMES]
    risk_score = MODEL.predict_proba(X)[:, 1]
    results = features.copy()

    results["RiskScore"] = risk_score
    results["RiskLevel"] = results["RiskScore"].apply(get_risk_level)

    results = results.sort_values(by = "RiskScore" , ascending= False)
    results = results.reset_index(drop=True)
    results["Rank"] = results.index + 1

    return results