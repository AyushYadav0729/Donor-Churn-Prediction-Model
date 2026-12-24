import pandas as pd

from predictor import predict_churn

# Load new donation data
df = pd.read_excel("NewData.xlsx", sheet_name="10yrs")

# Convert dates
df["DonationDate"] = pd.to_datetime(df["DonationDate"])

# Optional: keep only data available up to the prediction date
df = df[df["DonationDate"] <= "2026-05-31"]

# Predict donor risk
results = predict_churn(
    df,
    [pd.Timestamp("2026-05-31")]
)

# Show top 20 highest-risk donors
print("\nTop 20 Highest Risk Donors:\n")
print(results.head(20))

# Save results
results.to_excel("DonorRiskReport.xlsx", index=False)

print("\nPrediction completed successfully!")
print("Results saved as DonorRiskReport.xlsx")