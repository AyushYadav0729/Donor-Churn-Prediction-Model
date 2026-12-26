# Donor Churn Prediction System

A Machine Learning-based system that predicts donor churn risk using historical donation patterns and donor engagement data. The project focuses on identifying donors who are likely to stop contributing, helping organizations prioritize donor retention efforts.

Ayush Yadav
25BDS0214

## Project Overview

Donor retention is an important challenge for non-profit organizations. Losing existing donors can affect long-term fundraising and organizational sustainability.

This project uses historical donation records to:
- Analyze donor contribution patterns.
- Engineer meaningful donor-level features.
- Predict the probability of donor churn.
- Rank donors according to their predicted churn risk.
- Generate reports to support donor retention strategies.

## Tech Stack

- **Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost (experimental)
- **Visualization:** Matplotlib, Seaborn
- **Model Persistence:** Joblib
- **Dashboard:** Streamlit (In Progress)

## Machine Learning Workflow

### 1. Data Preprocessing
- Loaded and processed historical donation records.
- Converted donation dates into datetime format.
- Sorted transactions by donor and donation date.
- Handled missing values in engineered features.
- Created multiple historical snapshots for model training.

### 2. Feature Engineering

Created donor-level features to capture donation behaviour:

| Feature | Description |
|---|---|
| TotalDonated | Total amount donated |
| DonationCount | Number of donations |
| AvgDonation | Average donation amount |
| Recency | Days since last donation |
| CampaignCount | Number of unique campaigns |
| YearsActive | Duration of donor activity |
| Frequency | Average donations per year |
| AvgDonationGapDays | Average gap between donations |
| RecentDonationCount | Donations in the previous 365 days |
| DonationTrend | Trend in donation amounts |
| VolunteerCount | Total volunteer participations |
| RecentVol | Recent volunteer participation indicator |

### 3. Model Training

Evaluated multiple classification algorithms:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

The primary model pipeline uses Random Forest with class balancing and hyperparameter tuning.

**Selected Random Forest Parameters:**
- `n_estimators = 200`
- `max_depth = 9`
- `min_samples_leaf = 10`
- `min_samples_split = 10`
- `class_weight = "balanced"`

XGBoost was also experimented with and achieved competitive ROC-AUC performance.

### 4. Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

ROC-AUC was particularly important because the dataset contains an imbalanced churn distribution.

### 5. Prediction System

Developed a reusable prediction pipeline that:
- Accepts new donation datasets.
- Generates donor-level features.
- Loads the previously trained model.
- Calculates churn probabilities.
- Assigns risk categories.
- Ranks donors based on predicted risk.

Risk categories:

- Very High
- High
- Medium
- Low

Predictions can be exported into Excel reports for further analysis.

## Project Structure

```text
Donation-Churn/
│
├── train_model.py
├── feature_engineering.py
├── predictor.py
├── test_predict.py
│
├── donor_churn_model.pkl
├── feature_names.pkl
│
├── NewData.xlsx
├── DonorRiskReport.xlsx
│
├── app.py                 # Dashboard (In Progress)
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <repository-url>
cd Donation-Churn
```

### 2. Install dependencies

```bash
pip install pandas numpy scikit-learn xgboost
pip install openpyxl matplotlib seaborn joblib
```

### 3. Train the model

```bash
python train_model.py
```

This generates the trained model and feature-name files.

### 4. Generate predictions

Configure the input dataset and snapshot date in `test_predict.py`, then execute:

```bash
python test_predict.py
```

The generated predictions are saved in:

```text
DonorRiskReport.xlsx
```

## Current Development Status

- [x] Data preprocessing
- [x] Historical snapshot generation
- [x] Donor-level feature engineering
- [x] Model training and evaluation
- [x] Hyperparameter tuning
- [x] Model serialization using Joblib
- [x] Reusable prediction pipeline
- [x] Donor risk ranking
- [x] Excel prediction report
- [ ] Streamlit dashboard
- [ ] Interactive data visualizations
- [ ] Dashboard-based dataset upload and prediction
- [ ] Deployment

## Future Improvements

- Develop an interactive Streamlit dashboard.
- Add donor search and filtering functionality.
- Visualize donor risk distributions and prediction scores.
- Provide downloadable donor risk reports.
- Improve model generalization across different donation datasets.
- Explore explainable AI techniques to understand individual donor predictions.

## Disclaimer

The predicted churn probability represents the model's estimated likelihood of a donor not making another donation within the defined 365-day prediction window. It is a statistical estimate and should be used as a decision-support tool rather than a definitive prediction of donor behaviour.
