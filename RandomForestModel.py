from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from feature_eng import create_features
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score
)
import joblib
import pandas as pd

pd.set_option('display.float_format', lambda x: '%.2f' % x)

df = pd.read_excel("NewData.xlsx", sheet_name='10yrs')
print("Original Database shape: ", df.shape)
df = df.sort_values(['DonorID', 'DonationDate'])
df = df[df['DonationDate'] <= '2026-05-31']
df['Year'] = df['DonationDate'].dt.year

snapshot_date = [
    pd.Timestamp("2021-05-31"),
    pd.Timestamp("2022-05-31"),
    pd.Timestamp("2023-05-31"),
    pd.Timestamp("2024-05-31"),
    pd.Timestamp("2025-05-31")
]

#Feature_eng

final_dataset = create_features(
    df,
    snapshot_date,
    training=True
)
print("Final Dataset shape: ", final_dataset.shape)

unique_donors = final_dataset['DonorID'].unique()
# Train - Test Split 
train_donors, test_donors = train_test_split(
    unique_donors,
    test_size=0.2, 
    random_state=42
)
train_df = final_dataset[
    final_dataset['DonorID'].isin(train_donors)
]
test_df = final_dataset[
    final_dataset['DonorID'].isin(test_donors)
]

X_train = train_df.drop(columns=['DonorID', 'Churn']) # this creates a features only matrix
y_train = train_df['Churn'] # this is the target vector (single column)

X_test = test_df.drop(columns = ['DonorID', 'Churn'])
y_test = test_df['Churn']

# RF Model 

rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    max_depth = 9,
    min_samples_leaf = 10,
    min_samples_split = 10,
    class_weight = "balanced",
    n_jobs=-1

)

rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
y_prob = rf_model.predict_proba(X_test)[:,-1]


# Evaluation 
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("ROC-AUC:", roc_auc_score(y_test, y_prob))

feature_importance = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': rf_model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by='Importance',
    ascending=False
)

print(feature_importance)

# joblib.dump(rf_model, "donor_churn_model.pkl")
# joblib.dump(X_train.columns.tolist(), "feature_names.pkl")


