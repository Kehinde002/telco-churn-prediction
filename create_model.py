import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import numpy as np

# --- 1. Load Data ---
try:
    df = pd.read_csv("Telco_customer_churn.csv")
    print("Data loaded successfully.")
except FileNotFoundError:
    print("ERROR: Telco_customer_churn.csv not found. Please ensure the file is in the same directory.")
    exit()

# --- 2. Clean and Preprocess Data (Replicating Common Steps) ---

# Convert Total Charges to numeric, handling missing/non-numeric values
df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
# Simple imputation for missing Total Charges (usually where Tenure is 0)
df['Total Charges'].fillna(0, inplace=True)

# Drop Customer ID (not a feature)
df.drop('customerID', axis=1, inplace=True)

# Target Variable (Churn Label)
df['Churn Label'] = df['Churn Label'].map({'Yes': 1, 'No': 0})

# Binarize binary columns (Gender, Senior Citizen, Partner, Dependents, etc.)
binary_cols = ['Gender', 'Partner', 'Dependents', 'Phone Service', 'Paperless Billing', 'Senior Citizen']
for col in binary_cols:
    if df[col].dtype == 'object':
        df[col] = df[col].map({'Yes': 1, 'No': 0, 'Male': 1, 'Female': 0})
    # Note: Senior Citizen is already numeric, so it's handled.

# One-Hot Encode remaining categorical columns
categorical_cols = [
    'Multiple Lines', 'Internet Service', 'Online Security', 'Online Backup', 
    'Device Protection', 'Tech Support', 'Streaming TV', 'Streaming Movies', 
    'Contract', 'Payment Method'
]
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

# Align columns to match the 30 features expected by churn_app.py (IMPORTANT)
# Note: The model features list in churn_app.py suggests Senior Citizen was converted to Yes/No, 
# but in the data it is 0/1, so we must rely on the feature names list:
expected_features = [
    'Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Tenure Months', 
    'Monthly Charges', 'Total Charges', 'Paperless Billing', 
    'Multiple Lines_No phone service', 'Multiple Lines_Yes', 
    'Internet Service_Fiber optic', 'Internet Service_No', 
    'Online Security_No internet service', 'Online Security_Yes', 
    'Online Backup_No internet service', 'Online Backup_Yes', 
    'Device Protection_No internet service', 'Device Protection_Yes', 
    'Tech Support_No internet service', 'Tech Support_Yes', 
    'Streaming TV_No internet service', 'Streaming TV_Yes', 
    'Streaming Movies_No internet service', 'Streaming Movies_Yes', 
    'Contract_One year', 'Contract_Two year', 
    'Payment Method_Credit card (automatic)', 
    'Payment Method_Electronic check', 'Payment Method_Mailed check'
]
# We must use the exact names from the app for the final X_train
X = df.drop('Churn Label', axis=1)
y = df['Churn Label']

# Correcting feature names to match the app's list for prediction
feature_mapping = {
    'Tenure Months': 'Tenure_Months',
    'Monthly Charges': 'Monthly_Charges',
    'Total Charges': 'Total_Charges',
    'Phone Service': 'Phone_Service',
    'Senior Citizen': 'Senior_Citizen',
    # And all the OHE columns need underscores instead of spaces
}
X.rename(columns=feature_mapping, inplace=True)
X.columns = X.columns.str.replace(' ', '_')

# --- 3. Align and Finalize Feature Set ---
# This ensures we only use the features the app is expecting
final_feature_set = X.reindex(columns=expected_features, fill_value=0)
X = final_feature_set

# --- 4. Train Model ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

rf_model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
rf_model.fit(X_train, y_train)
print("Model trained successfully.")

# --- 5. Save the Model (The Goal) ---
MODEL_FILENAME = 'churn_model.joblib'

try:
    joblib.dump(rf_model, MODEL_FILENAME)
    print(f"\n🎉 SUCCESS: The final Random Forest model has been SAVED as '{MODEL_FILENAME}' using the current environment's Scikit-learn version.")
    
except Exception as e:
    print(f"❌ ERROR: Failed to save the model: {e}")