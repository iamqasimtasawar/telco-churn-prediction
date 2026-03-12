import os
import pandas as pd
import joblib

# Base directory = project root (one level up from src/)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Load model and scaler
model = joblib.load(os.path.join(BASE_DIR, 'model', 'churn_model.pkl'))
scaler = joblib.load(os.path.join(BASE_DIR, 'model', 'scaler.pkl'))

# Sample unseen data (2 customers)
sample_data = pd.DataFrame({
    'gender':                ['Male', 'Female'],
    'SeniorCitizen':         [0, 1],
    'Partner':               ['Yes', 'No'],
    'Dependents':            ['No', 'No'],
    'tenure':                [12, 60],
    'PhoneService':          ['Yes', 'Yes'],
    'MultipleLines':         ['No', 'Yes'],
    'InternetService':       ['DSL', 'Fiber optic'],
    'OnlineSecurity':        ['Yes', 'No'],
    'OnlineBackup':          ['No', 'No'],
    'DeviceProtection':      ['No', 'Yes'],
    'TechSupport':           ['No', 'No'],
    'StreamingTV':           ['No', 'Yes'],
    'StreamingMovies':       ['No', 'Yes'],
    'Contract':              ['Month-to-month', 'Month-to-month'],
    'PaperlessBilling':      ['Yes', 'Yes'],
    'PaymentMethod':         ['Electronic check', 'Electronic check'],
    'MonthlyCharges':        [55.0, 95.0],
    'TotalCharges':          [660.0, 5700.0],
})

# Load original training data to get exact dummy columns
train_data = pd.read_csv(os.path.join(BASE_DIR, 'data', 'WA_Fn-UseC_-Telco-Customer-Churn.csv'))
train_data['TotalCharges'] = pd.to_numeric(train_data['TotalCharges'], errors='coerce')
train_data.dropna(subset=['TotalCharges'], inplace=True)
train_data = train_data.drop(['customerID', 'Churn'], axis=1)
train_data = pd.get_dummies(train_data, drop_first=True)

# Encode sample data using get_dummies, then align columns with training data
sample_encoded = pd.get_dummies(sample_data, drop_first=True)
sample_encoded = sample_encoded.reindex(columns=train_data.columns, fill_value=0)

# Scale numeric columns
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
sample_encoded[num_cols] = scaler.transform(sample_encoded[num_cols])

# Predict
predictions = model.predict(sample_encoded)
probabilities = model.predict_proba(sample_encoded)[:, 1]

# Display results
for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    result = 'CHURN' if pred == 1 else 'NO CHURN'
    print(f"Customer {i+1}: {result}  (churn probability: {prob:.2%})")
