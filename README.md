# Telecom Customer Churn Prediction

A machine learning project that predicts whether a telecom customer will churn (leave) using Logistic Regression.

## Dataset

- **Source:** IBM Telco Customer Churn Dataset
- **File:** `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`
- **Size:** 7,043 customers, 21 features
- **Target:** `Churn` — Yes (1) / No (0)

## Project Structure

```
logistic_regression_churn_project/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── model/
│   ├── churn_model.pkl
│   └── scaler.pkl
├── notebook/
│   └── EDA_churn_data.ipynb
├── src/
│   ├── train_model.py
│   ├── predict_model.py
│   └── evaluate.py
├── requirements.txt
└── README.md
```

## Setup

```bash
# Activate virtual environment
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Train the Model
```bash
python src/train_model.py
```
Trains logistic regression on 80% of data and saves model + scaler to `model/`.

### 2. Evaluate the Model
```bash
python src/evaluate.py
```
Loads the saved model, runs it on the test set (20%), and prints metrics.

### 3. Predict on New Customers
```bash
python src/predict_model.py
```
Runs prediction on sample unseen customers and prints churn probability.

### 4. Explore the Data
```bash
jupyter notebook notebook/EDA_churn_data.ipynb
```

## Model Details

| Setting | Value |
|---|---|
| Algorithm | Logistic Regression |
| Train/Test Split | 80% / 20% |
| Random State | 42 |
| Max Iterations | 1000 |
| Class Weight | balanced (handles imbalanced churn data) |
| Scaling | StandardScaler on tenure, MonthlyCharges, TotalCharges |
| Encoding | pd.get_dummies (one-hot encoding, drop_first=True) |

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.73 |
| Churn Recall | 0.79 |
| Churn Precision | 0.50 |
| Churn F1-Score | 0.61 |
| ROC-AUC | 0.83 |

> **Recall is prioritized** — missing a real churner costs more than a false alarm.

## Key Data Notes

- `TotalCharges` is stored as string in the CSV and must be coerced to float
- `customerID` is dropped (not a predictive feature)
- `SeniorCitizen` is already encoded as 0/1
- All other categorical columns are encoded with `pd.get_dummies`
