# 🚗 Car Insurance Claim Predictor

Beginner-level **Automobile + Insurance** ML project jo predict karta hai ki koi policyholder agle saal insurance claim file karega ya nahi, uske driver aur vehicle attributes ke basis par.

## Project Structure
```
├── Car_Insurance_Claim_Predictor.ipynb   # Main notebook (run this)
├── requirements.txt                       # Dependencies
└── README.md
```

## Setup & Run (Local Jupyter Notebook)

1. Virtual environment banao (optional but recommended):
   ```
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # Mac/Linux
   ```

2. Dependencies install karo:
   ```
   pip install -r requirements.txt
   ```

3. Jupyter Notebook start karo:
   ```
   jupyter notebook
   ```

4. Browser mein `Car_Insurance_Claim_Predictor.ipynb` open karo aur cells ko top se bottom run karo (Run All / Shift+Enter).

## What's Inside
- Synthetic-but-realistic dataset (4000 policyholders, ~14% claim rate) — offline chalta hai
- EDA (driver age, region risk score, vehicle type vs claim patterns)
- Class imbalance handling using `class_weight='balanced'`
- Logistic Regression + Random Forest models
- Evaluation with Precision, Recall, F1, ROC-AUC + ROC curve comparison
- New policyholder claim-risk prediction example

## Using a Real Dataset (Optional Upgrade)
Kaggle se **"Car Insurance Claim Prediction"** dataset download karke Section 2 mein:
```python
df = pd.read_csv("car_insurance_claim.csv")
```
se replace kar sakte ho.

## Next Steps
- Hyperparameter tuning (GridSearchCV)
- Try XGBoost / Gradient Boosting
- SMOTE for imbalance handling
- Threshold tuning for Precision/Recall trade-off
- Deploy as a "Premium Calculator" web app using Streamlit
