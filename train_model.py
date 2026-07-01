import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

np.random.seed(42)
n_samples = 2000

# 1. Common Criteria
age = np.random.randint(18, 60, n_samples)
marital_status = np.random.choice([0, 1], n_samples) # 0: Single, 1: Married
annual_income = np.random.randint(150000, 2000000, n_samples)
cibil_score = np.random.randint(300, 900, n_samples)
existing_loans = np.random.randint(0, 3, n_samples)
dti = np.random.uniform(10, 70, n_samples) # Debt-to-Income ratio %
loan_amount = np.random.randint(50000, 5000000, n_samples)
dependents = np.random.randint(0, 4, n_samples)
applicant_type = np.random.choice(['Salaried', 'Self-Employed', 'Student'], n_samples, p=[0.5, 0.3, 0.2])

# 2. Category Specific placeholders (filled with neutral defaults, then customized)
work_exp = np.zeros(n_samples)
biz_age = np.zeros(n_samples)
cgpa = np.zeros(n_samples)
parent_income = np.zeros(n_samples)

# Generate realistic profiles based on type
loan_status = []
for i in range(n_samples):
    # Base scoring logic
    score = (cibil_score[i] * 0.4) - (dti[i] * 2) - (existing_loans[i] * 20)
    
    if applicant_type[i] == 'Salaried':
        work_exp[i] = np.random.randint(0, 15)
        # Rule: Experience and Income boost score
        score += (work_exp[i] * 15) + (annual_income[i] / 50000)
        status = 1 if score > 200 and cibil_score[i] > 650 else 0
        
    elif applicant_type[i] == 'Self-Employed':
        biz_age[i] = np.random.randint(0, 20)
        score += (biz_age[i] * 12) + (annual_income[i] / 60000)
        status = 1 if score > 220 and cibil_score[i] > 680 and biz_age[i] >= 2 else 0
        
    else: # Student
        cgpa[i] = np.random.uniform(5.0, 10.0)
        parent_income[i] = np.random.randint(200000, 1500000)
        score += (cgpa[i] * 25) + (parent_income[i] / 40000)
        status = 1 if score > 180 and cgpa[i] >= 7.0 and parent_income[i] >= 400000 else 0
        
    loan_status.append(status)

# Create DataFrame
df = pd.DataFrame({
    'Age': age, 'Marital_Status': marital_status, 'Annual_Income': annual_income,
    'CIBIL_Score': cibil_score, 'Existing_Loans': existing_loans, 'DTI': dti,
    'Loan_Amount': loan_amount, 'Dependents': dependents,
    'Work_Exp': work_exp, 'Business_Age': biz_age, 'CGPA': cgpa, 'Parent_Income': parent_income,
    'Loan_Status': loan_status
})

# Save and Train
df.to_csv('loan_data.csv', index=False)
X = df.drop('Loan_Status', axis=1)
y = df['Loan_Status']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

model = RandomForestClassifier(random_state=42, class_weight='balanced')
model.fit(X_train_scaled, y_train)

joblib.dump(model, 'loan_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print(f"📈 Advanced Multi-Profile Model Trained! Accuracy: {model.score(scaler.transform(X_test), y_test)*100:.2f}%")