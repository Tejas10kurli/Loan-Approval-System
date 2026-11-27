import streamlit as st
import numpy as np

st.set_page_config(page_title="Advanced Loan AI", page_icon="🏦", layout="wide")

@st.cache_resource
def load_assets():
    try:
        import joblib
        return joblib.load("loan_model.pkl"), joblib.load("scaler.pkl")
    except Exception:
        return None, None

model, scaler = load_assets()

st.title("Loan approval System")
st.write("Dynamic underwriting evaluation engine using machine learning.")
st.markdown("---")

# Dynamic Category Selector
app_type = st.radio("Select Applicant Employment Profile", ["Job Holder", "Businessman", "Student"], horizontal=True)

st.markdown("### 📋 Form Inputs")
col1, col2, col3 = st.columns(3)

# Default values for structural uniformity
work_exp, biz_age, cgpa, parent_income = 0.0, 0.0, 0.0, 0.0

with col1:
    st.subheader("Common Demographics")
    name = st.text_input("Applicant Name")
    age = st.number_input("Age", min_value=18, max_value=100, value=25)
    marital = st.selectbox("Marital Status", ["Single", "Married"])
    marital_encoded = 1 if marital == "Married" else 0
    dependents = st.number_input("Number of Dependents", min_value=0, max_value=10, value=0)

with col2:
    st.subheader("Financial Standing")
    cibil = st.slider("CIBIL / Credit Score", 300, 900, 700)
    income = st.number_input("Annual Income (₹)", min_value=0, value=500000, step=50000)
    loan_amt = st.number_input("Requested Loan Amount (₹)", min_value=10000, value=300000, step=25000)
    dti = st.slider("Debt-to-Income Ratio (DTI %)", 0, 100, 30)
    existing_loans = st.number_input("Active Continuous Loans", min_value=0, max_value=20, value=0)

with col3:
    st.subheader("Profile-Specific Verifications")
    if app_type == "Job Holder":
        work_exp = st.number_input("Years of Professional Experience", min_value=0, max_value=50, value=2)
        st.text_input("Current Company Name", value="Tech Corp Ltd")
        st.selectbox("Employment Status", ["Permanent", "Contract"])
    
    elif app_type == "Businessman":
        biz_age = st.number_input("Business Age (Years in Operation)", min_value=0, max_value=50, value=3)
        st.selectbox("Business Segment Type", ["Proprietorship", "LLP", "Private Limited"])
        st.slider("Average Net Profit Margin (%)", 0, 100, 15)
        
    elif app_type == "Student":
        cgpa = st.slider("Current Academic Performance (CGPA)", 0.0, 10.0, 8.2, step=0.1)
        parent_income = st.number_input("Parent / Guarantor Annual Income (₹)", min_value=0, value=600000)
        st.text_input("College / Institution Name", value="National Institute of Technology")

st.markdown("---")

if st.button("Run Automated Underwriting System", type="primary"):
    if not name.strip():
        st.warning("Please provide an applicant name.")
    else:
        # Build vector array matching exactly the training column order
        features = np.array([[
            age, marital_encoded, income, cibil, existing_loans, dti, 
            loan_amt, dependents, work_exp, biz_age, cgpa, parent_income
        ]])
        
        if model is not None and scaler is not None:
            scaled_features = scaler.transform(features)
            prediction = model.predict(scaled_features)[0]
            prob = model.predict_proba(scaled_features)[0][prediction] * 100
        else:
            st.warning("Running in fallback underwriting mode because the native ML runtime is blocked.")
            score = (cibil * 0.4) - (dti * 2) - (existing_loans * 20)

            if app_type == "Job Holder":
                score += (work_exp * 15) + (income / 50000)
                prediction = 1 if score > 200 and cibil > 650 else 0
            elif app_type == "Businessman":
                score += (biz_age * 12) + (income / 60000)
                prediction = 1 if score > 220 and cibil > 680 and biz_age >= 2 else 0
            else:
                score += (cgpa * 25) + (parent_income / 40000)
                prediction = 1 if score > 180 and cgpa >= 7.0 and parent_income >= 400000 else 0

            prob = min(99.0, max(51.0, 55.0 + abs(score - 200) / 2))
        
        st.subheader("🏁 Verification Decision")
        if prediction == 1:
            st.success(f"🎉 **Application Approved** for **{name}** ({app_type})")
            st.info(f"System Confidence Threshold Match: **{prob:.2f}%**")
        else:
            st.error(f"❌ **Application Rejected** due to elevated structural or repayment risk profiles.")
            st.warning(f"System Confidence Threshold Match: **{prob:.2f}%**")