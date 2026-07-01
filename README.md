# Loan Approval System

This project builds a machine learning-based loan approval system and provides a Streamlit web app for making predictions.

## Project Files
- Demo.py - Streamlit app for the loan approval interface
- train_model.py - Script to generate synthetic training data and train the model
- loan_data.csv - Generated dataset
- loan_model.pkl - Trained model artifact
- scaler.pkl - Feature scaler artifact

## Requirements
Install the required Python packages:

```bash
pip install streamlit pandas numpy scikit-learn joblib
```

## Run the Project

### 1. Train the model
Run the training script once to generate the dataset and model files:

```bash
python train_model.py
```

### 2. Start the Streamlit app
Launch the web app:

```bash
streamlit run Demo.py
```

Then open the local URL shown in the terminal (usually http://localhost:8501).

## Usage
- Enter applicant details in the form.
- Choose the applicant profile type.
- Click the button to receive an approval or rejection prediction.

## Notes
- The training script creates synthetic data for demonstration purposes.
- The Streamlit app expects the trained model files to exist before it is launched.
