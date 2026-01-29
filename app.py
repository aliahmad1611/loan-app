from flask import Flask, request, render_template
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# ==========================================
# 1. LOAD THE BRAINS (ONCE)
# ==========================================
# We load these outside the route so they are ready in memory
print("Loading models...")
model = joblib.load('model_logistic.pkl')
scaler = joblib.load('scaler.pkl')
model_columns = joblib.load('model_columns.pkl')

le_gender = joblib.load('le_gender.pkl')
le_married = joblib.load('le_married.pkl')
le_education = joblib.load('le_education.pkl')
le_self_employed = joblib.load('le_self_employed.pkl')
le_dependents = joblib.load('le_dependents.pkl')
le_loan = joblib.load('le_Loan.pkl')
print("✅ Models loaded!")

# ==========================================
# 2. THE ROUTES (URLS)
# ==========================================

@app.route('/')
def home():
    # Show the empty form
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # A. GET DATA FROM HTML FORM
        # request.form['name_in_html']
        gender = request.form['Gender']
        married = request.form['Married']
        dependents = request.form['Dependents']
        education = request.form['Education']
        self_employed = request.form['Self_Employed']
        
        applicant_income = float(request.form['ApplicantIncome'])
        co_applicant_income = float(request.form['CoapplicantIncome'])
        loan_amount = float(request.form['LoanAmount'])
        loan_term = float(request.form['Loan_Amount_Term'])
        credit_history = float(request.form['Credit_History'])
        property_area = request.form['Property_Area']

        # B. CREATE ZERO TEMPLATE (The "Software Engineering" trick!)
        df_input = pd.DataFrame(columns=model_columns)
        df_input.loc[0] = 0

        # C. FILL DATA
        # Encode Categorical Variables
        df_input['Gender_encoded'] = le_gender.transform([gender])[0]
        df_input['Married_encoded'] = le_married.transform([married])[0]
        df_input['Dependents_encoded'] = le_dependents.transform([dependents])[0]
        df_input['Education_encoded'] = le_education.transform([education])[0]
        df_input['Self_Employed_encoded'] = le_self_employed.transform([self_employed])[0]

        # Fill Numerical Variables
        df_input['ApplicantIncome'] = applicant_income
        df_input['CoapplicantIncome'] = co_applicant_income
        df_input['LoanAmount'] = loan_amount
        df_input['Loan_Amount_Term'] = loan_term
        df_input['Credit_History'] = credit_history

        # Handle Area (Dynamic Logic)
        area_col = "Property_Area_" + property_area
        if area_col in df_input.columns:
            df_input[area_col] = 1

        # D. PREDICT
        df_scaled = scaler.transform(df_input)
        prediction_num = model.predict(df_scaled)[0]
        prediction_text = le_loan.inverse_transform([prediction_num])[0]

        # E. SEND RESULT BACK
        if prediction_text == 'Y':
            result_message = "🎉 Approved! You are eligible for the loan."
            result_color = "green"
        else:
            result_message = "🚫 Rejected. The risk is too high."
            result_color = "red"

        # ... (Prediction logic is same) ...

        # E. SEND RESULT + OLD VALUES BACK
        return render_template('index.html', 
                               prediction_text=result_message, 
                               result_color=result_color,
                               # Send back the inputs so the form remembers them
                               gender=gender,
                               married=married,
                               dependents=dependents,
                               education=education,
                               self_employed=self_employed,
                               applicant_income=applicant_income,
                               co_applicant_income=co_applicant_income,
                               loan_amount=loan_amount,
                               loan_term=loan_term,
                               credit_history=str(credit_history), # Convert to string for matching in HTML
                               property_area=property_area
                               )

    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}", result_color="black")

if __name__ == "__main__":
    app.run(debug=True)