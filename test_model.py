import pandas as pd
import joblib
import numpy as np

# =========================================
# 1. LOAD SAVED BRAINS (Model & Tools)
# =========================================
print("Loading system files... Please wait.")
model = joblib.load('model_logistic.pkl')
scaler = joblib.load('scaler.pkl')
model_columns = joblib.load('model_columns.pkl')

# Load Encoders
le_gender = joblib.load('le_gender.pkl')
le_married = joblib.load('le_married.pkl')
le_education = joblib.load('le_education.pkl')
le_self_employed = joblib.load('le_self_employed.pkl')
le_dependents = joblib.load('le_dependents.pkl')
le_loan = joblib.load('le_Loan.pkl')

print("✅ System Loaded! Let's check your loan eligibility.\n")

# =========================================
# 2. CREATE THE ZERO TEMPLATE
# =========================================
# We make a dataframe with exactly the columns the model expects, filled with 0
df_input = pd.DataFrame(columns=model_columns)
df_input.loc[0] = 0 

# =========================================
# 3. ASK FOR INPUT (Interactive)
# =========================================

# --- A. Text Inputs (Categorical) ---
# We take the input and immediately Encode it using the saved Encoders
try:
    print("--- Personal Details ---")
    val = input("Gender (Male/Female): ")
    df_input['Gender_encoded'] = le_gender.transform([val])[0]

    val = input("Married (Yes/No): ")
    df_input['Married_encoded'] = le_married.transform([val])[0]

    val = input("Dependents (0/1/2/3+): ")
    df_input['Dependents_encoded'] = le_dependents.transform([val])[0]

    val = input("Education (Graduate/Not Graduate): ")
    df_input['Education_encoded'] = le_education.transform([val])[0]

    val = input("Self_Employed (Yes/No): ")
    df_input['Self_Employed_encoded'] = le_self_employed.transform([val])[0]

    print("\n--- Financial Details ---")
    # --- B. Number Inputs ---
    df_input['ApplicantIncome'] = float(input("Applicant Income (e.g., 5000): "))
    df_input['CoapplicantIncome'] = float(input("Co-Applicant Income (e.g., 2000): "))
    df_input['LoanAmount'] = float(input("Loan Amount (e.g., 150): "))
    df_input['Loan_Amount_Term'] = float(input("Loan Term (Days, e.g., 360): "))
    
    credit_hist = input("Credit History (1 for Good, 0 for Bad): ")
    df_input['Credit_History'] = float(credit_hist)

    # --- C. The Special "Area" Logic ---
    print("\n--- Property Details ---")
    area_input = input("Property Area (Rural/Semiurban/Urban): ")
    
    # Construct the column name dynamically
    area_col_name = "Property_Area_" + area_input

    # Check if this column exists in our template
    if area_col_name in df_input.columns:
        df_input[area_col_name] = 1  # Flip the switch to 1
    else:
        print(f"⚠️ Warning: '{area_input}' is not recognized. Treating as unknown.")

    # =========================================
    # 4. PREDICT
    # =========================================
    print("\nThinking...")
    
    # Scale the data (using the saved scaler)
    df_input_scaled = scaler.transform(df_input)

    # Get Prediction (0 or 1)
    prediction_num = model.predict(df_input_scaled)[0]

    # Convert 0/1 back to 'Y' or 'N'
    prediction_text = le_loan.inverse_transform([prediction_num])[0]

    print("=======================================")
    if prediction_text == 'Y':
        print("🎉 RESULT: Approved! Your loan is likely to be granted.")
    else:
        print("🚫 RESULT: Rejected. High risk detected.")
    print("=======================================")

except ValueError as e:
    print(f"\n❌ Input Error: {e}")
    print("Please make sure you type numbers for income and exact spellings for text.")
except Exception as e:
    print(f"\n❌ Error: {e}")