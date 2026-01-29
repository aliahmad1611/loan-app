#Loan Prediction by Logistic Regression
#import train test split
from sklearn.model_selection import train_test_split
#importing Logistic Regression
from sklearn.linear_model import LogisticRegression
#scaling the data
from sklearn.preprocessing import StandardScaler
#model accuracy
from sklearn.metrics import accuracy_score
#import label encoder
from sklearn.preprocessing import LabelEncoder
import pandas as pd

dataset = pd.read_csv('loan_data.csv')

df=pd.DataFrame(dataset)
df=df.dropna()

#encoding df gender male/female

le_gender=LabelEncoder()
le_married=LabelEncoder()
le_education=LabelEncoder()
le_self_employed=LabelEncoder()
le_dependents=LabelEncoder()
le_Loan=LabelEncoder()

df['Gender_encoded']=le_gender.fit_transform(df['Gender'])
df['Married_encoded']=le_married.fit_transform(df['Married'])
df['Education_encoded']=le_education.fit_transform(df['Education'])   
df['Self_Employed_encoded']=le_self_employed.fit_transform(df['Self_Employed'])
property_cols=pd.get_dummies(df['Property_Area'], prefix='Property_Area').astype(int)
df['Dependents_encoded']=le_dependents.fit_transform(df['Dependents'])
df['Loan_Status_encoded']=le_Loan.fit_transform(df['Loan_Status'])

part1=df[["Gender" , "Gender_encoded" ,"Married" , "Married_encoded",
         "Education" , "Education_encoded","Self_Employed" , "Self_Employed_encoded",
         "Dependents" , "Dependents_encoded",
         "Property_Area"]]
         
part_2=property_cols 

part3=df[["Loan_Status" , "Loan_Status_encoded"]]
new_df_encoded=pd.concat([part1, part_2, part3] , axis=1)
new_df_encoded.to_excel('new_encoded_loan_data.xlsx', index=False)

df_to_train_model_p1=df[["Gender_encoded" ,"Married_encoded",
        "Dependents_encoded","Education_encoded","Self_Employed_encoded",
        "ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term",
        "Credit_History"]]
        
df_to_train_model_p2=property_cols
df_to_train_model_p3=df[["Loan_Status_encoded"]]

df_to_train_model=pd.concat([df_to_train_model_p1, df_to_train_model_p2, df_to_train_model_p3] , axis=1)

# Gender,Married,Dependents,Education,Self_Employed,ApplicantIncome,CoapplicantIncome,LoanAmount,Loan_Amount_Term,Credit_History,Property_Area,Loan_Status
df_to_train_model.to_excel('loan_data_for_model.xlsx', index=False)       

X_train, X_test, y_train, y_test = train_test_split(df_to_train_model.drop(columns=['Loan_Status_encoded']), df_to_train_model['Loan_Status_encoded'], test_size=0.2, random_state=42)

Std_scaler=StandardScaler()
X_train_scaled=Std_scaler.fit_transform(X_train)
X_test_scaled=Std_scaler.transform(X_test)



model=LogisticRegression()
model.fit(X_train_scaled, y_train)
y_predicted=model.predict(X_test_scaled)
accuracy=accuracy_score(y_test, y_predicted)
y_predicted=le_Loan.inverse_transform(y_predicted)
print("predicted values: ", y_predicted)
print("Model Accuracy: ", accuracy)



import joblib

# 1. Save the Model (The Brain)
joblib.dump(model, 'model_logistic.pkl')

# 2. Save the Scaler (The Ruler)
# We need this to scale the user's input exactly like the training data
joblib.dump(Std_scaler, 'scaler.pkl')

# 3. Save the Encoders (The Translators)
# We need these to translate "Male", "Graduate", etc. into numbers
joblib.dump(le_gender, 'le_gender.pkl')
joblib.dump(le_married, 'le_married.pkl')
joblib.dump(le_education, 'le_education.pkl')
joblib.dump(le_self_employed, 'le_self_employed.pkl')
joblib.dump(le_dependents, 'le_dependents.pkl')
joblib.dump(le_Loan, 'le_Loan.pkl')
# ... (Training code) ...

# 1. Get the column names exactly as the model saw them
# (e.g., ['Gender_encoded', ..., 'Property_Area_Rural', 'Property_Area_Urban', ...])
model_columns = X_train.columns

# 2. Save this list!
joblib.dump(model_columns, 'model_columns.pkl') 

print("✅ Model columns saved. We will need these for prediction!")

print("✅ All files saved! Ready to build the App.")