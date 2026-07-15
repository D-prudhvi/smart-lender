from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load the model and preprocessing objects
try:
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('label_encoders.pkl', 'rb') as f:
        label_encoders = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('model_columns.pkl', 'rb') as f:
        model_columns = pickle.load(f)
    print("Model and preprocessors loaded successfully.")
except Exception as e:
    print(f"Error loading model or preprocessors: {e}")
    print("Please run train.py first to generate these files.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Get data from form
        try:
            form_data = {
                'Gender': request.form['gender'],
                'Marital_Status': request.form['marital_status'],
                'Education': request.form['education'],
                'Employment_Status': request.form['employment_status'],
                'Income': float(request.form['income']),
                'Loan_Amount': float(request.form['loan_amount']),
                'Loan_Term': float(request.form['loan_term']),
                'Credit_History': float(request.form['credit_history']),
                'Property_Area': request.form['property_area']
            }

            # Create a DataFrame
            input_df = pd.DataFrame([form_data])

            # Ensure columns are in the same order as training
            input_df = input_df[model_columns]

            # Separate categorical and numerical columns for processing
            categorical_cols = input_df.select_dtypes(include=['object']).columns
            
            # Encode categorical variables
            for col in categorical_cols:
                if col in label_encoders:
                    le = label_encoders[col]
                    # Handle unseen labels gracefully by assigning to the most frequent class or skipping
                    # For simplicity, assuming the form only allows valid options
                    input_df[col] = le.transform(input_df[col])
            
            # Prediction using the original unscaled data since XGBoost does not strictly require scaling
            # Wait, in train.py XGBoost was trained on UN-scaled data. 
            # I will pass input_df directly to model.
            
            prediction = model.predict(input_df)
            
            if prediction[0] == 1:
                result = "Approved"
                confidence = "High Confidence" # based on scenario 1
            else:
                result = "Rejected"
                confidence = "High-Risk Application" # based on scenario 2

            return render_template('result.html', prediction_text=f'Loan Application Status: {result}', details=confidence, result=result)

        except Exception as e:
            return render_template('result.html', prediction_text=f'Error processing request: {str(e)}', details="Please check your inputs.", result="Error")

if __name__ == "__main__":
    app.run(debug=True, port=5000)
