import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score
import pickle

def main():
    print("Loading data...")
    try:
        df = pd.read_csv('loan_data.csv')
    except FileNotFoundError:
        print("loan_data.csv not found. Please run generate_data.py first.")
        return

    # Data Preprocessing
    print("Preprocessing data...")
    # Separate features and target
    X = df.drop('Loan_Status', axis=1)
    y = df['Loan_Status']

    # Identify categorical and numerical columns
    categorical_cols = X.select_dtypes(include=['object']).columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns

    # Fill missing values if any (synthetic data doesn't have them, but good practice)
    for col in numerical_cols:
        X[col].fillna(X[col].median(), inplace=True)
    for col in categorical_cols:
        X[col].fillna(X[col].mode()[0], inplace=True)

    # Encode categorical variables using LabelEncoder
    label_encoders = {}
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
    
    # Save label encoders for use in the Flask app
    with open('label_encoders.pkl', 'wb') as f:
        pickle.dump(label_encoders, f)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Scale numerical features (important for KNN)
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numerical_cols] = scaler.fit_transform(X_train[numerical_cols])
    X_test_scaled[numerical_cols] = scaler.transform(X_test[numerical_cols])
    
    # Save the scaler for use in the Flask app
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    # Also save the columns order
    with open('model_columns.pkl', 'wb') as f:
        pickle.dump(list(X.columns), f)

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
        "XGBoost": XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    }

    best_model = None
    best_accuracy = 0
    best_model_name = ""

    print("\nTraining and Evaluating Models:")
    for name, model in models.items():
        # Use scaled data for KNN
        if name == "K-Nearest Neighbors (KNN)":
            model.fit(X_train_scaled, y_train)
            train_preds = model.predict(X_train_scaled)
            test_preds = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            train_preds = model.predict(X_train)
            test_preds = model.predict(X_test)
            
        train_acc = accuracy_score(y_train, train_preds)
        test_acc = accuracy_score(y_test, test_preds)
        
        print(f"{name}:")
        print(f"  Training Accuracy: {train_acc*100:.1f}%")
        print(f"  Testing Accuracy:  {test_acc*100:.1f}%")
        
        if name == "XGBoost":
            xgboost_model = model

    print(f"\nSaving XGBoost model as it is the target model for this project...")
    with open('model.pkl', 'wb') as f:
        pickle.dump(xgboost_model, f)
    print("Model saved as model.pkl")
    print("Preprocessing objects saved (label_encoders.pkl, scaler.pkl, model_columns.pkl)")

if __name__ == "__main__":
    main()
