import pandas as pd
import numpy as np

def generate_synthetic_loan_data(num_samples=1000):
    np.random.seed(42)

    data = {
        'Gender': np.random.choice(['Male', 'Female'], num_samples, p=[0.6, 0.4]),
        'Marital_Status': np.random.choice(['Single', 'Married'], num_samples, p=[0.4, 0.6]),
        'Education': np.random.choice(['Graduate', 'Not Graduate'], num_samples, p=[0.75, 0.25]),
        'Employment_Status': np.random.choice(['Employed', 'Self-Employed'], num_samples, p=[0.8, 0.2]),
        'Income': np.random.lognormal(mean=10.5, sigma=0.8, size=num_samples).round(0),
        'Loan_Amount': np.random.lognormal(mean=5.0, sigma=0.6, size=num_samples).round(0) * 1000,
        'Loan_Term': np.random.choice([120, 180, 240, 360, 480], num_samples, p=[0.05, 0.1, 0.15, 0.6, 0.1]),
        'Credit_History': np.random.choice([1.0, 0.0], num_samples, p=[0.85, 0.15]),
        'Property_Area': np.random.choice(['Urban', 'Semiurban', 'Rural'], num_samples, p=[0.33, 0.34, 0.33])
    }

    df = pd.DataFrame(data)

    # Simple logic for target variable 'Loan_Status' to make models learn realistic patterns
    # Higher income, lower loan amount, good credit history, and being graduate helps.
    
    # Calculate a score
    score = np.zeros(num_samples)
    
    # Credit history is most important
    score += df['Credit_History'] * 10
    
    # Income to Loan Ratio
    ratio = df['Income'] / (df['Loan_Amount'] + 1)
    score += np.clip(ratio * 10, 0, 5)
    
    # Education
    score += np.where(df['Education'] == 'Graduate', 2, 0)
    
    # Property area
    score += np.where(df['Property_Area'] == 'Semiurban', 1, 0)

    # Add some noise
    score += np.random.normal(0, 2, num_samples)

    # Threshold for approval
    threshold = np.percentile(score, 30) # roughly 70% approval rate
    
    df['Loan_Status'] = np.where(score >= threshold, 1, 0)

    return df

if __name__ == "__main__":
    print("Generating synthetic dataset...")
    df = generate_synthetic_loan_data(2000)
    df.to_csv('loan_data.csv', index=False)
    print("Dataset saved as loan_data.csv")
    print(df.head())
    print("Target distribution:")
    print(df['Loan_Status'].value_counts(normalize=True))
