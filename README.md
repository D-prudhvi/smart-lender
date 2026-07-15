# Smart Lender 🏦

Smart Lender is a machine learning-powered web application designed to predict the creditworthiness of loan applicants. It enables banks and financial institutions to make faster, data-driven loan approval decisions.

## Features

* **Machine Learning Models**: Evaluates applicant data using Decision Tree, Random Forest, K-Nearest Neighbors (KNN), and XGBoost.
* **XGBoost Integration**: The application uses the best-performing XGBoost model for real-time predictions.
* **Interactive UI**: A modern, glassmorphism-inspired web interface built with Flask and Vanilla CSS.
* **Comprehensive Inputs**: Analyzes Gender, Marital Status, Education, Employment Status, Income, Loan Amount, Loan Term, Credit History, and Property Area.

## Scenarios Supported

1. **Fast-Track Approval**: Confidently approves low-risk applicants (e.g., high income, good credit).
2. **High-Risk Detection**: Flags high-risk applicants (e.g., bad credit history, unstable income) for manual review.

## Installation and Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/smart-lender.git
   cd smart-lender
   ```

2. **Install dependencies:**
   It is recommended to use a virtual environment.
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate Data (if required):**
   This script generates the synthetic `loan_data.csv` dataset.
   ```bash
   python generate_data.py
   ```

4. **Train the Models:**
   This script processes the data, evaluates all four algorithms, and saves the XGBoost model as `model.pkl` along with other preprocessing objects.
   ```bash
   python train.py
   ```

5. **Run the Application:**
   Start the Flask web server.
   ```bash
   python app.py
   ```
   Open your browser and go to `http://127.0.0.1:5000`.

## Tech Stack
* Python
* Flask
* Scikit-Learn
* XGBoost
* Pandas & NumPy
* Vanilla CSS / HTML
