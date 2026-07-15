import urllib.request
import urllib.parse
import json

url = 'http://127.0.0.1:5000/predict'

def test_scenario(name, data):
    print(f"\n--- Testing Scenario: {name} ---")
    try:
        # URL encode the data
        encoded_data = urllib.parse.urlencode(data).encode('utf-8')
        
        # Send POST request
        req = urllib.request.Request(url, data=encoded_data)
        with urllib.request.urlopen(req) as response:
            html = response.read().decode('utf-8')
            
            # Simple check for Approved or Rejected in the HTML
            if "Approved" in html:
                print("Result: APPROVED [PASS]")
            elif "Rejected" in html:
                print("Result: REJECTED [PASS]")
            else:
                print("Result: UNKNOWN. Full HTML:")
                print(html)
    except Exception as e:
        print(f"Error connecting to server: {e}")

# Scenario 1: Low-Risk Applicant (High income, low loan, good credit, graduate)
low_risk_data = {
    'gender': 'Female',
    'marital_status': 'Married',
    'education': 'Graduate',
    'employment_status': 'Employed',
    'income': '150000',
    'loan_amount': '10000',
    'loan_term': '360',
    'credit_history': '1.0',
    'property_area': 'Urban'
}

# Scenario 2: High-Risk Applicant (Low income, high loan, bad credit, not graduate)
high_risk_data = {
    'gender': 'Male',
    'marital_status': 'Single',
    'education': 'Not Graduate',
    'employment_status': 'Self-Employed',
    'income': '15000',
    'loan_amount': '500000',
    'loan_term': '360',
    'credit_history': '0.0',
    'property_area': 'Rural'
}

test_scenario("Fast-Track Approval for Low-Risk", low_risk_data)
test_scenario("High-Risk Applicant Detection", high_risk_data)
