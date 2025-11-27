import requests
import json

# API endpoint (change to your EC2 public IP when deployed)
# For local testing: http://localhost:5000
# For EC2: http://YOUR_EC2_PUBLIC_IP:5000
BASE_URL = "http://localhost:5000"

def test_health():
    """Test health endpoint"""
    print("=" * 60)
    print("Testing /health endpoint")
    print("=" * 60)
    
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_prediction(person_data, person_name):
    """Test prediction endpoint"""
    print("=" * 60)
    print(f"Testing Prediction for {person_name}")
    print("=" * 60)
    
    print("Input Data:")
    print(json.dumps(person_data, indent=2))
    print()
    
    headers = {'Content-Type': 'application/json'}
    response = requests.post(
        f"{BASE_URL}/predict",
        headers=headers,
        json=person_data
    )
    
    print(f"Status Code: {response.status_code}")
    print("\nResponse:")
    print(json.dumps(response.json(), indent=2))
    print()

# Test health check
test_health()

# Test Person 1
person1 = {
    "gender": "Female",
    "age": 50,
    "hypertension": 1,
    "heart_disease": 1,
    "smoking_history": "No Info",
    "bmi": 32.35,
    "HbA1c_level": 6.23,
    "blood_glucose_level": 80
}
test_prediction(person1, "Person 1")

# Test Person 2
person2 = {
    "gender": "male",
    "age": 30,
    "hypertension": 0,
    "heart_disease": 0,
    "smoking_history": "current",
    "bmi": 26.15,
    "HbA1c_level": 4.23,
    "blood_glucose_level": 90
}
test_prediction(person2, "Person 2")

print("=" * 60)
print("Testing Complete!")
print("=" * 60)