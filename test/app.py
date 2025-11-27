from flask import Flask, request, jsonify
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import boto3
import json
import os

app = Flask(__name__)

# Load the trained model, scaler, and encoders
try:
    with open('diabetes_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('label_encoders.pkl', 'rb') as f:
        encoders = pickle.load(f)
    print("✓ Model and encoders loaded successfully")
except Exception as e:
    print(f"Error loading model files: {e}")
    model = None
    scaler = None
    encoders = None

# S3 configuration (for Challenge Task)
S3_BUCKET_NAME = os.getenv('S3_BUCKET_NAME', 'diabetes-predictions-monireach-2025')
s3_client = None

try:
    s3_client = boto3.client('s3')
    print("✓ S3 client initialized")
except Exception as e:
    print(f"S3 client not initialized: {e}")

def preprocess_input(data):
    """Preprocess input data for prediction"""
    try:
        # Extract features
        gender = data.get('gender', '').lower()
        age = float(data.get('age', 0))
        hypertension = int(data.get('hypertension', 0))
        heart_disease = int(data.get('heart_disease', 0))
        smoking_history = data.get('smoking_history', '').lower()
        bmi = float(data.get('bmi', 0))
        hba1c_level = float(data.get('HbA1c_level', 0))
        blood_glucose_level = float(data.get('blood_glucose_level', 0))
        
        # Encode gender
        gender_encoded = 0 if gender == 'female' else 1
        
        # Encode smoking history
        smoking_mapping = encoders['smoking_mapping']
        smoking_encoded = smoking_mapping.get(smoking_history, 1)
        
        # Create feature array
        features = np.array([[
            gender_encoded,
            age,
            hypertension,
            heart_disease,
            smoking_encoded,
            bmi,
            hba1c_level,
            blood_glucose_level
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        return features_scaled, None
    
    except Exception as e:
        return None, str(e)

def save_to_s3(input_data, prediction, confidence):
    """Save prediction data to S3 bucket (Challenge Task)"""
    if s3_client is None:
        return False, "S3 client not initialized"
    
    try:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"predictions/prediction_{timestamp}.json"
        
        data_to_save = {
            'timestamp': datetime.now().isoformat(),
            'input': input_data,
            'prediction': prediction,
            'confidence': confidence
        }
        
        s3_client.put_object(
            Bucket=S3_BUCKET_NAME,
            Key=filename,
            Body=json.dumps(data_to_save),
            ContentType='application/json'
        )
        
        return True, filename
    
    except Exception as e:
        return False, str(e)

@app.route('/', methods=['GET'])
def home():
    """Home endpoint"""
    return jsonify({
        'message': 'Diabetes Prediction API',
        'status': 'running',
        'endpoints': {
            '/predict': 'POST - Make a prediction',
            '/health': 'GET - Check API health'
        }
    })

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        # Check if model is loaded
        if model is None or scaler is None:
            return jsonify({
                'error': 'Model not loaded',
                'status': 'failed'
            }), 500
        
        # Get JSON data from request
        data = request.get_json()
        
        if not data:
            return jsonify({
                'error': 'No input data provided',
                'status': 'failed'
            }), 400
        
        # Preprocess input
        features, error = preprocess_input(data)
        
        if error:
            return jsonify({
                'error': f'Preprocessing error: {error}',
                'status': 'failed'
            }), 400
        
        # Make prediction
        prediction = model.predict(features)[0]
        prediction_proba = model.predict_proba(features)[0]
        
        # Prepare response
        result = {
            'status': 'success',
            'input': {
                'gender': data.get('gender'),
                'age': data.get('age'),
                'hypertension': data.get('hypertension'),
                'heart_disease': data.get('heart_disease'),
                'smoking_history': data.get('smoking_history'),
                'bmi': data.get('bmi'),
                'HbA1c_level': data.get('HbA1c_level'),
                'blood_glucose_level': data.get('blood_glucose_level')
            },
            'prediction': {
                'diabetes': int(prediction),
                'result': 'Diabetic' if prediction == 1 else 'Not Diabetic',
                'confidence': {
                    'no_diabetes': float(round(prediction_proba[0] * 100, 2)),
                    'diabetes': float(round(prediction_proba[1] * 100, 2))
                }
            },
            'timestamp': datetime.now().isoformat()
        }
        
        # Save to S3 (Challenge Task)
        if s3_client:
            saved, s3_info = save_to_s3(
                result['input'], 
                result['prediction'],
                result['prediction']['confidence']
            )
            if saved:
                result['s3_saved'] = True
                result['s3_file'] = s3_info
            else:
                result['s3_saved'] = False
                result['s3_error'] = s3_info
        
        return jsonify(result), 200
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'failed'
        }), 500

if __name__ == '__main__':
    # Run on all interfaces, port 5000
    app.run(host='0.0.0.0', port=5000, debug=False)