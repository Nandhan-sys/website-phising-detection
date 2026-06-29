import os
import sys
import pandas as pd
import numpy as np
import joblib
from flask import Flask, request, jsonify, render_template

# Add current directory to path to ensure feature_extractor is importable
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import feature_extractor

app = Flask(__name__)

# Global variables for model and dataset
model = None
df_dataset = None

def load_resources():
    global model, df_dataset
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # 1. Load model
    model_path = os.path.join(base_dir, 'phising.pkl')
    print(f"Loading model from {model_path}...")
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            print("Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print("Warning: phising.pkl not found. Please ensure the model file exists.")

    # 2. Load dataset for URL lookup
    dataset_path = os.path.join(base_dir, 'dataset_phishing.csv')
    print(f"Loading dataset from {dataset_path}...")
    if os.path.exists(dataset_path):
        try:
            # We only need the URL and the features to match
            df_dataset = pd.read_csv(dataset_path)
            print(f"Dataset loaded successfully with {len(df_dataset)} rows!")
        except Exception as e:
            print(f"Error loading dataset: {e}")
    else:
        print("Warning: dataset_phishing.csv not found. URL lookup will be disabled.")

# Load resources on startup
load_resources()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/extract', methods=['POST'])
def extract():
    """
    Extracts features for a given URL.
    Checks the dataset first, otherwise extracts lexically and merges with defaults.
    """
    data = request.get_json() or {}
    url = data.get('url', '').strip()
    
    if not url:
        return jsonify({'error': 'URL is required'}), 400
        
    features, found = feature_extractor.get_full_features(url, df_dataset)
    return jsonify({
        'url': url,
        'features': features,
        'found_in_dataset': found
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Accepts a dictionary of features (or extracts them from a URL if only URL is provided),
    runs the model, and returns the prediction and probability.
    """
    if not model:
        return jsonify({'error': 'Model is not loaded on the server'}), 500
        
    data = request.get_json() or {}
    
    # Case A: User provided a URL
    if 'url' in data and 'features' not in data:
        url = data.get('url', '').strip()
        if not url:
            return jsonify({'error': 'URL is required'}), 400
        features, found = feature_extractor.get_full_features(url, df_dataset)
    # Case B: User provided features directly (e.g. from the Interactive Simulator)
    elif 'features' in data:
        features = data['features']
        found = data.get('found_in_dataset', False)
        url = data.get('url', '')
    else:
        return jsonify({'error': 'Either URL or features must be provided'}), 400
        
    # Convert features dict to model input vector
    try:
        input_data = feature_extractor.dict_to_model_input(features)
        
        # Run prediction
        pred = int(model.predict(input_data)[0])
        prob_arr = model.predict_proba(input_data)[0]
        
        # Safe mapping of probabilities
        prob_legitimate = float(prob_arr[0])
        prob_phishing = float(prob_arr[1])
        
        return jsonify({
            'url': url,
            'prediction': pred,  # 0 = legitimate, 1 = phishing
            'label': 'Phishing' if pred == 1 else 'Legitimate',
            'probability_phishing': prob_phishing,
            'probability_legitimate': prob_legitimate,
            'features': features,
            'found_in_dataset': found
        })
    except Exception as e:
        return jsonify({'error': f'Prediction error: {str(e)}'}), 500

if __name__ == '__main__':
    # Start Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
