from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import pickle
import os
import json

app = Flask(__name__)

class AdvertisingModel:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.metrics = {}
        self.feature_names = ['TV', 'Radio', 'Newspaper']
        
    def load_data(self):
        """Load the advertising dataset"""
        df = pd.read_csv('Advertising.csv')
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data"""
        X = df[self.feature_names]
        y = df['Sales']
        return X, y
    
    def train_model(self, model_type='linear'):
        """Train the model and calculate metrics"""
        df = self.load_data()
        X, y = self.preprocess_data(df)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        if model_type == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            self.model = LinearRegression()
        
        self.model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = self.model.predict(X_test_scaled)
        
        # Calculate metrics
        self.metrics = {
            'mse': float(mean_squared_error(y_test, y_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
            'mae': float(mean_absolute_error(y_test, y_pred)),
            'r2': float(r2_score(y_test, y_pred)),
            'model_type': model_type
        }
        
        # Save model
        self.save_model()
        
        return self.metrics, y_test.tolist(), y_pred.tolist()
    
    def predict(self, tv, radio, newspaper):
        """Make prediction for new data"""
        if self.model is None or self.scaler is None:
            return None
        
        # Prepare input
        input_data = np.array([[tv, radio, newspaper]])
        input_scaled = self.scaler.transform(input_data)
        
        # Make prediction
        prediction = self.model.predict(input_scaled)[0]
        return float(prediction)
    
    def save_model(self):
        """Save the trained model"""
        if not os.path.exists('models'):
            os.makedirs('models')
        
        with open('models/advertising_model.pkl', 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'metrics': self.metrics,
                'feature_names': self.feature_names
            }, f)
    
    def load_model(self):
        """Load the trained model"""
        try:
            with open('models/advertising_model.pkl', 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                self.metrics = data['metrics']
                self.feature_names = data['feature_names']
            return True
        except FileNotFoundError:
            return False

# Initialize model
advertising_model = AdvertisingModel()

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train():
    """Train the model"""
    try:
        model_type = request.json.get('model_type', 'linear')
        metrics, y_test, y_pred = advertising_model.train_model(model_type)
        
        return jsonify({
            'success': True,
            'metrics': metrics,
            'y_test': y_test,
            'y_pred': y_pred,
            'message': f'{model_type.replace("_", " ").title()} model trained successfully!'
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/predict', methods=['POST'])
def predict():
    """Make prediction"""
    try:
        data = request.json
        tv = float(data['tv'])
        radio = float(data['radio'])
        newspaper = float(data['newspaper'])
        
        # Load model if not loaded
        if advertising_model.model is None:
            if not advertising_model.load_model():
                return jsonify({
                    'success': False,
                    'error': 'No trained model found. Please train a model first.'
                }), 400
        
        prediction = advertising_model.predict(tv, radio, newspaper)
        
        if prediction is None:
            return jsonify({
                'success': False,
                'error': 'Model not available'
            }), 400
        
        return jsonify({
            'success': True,
            'prediction': prediction,
            'input': {
                'tv': tv,
                'radio': radio,
                'newspaper': newspaper
            }
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/metrics')
def get_metrics():
    """Get model metrics"""
    if advertising_model.model is None:
        if not advertising_model.load_model():
            return jsonify({
                'success': False,
                'error': 'No trained model found'
            }), 400
    
    return jsonify({
        'success': True,
        'metrics': advertising_model.metrics
    })

@app.route('/data_info')
def data_info():
    """Get dataset information"""
    try:
        df = advertising_model.load_data()
        
        info = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'head': df.head().to_dict('records'),
            'describe': df.describe().to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'correlation': df.corr().to_dict()
        }
        
        return jsonify({
            'success': True,
            'data_info': info
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

if __name__ == '__main__':
    app.run(debug=True)