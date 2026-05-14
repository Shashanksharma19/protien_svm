from flask import Flask, render_template, request, jsonify, send_file
import os
import io
import json
import numpy as np
import pandas as pd
import joblib
from werkzeug.utils import secure_filename
from modules.preprocessing import preprocess_pipeline, handle_missing_values, scale_features
from modules.models import train_all_models, load_model, train_svm, save_model
from modules.evaluation import evaluate_model, compare_models

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'data'
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024
ALLOWED = {'csv'}

# Global state
trained_models = {}
scaler = None
label_encoder = None
feature_cols = []
last_metrics = []


def allowed_file(f):
    return '.' in f and f.rsplit('.', 1)[1].lower() in ALLOWED


# ── Pages ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


# ── Upload & Train ───────────────────────────────────────────────────────────

@app.route('/api/upload', methods=['POST'])
def upload_dataset():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['file']
    target_col = request.form.get('target_col', 'classification')
    if not allowed_file(file.filename):
        return jsonify({'error': 'Only CSV files allowed'}), 400

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    try:
        global scaler, label_encoder, feature_cols, trained_models, last_metrics
        X_train, X_test, y_train, y_test, scaler, label_encoder, feature_cols = \
            preprocess_pipeline(filepath, target_col)

        # Save scaler and encoder
        joblib.dump(scaler, 'models/scaler.pkl')
        joblib.dump(label_encoder, 'models/label_encoder.pkl')
        joblib.dump(feature_cols, 'models/feature_cols.pkl')

        # Train all models
        trained_models = train_all_models(X_train, y_train)

        # Evaluate all
        last_metrics = []
        for name, model in trained_models.items():
            metrics = evaluate_model(model, X_test, y_test, model_name=name.replace('_', ' ').title())
            last_metrics.append(metrics)

        compare_models(last_metrics)

        return jsonify({
            'success': True,
            'message': f'Models trained successfully on {filename}',
            'train_size': int(len(X_train)),
            'test_size': int(len(X_test)),
            'features': feature_cols,
            'metrics': last_metrics
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    return jsonify(last_metrics)


# ── Prediction ───────────────────────────────────────────────────────────────

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict protein structural class from input features"""
    global scaler, label_encoder, feature_cols

    data = request.json.get('features', {})
    model_name = request.json.get('model', 'svm')

    try:
        # Load model and preprocessing artifacts if not in memory
        if not scaler:
            scaler = joblib.load('models/scaler.pkl')
            label_encoder = joblib.load('models/label_encoder.pkl')
            feature_cols = joblib.load('models/feature_cols.pkl')

        model_map = {'svm': 'svm_model', 'neural_network': 'nn_model', 'decision_tree': 'dt_model'}
        model = load_model(model_map.get(model_name, 'svm_model'))

        # Build feature vector
        values = [float(data.get(col, 0)) for col in feature_cols]
        X = np.array(values).reshape(1, -1)
        X_scaled = scaler.transform(X)

        pred_id = model.predict(X_scaled)[0]
        proba = model.predict_proba(X_scaled)[0].tolist() if hasattr(model, 'predict_proba') else []
        pred_label = label_encoder.inverse_transform([pred_id])[0]
        confidence = round(max(proba) * 100, 2) if proba else None

        return jsonify({
            'prediction': pred_label,
            'confidence': confidence,
            'probabilities': {label_encoder.inverse_transform([i])[0]: round(p * 100, 2)
                              for i, p in enumerate(proba)}
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ── Report images ────────────────────────────────────────────────────────────

@app.route('/api/report/<filename>')
def get_report(filename):
    path = os.path.join('reports', filename)
    if os.path.exists(path):
        return send_file(path, mimetype='image/png')
    return jsonify({'error': 'File not found'}), 404


if __name__ == '__main__':
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('reports', exist_ok=True)
    app.run(debug=True, host='0.0.0.0', port=5000)
