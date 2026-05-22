from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

model = None
scaler = None
feature_names = None
model_metrics = {}

def engineer_features(df):
    df = df.copy()
    df['temperature_difference'] = df['Process temperature [K]'] - df['Air temperature [K]']
    df['Mechanical Power [W]'] = np.round(
        (df['Torque [Nm]'] * df['Rotational speed [rpm]'] * 2 * np.pi) / 60, 4
    )
    return df

def type_encode(t):
    mapping = {'L': 0, 'M': 1, 'H': 2}
    return mapping.get(str(t).upper(), 0)

@app.route('/train', methods=['POST'])
def train():
    global model, scaler, feature_names, model_metrics

    data = request.get_json(silent=True) or {}
    csv_path = data.get('csv_path', r'C:\Users\DUMBRE\Downloads\prob1\ai4i2020.csv')

    if not os.path.exists(csv_path):
        return jsonify({'error': f'Dataset not found at: {csv_path}'}), 400

    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        return jsonify({'error': f'Could not read CSV: {e}'}), 400

    required = ['Type', 'Air temperature [K]', 'Process temperature [K]',
                'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]',
                'Machine failure']
    missing = [c for c in required if c not in df.columns]
    if missing:
        return jsonify({'error': f'Missing columns: {missing}'}), 400

    df.drop(columns=[c for c in ['UDI', 'Product ID'] if c in df.columns], inplace=True)
    df.drop(columns=[c for c in ['TWF','HDF','PWF','OSF','RNF'] if c in df.columns], inplace=True)

    df = engineer_features(df)

    from sklearn.preprocessing import LabelEncoder, StandardScaler
    df['Type'] = LabelEncoder().fit_transform(df['Type'])

    Y = df.pop('Machine failure')
    X = df

    sc = StandardScaler()
    X_scaled = pd.DataFrame(sc.fit_transform(X), columns=X.columns)

    from imblearn.over_sampling import SMOTE
    X_res, y_res = SMOTE(random_state=42).fit_resample(X_scaled, Y)

    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.1, random_state=42)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

    rf = RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100)
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    y_prob = rf.predict_proba(X_test)[:, 1]

    acc    = accuracy_score(y_test, y_pred)
    roc    = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)

    model = rf
    scaler = sc
    feature_names = X.columns.tolist()

    model_metrics = {
        'accuracy': round(acc * 100, 2),
        'roc_auc':  round(roc, 4),
        'precision': round(report['1']['precision'], 4),
        'recall':    round(report['1']['recall'], 4),
        'f1':        round(report['1']['f1-score'], 4),
        'train_samples': len(X_train),
        'test_samples':  len(X_test),
    }

    return jsonify({'success': True, 'metrics': model_metrics})

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'error': 'Model not trained yet.'}), 400

    data = request.get_json()
    try:
        row = {
            'Type': type_encode(data['type']),
            'Air temperature [K]':    float(data['air_temp']),
            'Process temperature [K]': float(data['process_temp']),
            'Rotational speed [rpm]': float(data['rpm']),
            'Torque [Nm]':            float(data['torque']),
            'Tool wear [min]':        float(data['tool_wear']),
        }
        df_row = engineer_features(pd.DataFrame([row]))[feature_names]
        df_scaled = scaler.transform(df_row)

        pred = model.predict(df_scaled)[0]
        prob = model.predict_proba(df_scaled)[0]

        return jsonify({
            'prediction': int(pred),
            'probability_failure': round(float(prob[1]) * 100, 2),
            'probability_ok':      round(float(prob[0]) * 100, 2),
            'label': 'FAILURE PREDICTED' if pred == 1 else 'MACHINE OK',
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/status')
def status():
    return jsonify({'trained': model is not None, 'metrics': model_metrics})

@app.route('/')
def index():
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
