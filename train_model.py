import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "ai4i2020.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
TYPE_MAPPING = {'L': 0, 'M': 1, 'H': 2}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['temperature_difference'] = df['Process temperature [K]'] - df['Air temperature [K]']
    df['Mechanical Power [W]'] = np.round(
        (df['Torque [Nm]'] * df['Rotational speed [rpm]'] * 2 * np.pi) / 60, 4
    )
    return df


def build_model_bundle():
    df = pd.read_csv(DATASET_PATH)

    required = [
        'Type', 'Air temperature [K]', 'Process temperature [K]',
        'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]', 'Machine failure'
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f'Missing required columns: {missing}')

    df.drop(columns=[c for c in ['UDI', 'Product ID'] if c in df.columns], inplace=True)
    df.drop(columns=[c for c in ['TWF', 'HDF', 'PWF', 'OSF', 'RNF'] if c in df.columns], inplace=True)

    df = engineer_features(df)
    df['Type'] = df['Type'].map(TYPE_MAPPING).fillna(0).astype(int)

    y = df.pop('Machine failure')
    X = df

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    X_res, y_res = SMOTE(random_state=42).fit_resample(X_scaled, y)
    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.1, random_state=42
    )

    model = RandomForestClassifier(class_weight='balanced', random_state=42, n_estimators=100)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)

    bundle = {
        'model': model,
        'scaler': scaler,
        'feature_names': X.columns.tolist(),
        'type_mapping': TYPE_MAPPING,
        'metrics': {
            'accuracy': round(acc * 100, 2),
            'roc_auc': round(roc, 4),
            'precision': round(report['1']['precision'], 4),
            'recall': round(report['1']['recall'], 4),
            'f1': round(report['1']['f1-score'], 4),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
        },
    }

    return bundle


if __name__ == '__main__':
    bundle = build_model_bundle()
    joblib.dump(bundle, MODEL_PATH)
    print(f'Model saved successfully to: {MODEL_PATH}')
    print(f'Training Metrics: {bundle["metrics"]}')
