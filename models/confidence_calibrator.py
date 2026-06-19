import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


CALIBRATION_FEATURES = [
    "predicted_gain",
    "abs_predicted_gain",
    "ensemble_uncertainty",
    "predicted_break",
    "predicted_delay",
    "predicted_pdr",
    "predicted_queue",
]


class ConstantConfidenceCalibrator:
    def __init__(self, probability):
        self.probability = float(probability)

    def predict_proba(self, x):
        x = np.asarray(x, dtype=np.float32)
        p = np.full(x.shape[0], self.probability, dtype=np.float32)
        return np.column_stack([1.0 - p, p])


class LogisticConfidenceCalibrator:
    def __init__(self, scaler, model):
        self.scaler = scaler
        self.model = model

    def predict_proba(self, x):
        x = np.asarray(x, dtype=np.float32)
        return self.model.predict_proba(self.scaler.transform(x))


def calibration_features(pred):
    pred = np.asarray(pred, dtype=np.float32)
    if pred.ndim == 1:
        pred = pred.reshape(1, -1)
    uncertainty = pred[:, 5] if pred.shape[1] > 5 else np.zeros(pred.shape[0], dtype=np.float32)
    return np.column_stack(
        [
            pred[:, 0],
            np.abs(pred[:, 0]),
            uncertainty,
            pred[:, 1] if pred.shape[1] > 1 else np.zeros(pred.shape[0], dtype=np.float32),
            pred[:, 2] if pred.shape[1] > 2 else np.zeros(pred.shape[0], dtype=np.float32),
            pred[:, 3] if pred.shape[1] > 3 else np.zeros(pred.shape[0], dtype=np.float32),
            pred[:, 4] if pred.shape[1] > 4 else np.zeros(pred.shape[0], dtype=np.float32),
        ]
    ).astype(np.float32)


def fit_confidence_calibrator(pred, true_gain, seed=42):
    pred = np.asarray(pred, dtype=np.float32)
    true_gain = np.asarray(true_gain, dtype=np.float32).reshape(-1)
    x = calibration_features(pred)
    y = (true_gain > 0.0).astype(np.int32)
    split = max(1, int(len(x) * 0.8))
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]
    if len(np.unique(y_train)) < 2:
        calibrator = ConstantConfidenceCalibrator(float(np.mean(y_train)) if len(y_train) else 0.0)
        proba = calibrator.predict_proba(x_test)[:, 1] if len(x_test) else np.array([], dtype=np.float32)
    else:
        scaler = StandardScaler()
        x_train_scaled = scaler.fit_transform(x_train)
        model = LogisticRegression(class_weight="balanced", max_iter=400, random_state=seed)
        model.fit(x_train_scaled, y_train)
        calibrator = LogisticConfidenceCalibrator(scaler, model)
        proba = calibrator.predict_proba(x_test)[:, 1] if len(x_test) else np.array([], dtype=np.float32)
    metrics = {
        "calibration_samples": int(len(x)),
        "calibration_positive_rate": float(np.mean(y)) if len(y) else 0.0,
        "calibration_brier": brier_score_loss(y_test, proba) if len(np.unique(y_test)) > 1 else 0.0,
        "calibration_auc": roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else 0.5,
    }
    table = {
        name: x[:, idx] for idx, name in enumerate(CALIBRATION_FEATURES)
    }
    table.update(
        {
            "true_gain": true_gain,
            "utility_error": pred[:, 0] - true_gain,
            "switch_success": y,
        }
    )
    return calibrator, metrics, table
