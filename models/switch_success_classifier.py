import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


class SwitchSuccessClassifier:
    def __init__(self, scaler, model):
        self.scaler = scaler
        self.model = model

    def predict_proba(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return self.model.predict_proba(self.scaler.transform(x))


class ConstantSwitchSuccessClassifier:
    def __init__(self, probability):
        self.probability = float(probability)

    def predict_proba(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        p = np.full(x.shape[0], self.probability, dtype=np.float32)
        return np.column_stack([1.0 - p, p])


PREEMPTIVE_DECISION_COLUMNS = [
    "preemptive_score_gain",
    "chosen_score",
    "pre_fallback_score",
    "chosen_utility",
    "current_utility",
    "chosen_pdr_pred",
    "current_pdr_pred",
    "chosen_break_pred",
    "current_break_pred",
    "chosen_uncertainty",
    "current_uncertainty",
    "chosen_calibrated_confidence",
    "current_calibrated_confidence",
    "chosen_switch_gain_pred",
    "current_switch_gain_pred",
    "switch_success_prob",
    "pairwise_switch_success_prob",
    "score_delta",
    "utility_delta",
    "pdr_delta",
    "break_delta",
    "uncertainty_delta",
    "confidence_delta",
    "switch_gain_delta",
]


def switch_success_features(pred, action):
    pred = np.asarray(pred, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    if pred.ndim == 1:
        pred = pred.reshape(1, -1)
    if action.ndim == 1:
        action = action.reshape(1, -1)
    uncertainty = pred[:, -1:].astype(np.float32) if pred.shape[1] > 6 else np.zeros((len(pred), 1), dtype=np.float32)
    return np.concatenate([pred, uncertainty, np.abs(pred[:, :1]), action], axis=1).astype(np.float32)


def pairwise_switch_features(candidate_pred, candidate_action, anchor_pred, anchor_action):
    candidate_pred = np.asarray(candidate_pred, dtype=np.float32)
    candidate_action = np.asarray(candidate_action, dtype=np.float32)
    anchor_pred = np.asarray(anchor_pred, dtype=np.float32)
    anchor_action = np.asarray(anchor_action, dtype=np.float32)
    if candidate_pred.ndim == 1:
        candidate_pred = candidate_pred.reshape(1, -1)
    if candidate_action.ndim == 1:
        candidate_action = candidate_action.reshape(1, -1)
    if anchor_pred.ndim == 1:
        anchor_pred = anchor_pred.reshape(1, -1)
    if anchor_action.ndim == 1:
        anchor_action = anchor_action.reshape(1, -1)
    pred_delta = candidate_pred - anchor_pred
    action_delta = candidate_action - anchor_action
    return np.concatenate(
        [
            candidate_pred,
            anchor_pred,
            pred_delta,
            np.abs(pred_delta),
            candidate_action,
            anchor_action,
            action_delta,
            np.abs(action_delta),
        ],
        axis=1,
    ).astype(np.float32)


def fit_switch_success_classifier(pred, action, true_gain, seed=42):
    x = switch_success_features(pred, action)
    true_gain = np.asarray(true_gain, dtype=np.float32).reshape(-1)
    y = (true_gain > 0.0).astype(np.int32)
    split = max(1, int(len(x) * 0.8))
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]
    if len(np.unique(y_train)) < 2:
        clf = ConstantSwitchSuccessClassifier(float(np.mean(y_train)) if len(y_train) else 0.0)
        proba = clf.predict_proba(x_test)[:, 1] if len(x_test) else np.array([], dtype=np.float32)
    else:
        scaler = StandardScaler()
        model = GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.035,
            max_depth=2,
            subsample=0.85,
            random_state=seed,
        )
        x_train_scaled = scaler.fit_transform(x_train)
        model.fit(x_train_scaled, y_train)
        clf = SwitchSuccessClassifier(scaler, model)
        proba = clf.predict_proba(x_test)[:, 1] if len(x_test) else np.array([], dtype=np.float32)
    metrics = {
        "switch_success_samples": int(len(x)),
        "switch_success_positive_rate": float(np.mean(y)) if len(y) else 0.0,
        "switch_success_brier": brier_score_loss(y_test, proba) if len(np.unique(y_test)) > 1 else 0.0,
        "switch_success_auc": roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else 0.5,
    }
    table = {
        "true_gain": true_gain,
        "switch_success": y,
        "switch_success_prob": clf.predict_proba(x)[:, 1],
    }
    return clf, metrics, table


def fit_pairwise_switch_success_classifier(pred, action, group, true_gain, anchor_action=None, is_best_anchor=None, seed=42):
    pred = np.asarray(pred, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    group = np.asarray(group, dtype=np.int64).reshape(-1)
    true_gain = np.asarray(true_gain, dtype=np.float32).reshape(-1)
    if anchor_action is None:
        anchor_action = np.zeros_like(action)
    else:
        anchor_action = np.asarray(anchor_action, dtype=np.float32)
    if is_best_anchor is None:
        is_best_anchor = np.zeros(len(group), dtype=np.int64)
    else:
        is_best_anchor = np.asarray(is_best_anchor, dtype=np.int64).reshape(-1)

    anchor_pred = np.zeros_like(pred)
    group_to_anchor = {}
    for gid in np.unique(group):
        idx = np.flatnonzero(group == gid)
        anchor_idx = idx[is_best_anchor[idx] > 0]
        if len(anchor_idx) == 0:
            anchor_idx = idx[np.argmin(np.abs(true_gain[idx])) : np.argmin(np.abs(true_gain[idx])) + 1]
        group_to_anchor[int(gid)] = int(anchor_idx[0])
    for i, gid in enumerate(group):
        anchor_pred[i] = pred[group_to_anchor[int(gid)]]

    x = pairwise_switch_features(pred, action, anchor_pred, anchor_action)
    y = (true_gain > 0.0).astype(np.int32)
    split = max(1, int(len(x) * 0.8))
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]
    if len(np.unique(y_train)) < 2:
        clf = ConstantSwitchSuccessClassifier(float(np.mean(y_train)) if len(y_train) else 0.0)
        proba = clf.predict_proba(x_test)[:, 1] if len(x_test) else np.array([], dtype=np.float32)
    else:
        scaler = StandardScaler()
        model = GradientBoostingClassifier(
            n_estimators=160,
            learning_rate=0.03,
            max_depth=2,
            subsample=0.85,
            random_state=seed,
        )
        x_train_scaled = scaler.fit_transform(x_train)
        model.fit(x_train_scaled, y_train)
        clf = SwitchSuccessClassifier(scaler, model)
        proba = clf.predict_proba(x_test)[:, 1] if len(x_test) else np.array([], dtype=np.float32)
    metrics = {
        "pairwise_switch_success_samples": int(len(x)),
        "pairwise_switch_success_positive_rate": float(np.mean(y)) if len(y) else 0.0,
        "pairwise_switch_success_brier": brier_score_loss(y_test, proba) if len(np.unique(y_test)) > 1 else 0.0,
        "pairwise_switch_success_auc": roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else 0.5,
    }
    table = {
        "true_gain": true_gain,
        "pairwise_switch_success": y,
        "pairwise_switch_success_prob": clf.predict_proba(x)[:, 1],
        "is_best_anchor": is_best_anchor,
    }
    return clf, metrics, table


def preemptive_decision_features(rows):
    if hasattr(rows, "loc"):
        values = rows.reindex(columns=PREEMPTIVE_DECISION_COLUMNS, fill_value=0.0).to_numpy(dtype=np.float32)
    else:
        values = np.asarray(
            [[float(row.get(col, 0.0) if row.get(col, 0.0) == row.get(col, 0.0) else 0.0) for col in PREEMPTIVE_DECISION_COLUMNS] for row in rows],
            dtype=np.float32,
        )
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def fit_preemptive_decision_classifier(rows, true_gain=None, seed=42):
    x = preemptive_decision_features(rows)
    if true_gain is None:
        true_gain = rows["future_utility_gain"].to_numpy(dtype=np.float32)
    true_gain = np.asarray(true_gain, dtype=np.float32).reshape(-1)
    valid = np.isfinite(true_gain)
    x = x[valid]
    true_gain = true_gain[valid]
    y = (true_gain > 0.0).astype(np.int32)
    split = max(1, int(len(x) * 0.8))
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]
    if len(np.unique(y_train)) < 2:
        clf = ConstantSwitchSuccessClassifier(float(np.mean(y_train)) if len(y_train) else 0.0)
        proba = clf.predict_proba(x_test)[:, 1] if len(x_test) else np.array([], dtype=np.float32)
    else:
        scaler = StandardScaler()
        model = GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.03,
            max_depth=2,
            subsample=0.85,
            random_state=seed,
        )
        model.fit(scaler.fit_transform(x_train), y_train)
        clf = SwitchSuccessClassifier(scaler, model)
        proba = clf.predict_proba(x_test)[:, 1] if len(x_test) else np.array([], dtype=np.float32)
    metrics = {
        "preemptive_decision_samples": int(len(x)),
        "preemptive_decision_positive_rate": float(np.mean(y)) if len(y) else 0.0,
        "preemptive_decision_brier": brier_score_loss(y_test, proba) if len(np.unique(y_test)) > 1 else 0.0,
        "preemptive_decision_auc": roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else 0.5,
    }
    table = {
        "future_utility_gain": true_gain,
        "preemptive_decision_success": y,
        "preemptive_decision_prob": clf.predict_proba(x)[:, 1] if len(x) else np.array([], dtype=np.float32),
    }
    return clf, metrics, table
