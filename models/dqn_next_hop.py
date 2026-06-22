import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DQN_SWITCH_COLUMNS = [
    "q_gain",
    "chosen_q",
    "current_q",
    "chosen_lifetime",
    "current_lifetime",
    "lifetime_gain",
    "chosen_hops",
    "current_hops",
    "hop_delta",
]


def _target_index(samples, preferred_target="utility"):
    names = list(samples.get("target_names", []))
    if preferred_target in names:
        return names.index(preferred_target)
    if "switch_gain" in names:
        return names.index("switch_gain")
    return 0


def train_mlp_value_regressor(samples, hidden_dim=128, lr=1e-3, epochs=80, seed=42, target="utility"):
    """Train a supervised single-frame MLP from rollout utility labels.

    This is not DQN: it has no Bellman target, temporal-difference update, or
    replay-buffer interaction. The legacy module and route IDs are retained so
    historical result files remain readable.
    """
    x = np.asarray(samples["x"], dtype=np.float32)
    if x.ndim == 3:
        x = x[:, -1, :]
    y_all = np.asarray(samples["y"], dtype=np.float32)
    if y_all.ndim == 1:
        y_all = y_all.reshape(-1, 1)
    target_idx = _target_index(samples, target)
    y = y_all[:, target_idx]
    split = max(1, int(len(x) * 0.8))
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]
    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=(int(hidden_dim), int(hidden_dim)),
                    activation="relu",
                    solver="adam",
                    learning_rate_init=float(lr),
                    max_iter=max(int(epochs), 40),
                    random_state=int(seed),
                    early_stopping=True,
                    n_iter_no_change=10,
                    validation_fraction=0.15,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test) if len(x_test) else train_pred
    metrics = {
        "backend": "sklearn_mlp_value_regressor",
        "target": list(samples.get("target_names", []))[target_idx] if samples.get("target_names") else str(target),
        "train_mae": float(mean_absolute_error(y_train, train_pred)),
        "test_mae": float(mean_absolute_error(y_test, test_pred)) if len(x_test) else 0.0,
        "num_samples": int(len(x)),
        "input_dim": int(x.shape[-1]),
    }
    return model, metrics


# Backward-compatible name used by historical scripts and result IDs.
train_dqn_q_regressor = train_mlp_value_regressor


def predict_q(model, feature):
    feature = np.asarray(feature, dtype=np.float32).reshape(1, -1)
    return float(model.predict(feature)[0])


def dqn_switch_features(rows):
    if hasattr(rows, "to_dict"):
        rows = rows.to_dict("records")
    values = []
    for row in rows:
        values.append([float(row.get(name, 0.0)) for name in DQN_SWITCH_COLUMNS])
    return np.asarray(values, dtype=np.float32)


def fit_dqn_switch_classifier(rows, seed=42):
    if hasattr(rows, "copy"):
        rows = rows.copy()
        rows = rows[rows["future_utility_gain"].notna()]
        records = rows.to_dict("records")
    else:
        records = [row for row in rows if not np.isnan(float(row.get("future_utility_gain", np.nan)))]
    x = dqn_switch_features(records)
    y = np.asarray([float(row.get("future_utility_gain", 0.0)) > 0.0 for row in records], dtype=np.int64)
    if len(x) == 0 or len(np.unique(y)) < 2:
        raise RuntimeError("Need both successful and failed DQN switch rows to train the classifier.")
    split = max(1, int(len(x) * 0.8))
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]
    clf = Pipeline(
        [
            ("scale", StandardScaler()),
            ("logreg", LogisticRegression(max_iter=1000, random_state=int(seed), class_weight="balanced")),
        ]
    )
    clf.fit(x_train, y_train)
    proba = clf.predict_proba(x_test)[:, 1] if len(x_test) else clf.predict_proba(x_train)[:, 1]
    y_eval = y_test if len(x_test) else y_train
    metrics = {
        "dqn_switch_samples": int(len(x)),
        "dqn_switch_positive_rate": float(np.mean(y)),
        "dqn_switch_brier": float(brier_score_loss(y_eval, proba)) if len(np.unique(y_eval)) > 1 else 0.0,
        "dqn_switch_auc": float(roc_auc_score(y_eval, proba)) if len(np.unique(y_eval)) > 1 else 0.5,
    }
    table = {
        "future_utility_gain": np.asarray([float(row.get("future_utility_gain", 0.0)) for row in records]),
        "dqn_switch_success": y,
        "dqn_switch_prob": clf.predict_proba(x)[:, 1],
    }
    return clf, metrics, table
