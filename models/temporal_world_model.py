import numpy as np
from sklearn.metrics import mean_absolute_error
from sklearn.neural_network import MLPRegressor

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except (ImportError, OSError):
    torch = None
    nn = object
    DataLoader = None
    TensorDataset = None


TARGET_NAMES = ["utility", "link_break", "delay_proxy", "pdr_proxy", "queue_proxy"]


class GraphWorldModel(nn.Module if torch is not None else object):
    """Tiny action-conditioned graph world model for the first sanity check."""

    def __init__(self, input_dim, hidden_dim=64, output_dim=1):
        self.backend = "torch_gru" if torch is not None else "sklearn_mlp_fallback"
        self.output_dim = output_dim
        if torch is None:
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.model = MLPRegressor(
                hidden_layer_sizes=(hidden_dim, hidden_dim),
                activation="relu",
                solver="adam",
                learning_rate_init=1e-3,
                max_iter=200,
                random_state=42,
            )
            return
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.temporal = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.reward_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        batch, steps, dim = x.shape
        z = self.encoder(x.reshape(batch * steps, dim)).reshape(batch, steps, -1)
        out, _ = self.temporal(z)
        pred = self.reward_head(out[:, -1])
        return pred.squeeze(-1) if self.output_dim == 1 else pred

    def fit_numpy(self, x, y, lr, epochs, seed):
        flat = x.reshape(x.shape[0], -1)
        self.model.learning_rate_init = lr
        self.model.max_iter = max(epochs * 12, 80)
        self.model.random_state = seed
        self.model.fit(flat, y)

    def predict_numpy(self, x):
        if torch is None:
            return self.model.predict(x.reshape(x.shape[0], -1))
        with torch.no_grad():
            return self(torch.from_numpy(x.astype(np.float32))).numpy()


class AttentionWorldModel(nn.Module if torch is not None else object):
    """Small temporal-attention world model for sequence-only routing features."""

    def __init__(self, input_dim, hidden_dim=64, output_dim=5, num_heads=4):
        if torch is None:
            raise RuntimeError("AttentionWorldModel requires torch.")
        super().__init__()
        self.backend = "torch_attention"
        self.output_dim = output_dim
        heads = max(1, min(int(num_heads), int(hidden_dim)))
        while hidden_dim % heads != 0 and heads > 1:
            heads -= 1
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=heads,
            dim_feedforward=hidden_dim * 2,
            dropout=0.0,
            batch_first=True,
            activation="relu",
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.reward_head = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        z = self.encoder(x)
        out = self.temporal(z)
        pred = self.reward_head(self.norm(out[:, -1]))
        return pred.squeeze(-1) if self.output_dim == 1 else pred

    def predict_numpy(self, x):
        with torch.no_grad():
            return self(torch.from_numpy(x.astype(np.float32))).numpy()


class GCNTemporalWorldModel(nn.Module if torch is not None else object):
    """Learn node/path representations from graph snapshots, then roll them through a GRU."""

    def __init__(self, action_dim, node_dim, hidden_dim=64, output_dim=5):
        if torch is None:
            raise RuntimeError("GCNTemporalWorldModel requires torch.")
        super().__init__()
        self.backend = "torch_edge_weighted_gcn_gru"
        self.output_dim = output_dim
        self.node_in = nn.Linear(node_dim, hidden_dim)
        self.gcn1 = nn.Linear(hidden_dim, hidden_dim)
        self.gcn2 = nn.Linear(hidden_dim, hidden_dim)
        self.action_in = nn.Sequential(
            nn.Linear(action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.temporal = nn.GRU(hidden_dim * 5, hidden_dim, batch_first=True)
        self.reward_head = nn.Linear(hidden_dim, output_dim)

    @staticmethod
    def _normalize_adj(adj):
        eye = torch.eye(adj.shape[-1], device=adj.device, dtype=adj.dtype).reshape(1, 1, adj.shape[-1], adj.shape[-1])
        adj_hat = adj + eye
        degree = adj_hat.sum(dim=-1).clamp_min(1.0)
        deg_inv_sqrt = degree.pow(-0.5)
        return deg_inv_sqrt.unsqueeze(-1) * adj_hat * deg_inv_sqrt.unsqueeze(-2)

    @staticmethod
    def _gather_nodes(z, anchors):
        idx = anchors.long().unsqueeze(-1).expand(*anchors.shape, z.shape[-1])
        return torch.gather(z, 2, idx)

    def forward(self, action_x, node_x, adj, path_mask, anchors):
        adj_norm = self._normalize_adj(adj)
        z = torch.relu(self.node_in(node_x))
        z = torch.relu(self.gcn1(torch.matmul(adj_norm, z)))
        z = torch.relu(self.gcn2(torch.matmul(adj_norm, z)))
        anchor_z = self._gather_nodes(z, anchors)
        src_z = anchor_z[:, :, 0, :]
        cand_z = anchor_z[:, :, 1, :]
        dst_z = anchor_z[:, :, 2, :]
        mask = path_mask.unsqueeze(-1)
        path_z = (z * mask).sum(dim=2) / mask.sum(dim=2).clamp_min(1.0)
        action_z = self.action_in(action_x)
        step_z = torch.cat([action_z, src_z, cand_z, dst_z, path_z], dim=-1)
        out, _ = self.temporal(step_z)
        return self.reward_head(out[:, -1])

    def predict_numpy(self, sample):
        with torch.no_grad():
            pred = self(
                torch.from_numpy(sample["x"].astype(np.float32)),
                torch.from_numpy(sample["node_x"].astype(np.float32)),
                torch.from_numpy(sample["adj"].astype(np.float32)),
                torch.from_numpy(sample["path_mask"].astype(np.float32)),
                torch.from_numpy(sample["anchors"].astype(np.int64)),
            )
            return pred.numpy()


def _ranking_loss(pred, y, group, margin, target_index=0):
    unique_groups = torch.unique(group)
    losses = []
    true_utility = y[:, target_index]
    pred_utility = pred[:, target_index]
    for gid in unique_groups:
        idx = torch.nonzero(group == gid, as_tuple=False).reshape(-1)
        if idx.numel() < 2:
            continue
        local_true = true_utility[idx]
        best_local = torch.argmax(local_true)
        best_idx = idx[best_local]
        other_idx = idx[idx != best_idx]
        if other_idx.numel() == 0:
            continue
        losses.append(torch.relu(margin - pred_utility[best_idx] + pred_utility[other_idx]).mean())
    if not losses:
        return pred_utility.sum() * 0.0
    return torch.stack(losses).mean()


def _ranking_top1_accuracy(pred, y, group, target_index=0):
    unique_groups = np.unique(group)
    hits = []
    pred_utility = pred[:, target_index]
    true_utility = y[:, target_index]
    for gid in unique_groups:
        idx = np.flatnonzero(group == gid)
        if len(idx) < 2:
            continue
        hits.append(idx[np.argmax(pred_utility[idx])] == idx[np.argmax(true_utility[idx])])
    return float(np.mean(hits)) if hits else 0.0


def train_world_model(
    samples,
    hidden_dim=64,
    lr=1e-3,
    epochs=20,
    seed=42,
    ranking_loss_weight=0.0,
    ranking_margin=0.05,
    ranking_target_index=0,
    temporal="gru",
):
    np.random.seed(seed)
    x = samples["x"].astype(np.float32)
    y = samples["y"].astype(np.float32)
    group = samples.get("group")
    group = np.asarray(group, dtype=np.int64) if group is not None else np.arange(len(x), dtype=np.int64)
    if y.ndim == 1:
        y = y.reshape(-1, 1)
    split = max(1, int(len(x) * 0.8))
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = y[:split], y[split:]
    use_graph_encoder = all(k in samples for k in ("node_x", "adj", "path_mask", "anchors"))
    if use_graph_encoder and torch is None:
        raise RuntimeError("Graph encoder world model requires torch; disable use_graph_encoder or fix torch.")
    if torch is not None:
        torch.manual_seed(seed)
        if hasattr(torch, "use_deterministic_algorithms"):
            torch.use_deterministic_algorithms(True, warn_only=True)
    temporal = str(temporal or "gru").lower()
    if use_graph_encoder:
        model = GCNTemporalWorldModel(
            x.shape[-1],
            samples["node_x"].shape[-1],
            hidden_dim=hidden_dim,
            output_dim=y.shape[1],
        )
    elif temporal in {"attention", "transformer"}:
        model = AttentionWorldModel(x.shape[-1], hidden_dim=hidden_dim, output_dim=y.shape[1])
    else:
        model = GraphWorldModel(x.shape[-1], hidden_dim=hidden_dim, output_dim=y.shape[1])

    if torch is None:
        model.fit_numpy(x_train, y_train, lr=lr, epochs=epochs, seed=seed)
        train_pred = model.predict_numpy(x_train)
        test_pred = model.predict_numpy(x_test) if len(x_test) else train_pred
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_fn = nn.MSELoss()
        generator = torch.Generator()
        generator.manual_seed(seed)
        group_train = group[:split]
        y_train_tensor = torch.from_numpy(y_train)
        group_train_tensor = torch.from_numpy(group_train)
        if use_graph_encoder:
            tensors = [
                torch.from_numpy(x_train),
                torch.from_numpy(samples["node_x"][:split].astype(np.float32)),
                torch.from_numpy(samples["adj"][:split].astype(np.float32)),
                torch.from_numpy(samples["path_mask"][:split].astype(np.float32)),
                torch.from_numpy(samples["anchors"][:split].astype(np.int64)),
                y_train_tensor,
            ]
            full_train_inputs = (
                tensors[0],
                tensors[1],
                tensors[2],
                tensors[3],
                tensors[4],
            )
        else:
            x_train_tensor = torch.from_numpy(x_train)
            tensors = [x_train_tensor, y_train_tensor]
            full_train_inputs = (x_train_tensor,)
        loader = DataLoader(TensorDataset(*tensors), batch_size=128, shuffle=True, generator=generator)
        for _epoch in range(epochs):
            model.train()
            for batch in loader:
                if use_graph_encoder:
                    xb, nb, ab, mb, ib, yb = batch
                    pred = model(xb, nb, ab, mb, ib)
                else:
                    xb, yb = batch
                    pred = model(xb)
                loss = loss_fn(pred, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if ranking_loss_weight > 0.0:
                model.train()
                pred = model(*full_train_inputs) if use_graph_encoder else model(x_train_tensor)
                rank_loss = _ranking_loss(
                    pred,
                    y_train_tensor,
                    group_train_tensor,
                    float(ranking_margin),
                    target_index=int(ranking_target_index),
                )
                opt.zero_grad()
                (float(ranking_loss_weight) * rank_loss).backward()
                opt.step()
        model.eval()
        if use_graph_encoder:
            train_pred = model.predict_numpy(
                {
                    "x": x_train,
                    "node_x": samples["node_x"][:split],
                    "adj": samples["adj"][:split],
                    "path_mask": samples["path_mask"][:split],
                    "anchors": samples["anchors"][:split],
                }
            )
            test_pred = (
                model.predict_numpy(
                    {
                        "x": x_test,
                        "node_x": samples["node_x"][split:],
                        "adj": samples["adj"][split:],
                        "path_mask": samples["path_mask"][split:],
                        "anchors": samples["anchors"][split:],
                    }
                )
                if len(x_test)
                else train_pred
            )
        else:
            train_pred = model.predict_numpy(x_train)
            test_pred = model.predict_numpy(x_test) if len(x_test) else train_pred

    naive_test = np.tile(np.mean(y_train, axis=0, keepdims=True), (len(y_test), 1)) if len(y_test) else np.array([])
    target_names = samples.get("target_names") or TARGET_NAMES[: y.shape[1]]
    group_test = group[split:]
    metrics = {
        "model": model.backend,
        "train_mae": mean_absolute_error(y_train, train_pred),
        "test_mae": mean_absolute_error(y_test, test_pred) if len(y_test) else 0.0,
        "test_rmse": float(np.sqrt(np.mean((y_test - test_pred) ** 2))) if len(y_test) else 0.0,
        "naive_test_mae": mean_absolute_error(y_test, naive_test) if len(y_test) else 0.0,
        "num_samples": len(x),
        "ranking_loss_weight": float(ranking_loss_weight),
        "ranking_margin": float(ranking_margin),
        "ranking_target_index": int(ranking_target_index),
        "ranking_top1_acc": _ranking_top1_accuracy(test_pred, y_test, group_test, int(ranking_target_index))
        if len(y_test)
        else 0.0,
    }
    for i, name in enumerate(target_names):
        metrics[f"{name}_test_mae"] = mean_absolute_error(y_test[:, i], test_pred[:, i]) if len(y_test) else 0.0
        metrics[f"{name}_naive_mae"] = mean_absolute_error(y_test[:, i], naive_test[:, i]) if len(y_test) else 0.0
    return model, metrics


def make_predict_fn(model, history_window, feature_dim):
    def predict(feature):
        feature = np.asarray(feature, dtype=np.float32)
        if feature.shape[0] != feature_dim:
            raise ValueError(f"Expected feature_dim={feature_dim}, got {feature.shape[0]}")
        x = np.repeat(feature.reshape(1, 1, feature_dim), history_window, axis=1)
        pred = model.predict_numpy(x)[0]
        return pred.astype(float) if hasattr(pred, "astype") else float(pred)

    return predict


def make_sequence_predict_fn(model, history_window, feature_dim):
    def predict_sequence(sequence):
        sequence = np.asarray(sequence, dtype=np.float32)
        if sequence.ndim != 2 or sequence.shape[1] != feature_dim:
            raise ValueError(f"Expected sequence shape (*, {feature_dim}), got {sequence.shape}")
        if len(sequence) >= history_window:
            x = sequence[-history_window:]
        else:
            pad = np.repeat(sequence[:1], history_window - len(sequence), axis=0)
            x = np.vstack([pad, sequence])
        pred = model.predict_numpy(x.reshape(1, history_window, feature_dim))[0]
        return pred.astype(float) if hasattr(pred, "astype") else float(pred)

    return predict_sequence


def make_graph_sequence_predict_fn(model, history_window, feature_dim):
    def predict_sequence(sequence):
        if len(sequence) >= history_window:
            window = sequence[-history_window:]
        else:
            pad = [sequence[0]] * (history_window - len(sequence))
            window = pad + list(sequence)
        action = np.stack([item["action"] for item in window], axis=0)
        if action.shape[1] != feature_dim:
            raise ValueError(f"Expected feature_dim={feature_dim}, got {action.shape[1]}")
        sample = {
            "x": action.reshape(1, history_window, feature_dim),
            "node_x": np.stack([item["node_x"] for item in window], axis=0).reshape(
                1, history_window, window[0]["node_x"].shape[0], window[0]["node_x"].shape[1]
            ),
            "adj": np.stack([item["adj"] for item in window], axis=0).reshape(
                1, history_window, window[0]["adj"].shape[0], window[0]["adj"].shape[1]
            ),
            "path_mask": np.stack([item["path_mask"] for item in window], axis=0).reshape(
                1, history_window, window[0]["path_mask"].shape[0]
            ),
            "anchors": np.stack([item["anchors"] for item in window], axis=0).reshape(1, history_window, 3),
        }
        pred = model.predict_numpy(sample)[0]
        return pred.astype(float)

    return predict_sequence
