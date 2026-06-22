from copy import deepcopy

import networkx as nx
import numpy as np

from routing.baselines import candidate_paths, link_lifetime_next_hop, shortest_path_next_hop
from simulator.channel import link_lifetime_seconds
from simulator.routing_env import RoutingEnv, evaluate_candidate_rollout


def _node_features(state, dst):
    positions = state["positions"]
    velocities = state["velocities"]
    queues = state["queues"]
    adj = state["adj"]
    link_pdr = state.get("link_pdr")
    link_delay = state.get("link_delay")
    link_contention = state.get("link_contention")
    diag = max((state["width"] * state["width"] + state["height"] * state["height"]) ** 0.5, 1e-6)
    dst_pos = positions[dst]
    degree = adj.sum(axis=1) / max(adj.shape[0] - 1, 1)
    dist_to_dst = np.linalg.norm(positions - dst_pos, axis=1) / diag
    speed = np.linalg.norm(velocities, axis=1) / 40.0
    if link_pdr is not None:
        active = adj > 0
        active_count = active.sum(axis=1).clip(min=1)
        mean_link_pdr = (link_pdr * active).sum(axis=1) / active_count
        mean_link_delay = ((link_delay if link_delay is not None else 0.0) * active).sum(axis=1) / active_count
        mean_contention = ((link_contention if link_contention is not None else 0.0) * active).sum(axis=1) / active_count
    else:
        mean_link_pdr = degree
        mean_link_delay = np.zeros_like(degree, dtype=np.float32)
        mean_contention = np.zeros_like(degree, dtype=np.float32)
    return np.column_stack(
        [
            positions[:, 0] / max(state["width"], 1e-6),
            positions[:, 1] / max(state["height"], 1e-6),
            velocities[:, 0] / 40.0,
            velocities[:, 1] / 40.0,
            queues / 10.0,
            degree,
            dist_to_dst,
            speed,
            mean_link_pdr,
            mean_link_delay / 0.20,
            mean_contention,
        ]
    ).astype(np.float32)


def _mean_or_zero(values, width):
    if len(values) == 0:
        return np.zeros(width, dtype=np.float32)
    return np.mean(values, axis=0).astype(np.float32)


def _graphsage_candidate_features(state, src, dst, path):
    adj = state["adj"]
    node_feat = _node_features(state, dst)
    width = node_feat.shape[1]
    src_nb = _mean_or_zero(node_feat[np.flatnonzero(adj[src] > 0)], width)
    cand = int(path[1])
    cand_nb = _mean_or_zero(node_feat[np.flatnonzero(adj[cand] > 0)], width)
    dst_nb = _mean_or_zero(node_feat[np.flatnonzero(adj[dst] > 0)], width)
    path_nodes = np.array([int(n) for n in path], dtype=int)
    path_feat = _mean_or_zero(node_feat[path_nodes], width)
    path_nb_ids = set()
    for n in path_nodes:
        path_nb_ids.update(int(nb) for nb in np.flatnonzero(adj[n] > 0))
    path_nb = _mean_or_zero(node_feat[list(path_nb_ids)] if path_nb_ids else [], width)

    graph = nx.from_numpy_array(adj)
    try:
        betweenness = nx.betweenness_centrality(graph, normalized=True)
        src_bc = float(betweenness.get(src, 0.0))
        cand_bc = float(betweenness.get(cand, 0.0))
        dst_bc = float(betweenness.get(dst, 0.0))
    except Exception:
        src_bc = cand_bc = dst_bc = 0.0
    clustering = nx.clustering(graph) if graph.number_of_edges() else {}
    centrality_features = np.array(
        [
            src_bc,
            cand_bc,
            dst_bc,
            float(clustering.get(src, 0.0)),
            float(clustering.get(cand, 0.0)),
            float(clustering.get(dst, 0.0)),
        ],
        dtype=np.float32,
    )
    return np.concatenate(
        [
            node_feat[src],
            src_nb,
            node_feat[cand],
            cand_nb,
            node_feat[dst],
            dst_nb,
            path_feat,
            path_nb,
            centrality_features,
        ]
    ).astype(np.float32)


def candidate_graph_feature(state, src, dst, candidate):
    path = candidate if isinstance(candidate, (list, tuple, np.ndarray)) else None
    candidate = int(path[1]) if path is not None and len(path) > 1 else int(candidate)
    if path is None:
        path = [int(src), candidate]
    path = [int(n) for n in path]
    node_x = _node_features(state, dst)
    adj = state["adj"].astype(np.float32)
    if state.get("link_pdr") is not None:
        delay_penalty = np.ones_like(adj, dtype=np.float32)
        if state.get("link_delay") is not None:
            delay_penalty = 1.0 / (1.0 + np.asarray(state["link_delay"], dtype=np.float32) / 0.05)
        adj = adj * np.asarray(state["link_pdr"], dtype=np.float32) * delay_penalty
    path_mask = np.zeros(adj.shape[0], dtype=np.float32)
    for node in path:
        if 0 <= int(node) < len(path_mask):
            path_mask[int(node)] = 1.0
    anchors = np.array([int(src), candidate, int(dst)], dtype=np.int64)
    return {
        "action": candidate_feature(state, src, dst, path),
        "node_x": node_x,
        "adj": adj,
        "path_mask": path_mask,
        "anchors": anchors,
    }


def candidate_feature(state, src, dst, candidate):
    path = candidate if isinstance(candidate, (list, tuple, np.ndarray)) else None
    candidate = int(path[1]) if path is not None and len(path) > 1 else int(candidate)
    positions = state["positions"]
    velocities = state["velocities"]
    queues = state["queues"]
    adj = state["adj"]
    width = state["width"]
    height = state["height"]
    diag = (width * width + height * height) ** 0.5
    src_pos = positions[src]
    cand_pos = positions[candidate]
    dst_pos = positions[dst]
    src_to_cand = np.linalg.norm(src_pos - cand_pos) / max(state["radius"], 1e-6)
    cand_to_dst = np.linalg.norm(cand_pos - dst_pos) / max(diag, 1e-6)
    src_to_dst = np.linalg.norm(src_pos - dst_pos) / max(diag, 1e-6)
    rel_speed = np.linalg.norm(velocities[candidate] - velocities[src]) / 40.0
    density = adj.sum() / max(adj.shape[0] * (adj.shape[0] - 1), 1)
    cand_degree = adj[candidate].sum() / max(adj.shape[0] - 1, 1)
    if path is None:
        graph = nx.from_numpy_array(adj)
        try:
            path = nx.shortest_path(graph, src, dst)
        except nx.NetworkXNoPath:
            path = [src, candidate]
    path = [int(n) for n in path]
    full_path = list(path)
    hop_ratio = max(len(path) - 1, 1) / max(adj.shape[0], 1)
    edge_lives = []
    edge_dist_ratios = []
    edge_pdrs = []
    edge_delays = []
    edge_contention = []
    path_queue = []
    link_pdr = state.get("link_pdr")
    link_delay = state.get("link_delay")
    link_contention = state.get("link_contention")
    for a, b in zip(path[:-1], path[1:]):
        edge_lives.append(link_lifetime_seconds(positions[a], velocities[a], positions[b], velocities[b], state["radius"]))
        edge_dist_ratios.append(np.linalg.norm(positions[a] - positions[b]) / max(state["radius"], 1e-6))
        if link_pdr is not None:
            edge_pdrs.append(float(link_pdr[a, b]))
        if link_delay is not None:
            edge_delays.append(float(link_delay[a, b]))
        if link_contention is not None:
            edge_contention.append(float(link_contention[a, b]))
        path_queue.append(float(queues[a]))
    bottleneck_life = min(edge_lives) if edge_lives else 0.0
    mean_life = float(np.mean(edge_lives)) if edge_lives else 0.0
    mean_edge_dist = float(np.mean(edge_dist_ratios)) if edge_dist_ratios else src_to_cand
    max_edge_dist = max(edge_dist_ratios) if edge_dist_ratios else src_to_cand
    mean_path_queue = float(np.mean(path_queue)) / 10.0 if path_queue else 0.0
    min_edge_pdr = min(edge_pdrs) if edge_pdrs else max(0.0, 1.0 - state.get("random_loss_prob", 0.0) - 0.18 * max_edge_dist * max_edge_dist)
    mean_edge_pdr = float(np.mean(edge_pdrs)) if edge_pdrs else min_edge_pdr
    mean_mac_delay = float(np.mean(edge_delays)) / 0.20 if edge_delays else 0.0
    max_mac_delay = max(edge_delays) / 0.20 if edge_delays else 0.0
    mean_contention = float(np.mean(edge_contention)) if edge_contention else 0.0
    base_features = [
        src_to_cand,
        cand_to_dst,
        src_to_dst,
        rel_speed,
        queues[src] / 10.0,
        queues[candidate] / 10.0,
        density,
        cand_degree,
        hop_ratio,
        min(bottleneck_life / 30.0, 1.0),
        min(mean_life / 30.0, 1.0),
        mean_edge_dist,
        max_edge_dist,
        mean_path_queue,
        min_edge_pdr,
        mean_edge_pdr,
        mean_mac_delay,
        max_mac_delay,
        mean_contention,
    ]
    feature_mode = state.get("feature_mode", "simple")
    if feature_mode not in {"graph", "graphsage"}:
        return np.array(base_features, dtype=np.float32)

    graph = nx.from_numpy_array(adj)
    if nx.has_path(graph, candidate, dst):
        suffix_path = nx.shortest_path(graph, candidate, dst)
        path_lifetimes = [
            link_lifetime_seconds(positions[a], velocities[a], positions[b], velocities[b], state["radius"])
            for a, b in zip(suffix_path[:-1], suffix_path[1:])
        ]
        bottleneck_life = min(path_lifetimes) if path_lifetimes else 30.0
        reachable = 1.0
    else:
        hop_ratio = 1.0
        bottleneck_life = 0.0
        reachable = 0.0
    nb_reachable = 0
    nb_progress = []
    dst_dist = max(np.linalg.norm(src_pos - dst_pos), 1e-6)
    for nb in np.flatnonzero(adj[candidate] > 0):
        nb_reachable += int(nx.has_path(graph, int(nb), dst))
        nb_progress.append((dst_dist - np.linalg.norm(positions[int(nb)] - dst_pos)) / max(diag, 1e-6))
    neighbor_reachability = nb_reachable / max(adj[candidate].sum(), 1.0)
    best_neighbor_progress = max(nb_progress) if nb_progress else 0.0
    direct_life = link_lifetime_seconds(src_pos, velocities[src], cand_pos, velocities[candidate], state["radius"])
    graph_features = base_features + [
        reachable,
        min(direct_life / 30.0, 1.0),
        min(bottleneck_life / 30.0, 1.0),
        neighbor_reachability,
        best_neighbor_progress,
    ]
    if feature_mode == "graph":
        return np.array(graph_features, dtype=np.float32)
    return np.concatenate(
        [
            np.array(graph_features, dtype=np.float32),
            _graphsage_candidate_features(state, src, dst, full_path if len(full_path) > 1 else [src, candidate]),
        ]
    ).astype(np.float32)


def _path_from_next_hop(state, src, dst, next_hop):
    if next_hop is None:
        return None
    graph = nx.from_numpy_array(state["adj"])
    try:
        suffix = nx.shortest_path(graph, int(next_hop), dst)
    except nx.NetworkXNoPath:
        return [int(src), int(next_hop)]
    return [int(src)] + [int(n) for n in suffix]


def _best_anchor_rollout(states, time_index, horizon, src, dst, queues):
    state = states[time_index]
    anchor_paths = []
    for next_hop in (shortest_path_next_hop(state, src, dst), link_lifetime_next_hop(state, src, dst)):
        path = _path_from_next_hop(state, src, dst, next_hop)
        if path is not None and path not in anchor_paths:
            anchor_paths.append(path)
    if not anchor_paths:
        return {
            "utility": -2.0,
            "pdr": 0.0,
            "delay": 1.0,
            "break_prob": 1.0,
            "queue": 0.0,
            "repair_loss": 1.0,
            "path": None,
            "next_hop": -1,
        }
    rollouts = []
    for path in anchor_paths:
        rollout = evaluate_candidate_rollout(states, time_index, horizon, src, dst, path, queues)
        rollout["path"] = path
        rollout["next_hop"] = int(path[1]) if len(path) > 1 else -1
        rollouts.append(rollout)
    return max(rollouts, key=lambda item: item["utility"])


def generate_world_model_samples(config, seeds, history_window=5):
    x_rows = []
    action_rows = []
    node_rows = []
    adj_rows = []
    path_mask_rows = []
    anchor_rows = []
    y_rows = []
    group_rows = []
    anchor_rows_meta = []
    anchor_action_rows = []
    is_best_anchor_rows = []
    switch_gain_rows = []
    horizon = int(config["routing"].get("prediction_horizon", 1))
    max_candidates = int(config["routing"].get("max_candidate_next_hops", 5))
    use_graph_encoder = bool(config.get("world_model", {}).get("use_graph_encoder", False))
    target_mode = str(config.get("world_model", {}).get("target_mode", "absolute_utility"))
    training_state_mode = str(config.get("world_model", {}).get("training_state_mode", "traffic_replay"))
    for seed in seeds:
        total_steps = int(config["simulation_time"]) + horizon
        states = []
        if training_state_mode == "traffic_replay":
            collection_config = deepcopy(config)
            collection_config["simulation_time"] = total_steps
            env = RoutingEnv(collection_config, seed)
            env.run("shortest_path", state_collector=states)
        elif training_state_mode == "mobility_only_legacy":
            env = RoutingEnv(config, seed)
            for _t in range(total_steps + 1):
                states.append(env.state())
                env.step_mobility_only()
        else:
            raise ValueError(
                "world_model.training_state_mode must be 'traffic_replay' or 'mobility_only_legacy', "
                f"got {training_state_mode!r}"
            )

        history_by_action = {}
        for _t in range(int(config["simulation_time"])):
            state = states[_t]
            flow = env.flows[_t % len(env.flows)]
            old_state = state
            paths = candidate_paths(old_state, flow.source, flow.destination, max_candidates)
            group_id = len(group_rows)
            anchor_rollout = _best_anchor_rollout(
                states,
                _t,
                horizon,
                flow.source,
                flow.destination,
                old_state["queues"],
            )
            anchor_path = anchor_rollout.get("path")
            anchor_action = None
            if anchor_path is not None and len(anchor_path) > 1:
                anchor_action = candidate_feature(old_state, flow.source, flow.destination, anchor_path)
            for path in paths:
                if len(path) < 2:
                    continue
                feat = (
                    candidate_graph_feature(old_state, flow.source, flow.destination, path)
                    if use_graph_encoder
                    else candidate_feature(old_state, flow.source, flow.destination, path)
                )
                key = (flow.source, flow.destination, int(path[1]))
                hist = history_by_action.setdefault(key, [])
                hist.append(feat)
                if len(hist) >= history_window:
                    rollout = evaluate_candidate_rollout(
                        states,
                        _t,
                        horizon,
                        flow.source,
                        flow.destination,
                        path,
                        old_state["queues"],
                    )
                    switch_gain = (
                        1.00 * (rollout["pdr"] - anchor_rollout["pdr"])
                        - 0.45 * (rollout["break_prob"] - anchor_rollout["break_prob"])
                        - 0.25 * (rollout["delay"] - anchor_rollout["delay"])
                        - 0.25 * (rollout["repair_loss"] - anchor_rollout["repair_loss"])
                        - 0.08 * (rollout["queue"] - anchor_rollout["queue"])
                    )
                    if target_mode == "hybrid_switch_gain":
                        target_row = [
                            rollout["utility"],
                            switch_gain,
                            rollout["break_prob"],
                            rollout["delay"],
                            rollout["pdr"],
                            rollout["queue"],
                        ]
                    else:
                        target_utility = switch_gain if target_mode == "switch_gain" else rollout["utility"]
                        target_row = [
                            target_utility,
                            rollout["break_prob"],
                            rollout["delay"],
                            rollout["pdr"],
                            rollout["queue"],
                        ]
                    y_rows.append(target_row)
                    if use_graph_encoder:
                        window = hist[-history_window:]
                        action_rows.append(np.stack([item["action"] for item in window], axis=0))
                        node_rows.append(np.stack([item["node_x"] for item in window], axis=0))
                        adj_rows.append(np.stack([item["adj"] for item in window], axis=0))
                        path_mask_rows.append(np.stack([item["path_mask"] for item in window], axis=0))
                        anchor_rows.append(np.stack([item["anchors"] for item in window], axis=0))
                    else:
                        x_rows.append(np.stack(hist[-history_window:], axis=0))
                    group_rows.append(group_id)
                    anchor_rows_meta.append(
                        [
                            anchor_rollout["utility"],
                            anchor_rollout["break_prob"],
                            anchor_rollout["delay"],
                            anchor_rollout["pdr"],
                            anchor_rollout["queue"],
                            anchor_rollout["repair_loss"],
                        ]
                    )
                    if anchor_action is None:
                        anchor_action_rows.append(np.zeros_like(feat["action"] if use_graph_encoder else feat))
                    else:
                        anchor_action_rows.append(anchor_action)
                    is_best_anchor_rows.append(int(anchor_rollout.get("next_hop", -1) == int(path[1])))
                    switch_gain_rows.append(switch_gain)
    if not x_rows and not action_rows:
        raise RuntimeError("No world-model samples were generated; increase radius or nodes.")
    samples = {
        "y": np.asarray(y_rows, dtype=np.float32),
        "group": np.asarray(group_rows, dtype=np.int64),
        "anchor_y": np.asarray(anchor_rows_meta, dtype=np.float32),
        "anchor_x": np.asarray(anchor_action_rows, dtype=np.float32),
        "is_best_anchor": np.asarray(is_best_anchor_rows, dtype=np.int64),
        "switch_gain": np.asarray(switch_gain_rows, dtype=np.float32),
        "target_names": (
            ["utility", "switch_gain", "link_break", "delay_proxy", "pdr_proxy", "queue_proxy"]
            if target_mode == "hybrid_switch_gain"
            else ["switch_gain" if target_mode == "switch_gain" else "utility", "link_break", "delay_proxy", "pdr_proxy", "queue_proxy"]
        ),
    }
    if use_graph_encoder:
        samples.update(
            {
                "x": np.stack(action_rows, axis=0),
                "node_x": np.stack(node_rows, axis=0),
                "adj": np.stack(adj_rows, axis=0),
                "path_mask": np.stack(path_mask_rows, axis=0),
                "anchors": np.stack(anchor_rows, axis=0),
            }
        )
    else:
        samples["x"] = np.stack(x_rows, axis=0)
    return samples
