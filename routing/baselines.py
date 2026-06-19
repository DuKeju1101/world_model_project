import heapq
import math

import networkx as nx
import numpy as np

from models.confidence_calibrator import calibration_features
from models.dqn_next_hop import predict_q
from models.switch_success_classifier import pairwise_switch_features, switch_success_features
from simulator.channel import link_lifetime_seconds


def _neighbors(adj, node):
    return np.flatnonzero(adj[node] > 0).tolist()


def candidate_paths(state, src, dst, max_paths=5):
    graph = nx.from_numpy_array(state["adj"])
    paths = []
    try:
        for path in nx.shortest_simple_paths(graph, src, dst):
            if len(path) > 1:
                paths.append([int(n) for n in path])
            if len(paths) >= max_paths:
                break
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        pass
    lifetime_next = link_lifetime_next_hop(state, src, dst)
    if lifetime_next is not None:
        try:
            suffix = nx.shortest_path(graph, lifetime_next, dst)
            lifetime_path = [src] + [int(n) for n in suffix]
            if lifetime_path not in paths:
                paths.append(lifetime_path)
        except nx.NetworkXNoPath:
            pass
    return paths[:max_paths]


def shortest_path_next_hop(state, src, dst):
    graph = nx.from_numpy_array(state["adj"])
    try:
        path = nx.shortest_path(graph, src, dst)
    except nx.NetworkXNoPath:
        return None
    return path[1] if len(path) > 1 else dst


def gpsr_next_hop(state, src, dst):
    neighbors = _neighbors(state["adj"], src)
    if not neighbors:
        return None
    positions = state["positions"]
    dst_pos = positions[dst]
    current_dist = float(np.linalg.norm(positions[src] - dst_pos))
    ranked = sorted(neighbors, key=lambda n: float(np.linalg.norm(positions[n] - dst_pos)))
    return ranked[0] if float(np.linalg.norm(positions[ranked[0]] - dst_pos)) < current_dist else None


def _widest_lifetime_path(state, src, dst):
    adj = state["adj"]
    pos = state["positions"]
    vel = state["velocities"]
    radius = state["radius"]
    best = {src: (math.inf, None)}
    heap = [(-math.inf, src)]
    while heap:
        neg_score, node = heapq.heappop(heap)
        score = -neg_score
        if node == dst:
            break
        if score < best[node][0]:
            continue
        for nb in _neighbors(adj, node):
            life = link_lifetime_seconds(pos[node], vel[node], pos[nb], vel[nb], radius)
            cand = min(score, life)
            if nb not in best or cand > best[nb][0]:
                best[nb] = (cand, node)
                heapq.heappush(heap, (-cand, nb))
    if dst not in best:
        return None
    node = dst
    prev = best[node][1]
    while prev is not None and prev != src:
        node = prev
        prev = best[node][1]
    return node if prev == src else None


def link_lifetime_next_hop(state, src, dst):
    return _widest_lifetime_path(state, src, dst)


def dqn_next_hop(state, src, dst, model_bundle=None):
    decision = dqn_rank_paths(state, src, dst, model_bundle)
    return None if decision is None else decision["next_hop"]


def dqn_rank_paths(state, src, dst, model_bundle=None, extra_paths=None):
    visited = set(state.get("visited", []))
    candidates = [n for n in _neighbors(state["adj"], src) if n not in visited]
    if not candidates:
        return None
    if model_bundle is None or model_bundle.get("q_model") is None:
        nb = shortest_path_next_hop(state, src, dst)
        return {"next_hop": nb, "path": [src, nb] if nb is not None else None, "diagnostics": []}
    paths = candidate_paths(state, src, dst, state.get("max_candidates", len(candidates)))
    if extra_paths:
        for path in extra_paths:
            path = [int(n) for n in path]
            if len(path) > 1 and path not in paths:
                paths.append(path)
    scored = []
    diagnostics = []
    for path in paths:
        if len(path) < 2 or path[1] in visited or path[1] not in candidates:
            continue
        feat = model_bundle["feature_fn"](state, src, dst, path)
        q_value = predict_q(model_bundle["q_model"], feat)
        scored.append((q_value, int(path[1]), path))
        diagnostics.append(
            {
                "node": int(path[1]),
                "path": [int(n) for n in path],
                "q": q_value,
                "score": q_value,
                "lifetime": path_min_lifetime(state, path),
                "hops": max(len(path) - 1, 0),
            }
        )
    if not scored:
        nb = shortest_path_next_hop(state, src, dst)
        return {"next_hop": nb, "path": [src, nb] if nb is not None else None, "diagnostics": diagnostics}
    best_score, best_nb, best_path = max(scored, key=lambda item: item[0])
    return {
        "next_hop": best_nb,
        "path": [int(n) for n in best_path],
        "score": float(best_score),
        "diagnostics": diagnostics,
    }


def lifetime_path(state, src, dst):
    graph = nx.from_numpy_array(state["adj"])
    next_hop = link_lifetime_next_hop(state, src, dst)
    if next_hop is None:
        return None
    try:
        suffix = nx.shortest_path(graph, int(next_hop), int(dst))
        return [int(src)] + [int(n) for n in suffix]
    except nx.NetworkXNoPath:
        return [int(src), int(next_hop)]


def path_min_lifetime(state, path):
    if path is None or len(path) < 2:
        return 0.0
    lives = [
        link_lifetime_seconds(
            state["positions"][a],
            state["velocities"][a],
            state["positions"][b],
            state["velocities"][b],
            state["radius"],
        )
        for a, b in zip(path[:-1], path[1:])
    ]
    return min(lives) if lives else 0.0


def oracle_stability_next_hop(state, src, dst):
    visited = set(state.get("visited", []))
    adj = state["adj"]
    future_states = state.get("future_states") or []
    current_t = int(state.get("time", 0))
    horizon = int(state.get("prediction_horizon", 1))
    future_slice = future_states[current_t + 1 : current_t + horizon + 1]
    if not future_slice:
        return link_lifetime_next_hop(state, src, dst)

    best = {src: (math.inf, 0, None)}
    heap = [(-math.inf, 0, src)]
    while heap:
        neg_stability, hops, node = heapq.heappop(heap)
        stability = -neg_stability
        if node == dst:
            break
        if node in visited and node != src:
            continue
        if stability < best[node][0] or (stability == best[node][0] and hops > best[node][1]):
            continue
        for nb in _neighbors(adj, node):
            if nb in visited and nb != dst:
                continue
            edge_stability = float(np.mean([future_state["adj"][node, nb] for future_state in future_slice]))
            cand_stability = min(stability, edge_stability)
            cand_hops = hops + 1
            if nb not in best or cand_stability > best[nb][0] or (
                cand_stability == best[nb][0] and cand_hops < best[nb][1]
            ):
                best[nb] = (cand_stability, cand_hops, node)
                heapq.heappush(heap, (-cand_stability, cand_hops, nb))
    if dst not in best:
        return None
    node = dst
    prev = best[node][2]
    while prev is not None and prev != src:
        node = prev
        prev = best[node][2]
    return node if prev == src else None


def oracle_qos_next_hop(state, src, dst):
    visited = set(state.get("visited", []))
    adj = state["adj"]
    rollout_fn = state.get("rollout_fn")
    if rollout_fn is None:
        return oracle_stability_next_hop(state, src, dst)

    best = {src: (0.0, None)}
    heap = [(0.0, src)]
    expansions = 0
    max_expansions = int(state.get("oracle_max_expansions", 12))
    max_branch = int(state.get("oracle_max_branch", 6))
    while heap:
        neg_score, node = heapq.heappop(heap)
        expansions += 1
        if expansions > max_expansions:
            break
        score = -neg_score
        if node == dst:
            break
        if node in visited and node != src:
            continue
        if score < best[node][0]:
            continue
        neighbors = sorted(
            _neighbors(adj, node),
            key=lambda nb: float(np.linalg.norm(state["positions"][nb] - state["positions"][dst])),
        )[:max_branch]
        for nb in neighbors:
            if nb in visited and nb != dst:
                continue
            rollout = rollout_fn(node, dst, nb)
            edge_score = rollout["utility"]
            # Keep the path search from chasing very long stable-but-low-delivery routes.
            cand_score = score + edge_score - 0.03
            if nb not in best or cand_score > best[nb][0]:
                best[nb] = (cand_score, node)
                heapq.heappush(heap, (-cand_score, nb))
    if dst not in best:
        return None
    node = dst
    prev = best[node][1]
    while prev is not None and prev != src:
        node = prev
        prev = best[node][1]
    return node if prev == src else None


def _predict_gwm_path(state, src, dst, path, model_bundle, return_feature=False):
    feat = model_bundle["feature_fn"](state, src, dst, path)
    sequence_predict_fn = model_bundle.get("sequence_predict_fn")
    history = state.get("gwm_history")
    if sequence_predict_fn is None or history is None:
        pred = np.asarray(model_bundle["predict_fn"](feat), dtype=float).reshape(-1)
        return (pred, feat) if return_feature else pred

    key = (int(src), int(dst), int(path[1]))
    hist = history.setdefault(key, [])
    sequence = hist + [feat]
    pred = np.asarray(sequence_predict_fn(sequence), dtype=float).reshape(-1)
    hist.append(feat)
    max_history = int(state.get("history_window", len(sequence)))
    if len(hist) > max_history:
        del hist[:-max_history]
    return (pred, feat) if return_feature else pred


def gwm_rank_paths(state, src, dst, model_bundle=None, extra_paths=None):
    visited = set(state.get("visited", []))
    candidates = [n for n in _neighbors(state["adj"], src) if n not in visited]
    if not candidates:
        return None
    if model_bundle is None:
        nb = link_lifetime_next_hop(state, src, dst)
        return {"next_hop": nb, "path": [src, nb] if nb is not None else None, "diagnostics": []}
    graph = nx.from_numpy_array(state["adj"])
    shortest_anchor = shortest_path_next_hop(state, src, dst)
    lifetime_anchor = link_lifetime_next_hop(state, src, dst)
    gwm_params = state.get("gwm_params", {})
    shortest_bonus = float(gwm_params.get("shortest_anchor_bonus", 0.16))
    lifetime_bonus = float(gwm_params.get("lifetime_anchor_bonus", 0.18))
    fallback_margin = float(gwm_params.get("fallback_margin", 0.015))
    confidence_margin = float(gwm_params.get("confidence_margin", 0.03))
    confidence_pdr_min = float(gwm_params.get("confidence_pdr_min", 0.20))
    confidence_break_max = float(gwm_params.get("confidence_break_max", 0.55))
    preferred_anchor = str(gwm_params.get("preferred_anchor", "best"))
    lifetime_preference_margin = float(gwm_params.get("lifetime_preference_margin", 0.0))
    paths = candidate_paths(state, src, dst, state.get("max_candidates", len(candidates)))
    if extra_paths:
        for path in extra_paths:
            path = [int(n) for n in path]
            if len(path) > 1 and path not in paths:
                paths.append(path)
    shortlist = []
    for path in paths:
        if len(path) > 1 and path[1] not in visited and path[1] in candidates:
            shortlist.append((path[1], path))
    present = {nb for nb, _path in shortlist}
    for anchor in (shortest_anchor, lifetime_anchor):
        if anchor is not None and anchor not in visited and anchor in candidates and anchor not in present:
            try:
                suffix = nx.shortest_path(graph, anchor, dst)
                shortlist.append((anchor, [src] + [int(n) for n in suffix]))
            except nx.NetworkXNoPath:
                shortlist.append((anchor, [src, anchor]))
    scores = []
    diagnostics = []
    target_indices = model_bundle.get("target_indices", {}) if model_bundle else {}
    utility_idx = int(target_indices.get("utility", 0))
    gain_idx = int(target_indices.get("switch_gain", utility_idx))
    break_idx = int(target_indices.get("link_break", 1))
    delay_idx = int(target_indices.get("delay_proxy", 2))
    pdr_idx = int(target_indices.get("pdr_proxy", 3))
    queue_idx = int(target_indices.get("queue_proxy", 4))
    uncertainty_idx = max(target_indices.values(), default=4) + 1
    raw_rows = []
    for nb, path in shortlist:
        pred, feat = _predict_gwm_path(state, src, dst, path, model_bundle, return_feature=True)
        action_feat = feat["action"] if isinstance(feat, dict) else feat
        learned = float(pred[utility_idx]) if len(pred) > utility_idx else float(pred[0])
        switch_gain = float(pred[gain_idx]) if len(pred) > gain_idx else learned
        link_break = float(pred[break_idx]) if len(pred) > break_idx else 0.0
        delay_proxy = float(pred[delay_idx]) if len(pred) > delay_idx else 0.0
        pdr_proxy = float(pred[pdr_idx]) if len(pred) > pdr_idx else 0.0
        queue_proxy = float(pred[queue_idx]) if len(pred) > queue_idx else 0.0
        uncertainty = float(pred[uncertainty_idx]) if len(pred) > uncertainty_idx else 0.0
        calibrated_confidence = np.nan
        switch_success_prob = np.nan
        confidence_calibrator = model_bundle.get("confidence_calibrator")
        if confidence_calibrator is not None:
            calibrator_input = np.array(
                [[switch_gain, link_break, delay_proxy, pdr_proxy, queue_proxy, uncertainty]],
                dtype=np.float32,
            )
            calibrated_confidence = float(
                confidence_calibrator.predict_proba(calibration_features(calibrator_input))[0, 1]
            )
        raw_rows.append(
            {
                "nb": nb,
                "path": path,
                "pred": pred,
                "action_feat": action_feat,
                "learned": learned,
                "switch_gain": switch_gain,
                "link_break": link_break,
                "delay_proxy": delay_proxy,
                "pdr_proxy": pdr_proxy,
                "queue_proxy": queue_proxy,
                "uncertainty": uncertainty,
                "calibrated_confidence": calibrated_confidence,
            }
        )
    anchor_candidates = [row for row in raw_rows if row["nb"] in (shortest_anchor, lifetime_anchor)]
    anchor_row = max(anchor_candidates, key=lambda row: row["learned"]) if anchor_candidates else None
    for row in raw_rows:
        nb = row["nb"]
        path = row["path"]
        pred = row["pred"]
        action_feat = row["action_feat"]
        learned = row["learned"]
        switch_gain = row["switch_gain"]
        link_break = row["link_break"]
        delay_proxy = row["delay_proxy"]
        pdr_proxy = row["pdr_proxy"]
        queue_proxy = row["queue_proxy"]
        uncertainty = row["uncertainty"]
        calibrated_confidence = row["calibrated_confidence"]
        switch_success_prob = np.nan
        pairwise_switch_success_prob = np.nan
        switch_success_classifier = model_bundle.get("switch_success_classifier")
        if switch_success_classifier is not None:
            switch_success_prob = float(
                switch_success_classifier.predict_proba(switch_success_features(pred, action_feat))[0, 1]
            )
        pairwise_switch_success_classifier = model_bundle.get("pairwise_switch_success_classifier")
        if pairwise_switch_success_classifier is not None and anchor_row is not None:
            pairwise_switch_success_prob = float(
                pairwise_switch_success_classifier.predict_proba(
                    pairwise_switch_features(pred, action_feat, anchor_row["pred"], anchor_row["action_feat"])
                )[0, 1]
            )
        progress = 1.0 - float(
            np.linalg.norm(state["positions"][nb] - state["positions"][dst])
            / max(np.linalg.norm([state["width"], state["height"]]), 1e-6)
        )
        if nx.has_path(graph, nb, dst):
            future_hops = float(nx.shortest_path_length(graph, nb, dst))
            path_score = 1.0 - min(future_hops / max(state["adj"].shape[0], 1), 1.0)
        else:
            path_score = -0.5
        life = link_lifetime_seconds(
            state["positions"][src],
            state["velocities"][src],
            state["positions"][nb],
            state["velocities"][nb],
            state["radius"],
        )
        life_score = min(life / 30.0, 1.0)
        queue_penalty = float(state["queues"][nb]) * 0.05
        anchor_bonus = 0.0
        if nb == shortest_anchor:
            anchor_bonus += shortest_bonus
        if nb == lifetime_anchor:
            anchor_bonus += lifetime_bonus
        ablation = state.get("gwm_ablation", {})
        score = float(model_bundle.get("utility_score_weight", 1.0)) * learned
        score += float(model_bundle.get("switch_gain_score_weight", 0.0)) * switch_gain
        if not ablation.get("no_pdr", False):
            score += 0.08 * pdr_proxy
        if not ablation.get("no_path", False):
            score += 0.03 * path_score + 0.02 * progress
        if not ablation.get("no_lifetime", False):
            score += 0.05 * life_score
        if not ablation.get("no_anchor", False):
            score += anchor_bonus
        if not ablation.get("no_link_break", False):
            score -= 0.06 * link_break
        if not ablation.get("no_delay", False):
            score -= 0.00 * delay_proxy
        if not ablation.get("no_queue", False):
            score -= 0.05 * queue_proxy + queue_penalty
        if not ablation.get("no_uncertainty", False):
            score -= float(gwm_params.get("uncertainty_penalty", 0.0)) * uncertainty
        if not np.isnan(switch_success_prob) and not ablation.get("no_switch_success", False):
            score += float(gwm_params.get("switch_success_score_weight", 0.0)) * (switch_success_prob - 0.5)
            if nb not in (shortest_anchor, lifetime_anchor) and switch_success_prob < float(
                gwm_params.get("switch_success_min", 0.0)
            ):
                score -= float(gwm_params.get("switch_success_low_penalty", 0.0))
        if not np.isnan(pairwise_switch_success_prob) and not ablation.get("no_pairwise_switch_success", False):
            score += float(gwm_params.get("pairwise_switch_success_score_weight", 0.0)) * (
                pairwise_switch_success_prob - 0.5
            )
            if nb not in (shortest_anchor, lifetime_anchor) and pairwise_switch_success_prob < float(
                gwm_params.get("pairwise_switch_success_min", 0.0)
            ):
                score -= float(gwm_params.get("pairwise_switch_success_low_penalty", 0.0))
        if nb not in (shortest_anchor, lifetime_anchor) and link_break > 0.55 and not ablation.get("no_risk_gate", False):
            score -= 0.10
        scores.append((score, nb, path))
        diagnostics.append(
            {
                "node": nb,
                "path": path,
                "score": score,
                "utility": learned,
                "switch_gain": switch_gain,
                "link_break": link_break,
                "delay": delay_proxy,
                "pdr": pdr_proxy,
                "queue": queue_proxy,
                "uncertainty": uncertainty,
                "calibrated_confidence": calibrated_confidence,
                "switch_success_prob": switch_success_prob,
                "pairwise_switch_success_prob": pairwise_switch_success_prob,
                "is_shortest_anchor": nb == shortest_anchor,
                "is_lifetime_anchor": nb == lifetime_anchor,
            }
        )
    if not scores:
        return None
    best_score, best_nb, best_path = max(scores, key=lambda item: item[0])
    anchor_scores = [(score, nb, path) for score, nb, path in scores if nb in (shortest_anchor, lifetime_anchor)]
    chosen_before_fallback = best_nb
    path_before_fallback = best_path
    best_anchor_score = None
    best_anchor_nb = None
    best_anchor_path = None
    chosen_diag_before_gate = next((d for d in diagnostics if d["node"] == best_nb), None)
    confidence_passed = True
    fallback_reason = ""
    if anchor_scores and not state.get("gwm_ablation", {}).get("no_anchor_fallback", False):
        best_anchor_score, best_anchor_nb, best_anchor_path = max(anchor_scores, key=lambda item: item[0])
        anchor_by_node = {nb: (score, path) for score, nb, path in anchor_scores}
        if preferred_anchor == "lifetime" and lifetime_anchor in anchor_by_node:
            preferred_anchor_nb = lifetime_anchor
            preferred_anchor_path = anchor_by_node[lifetime_anchor][1]
        elif preferred_anchor == "shortest" and shortest_anchor in anchor_by_node:
            preferred_anchor_nb = shortest_anchor
            preferred_anchor_path = anchor_by_node[shortest_anchor][1]
        else:
            preferred_anchor_nb = best_anchor_nb
            preferred_anchor_path = best_anchor_path
        best_is_anchor = best_nb in (shortest_anchor, lifetime_anchor)
        calibrated_ok = (
            chosen_diag_before_gate is not None
            and (
                np.isnan(chosen_diag_before_gate.get("calibrated_confidence", np.nan))
                or chosen_diag_before_gate["calibrated_confidence"]
                >= float(gwm_params.get("calibrated_confidence_min", 0.0))
            )
        )
        confidence_passed = (
            best_is_anchor
            or (
                chosen_diag_before_gate is not None
                and chosen_diag_before_gate["pdr"] >= confidence_pdr_min
                and chosen_diag_before_gate["link_break"] <= confidence_break_max
                and chosen_diag_before_gate["uncertainty"] <= float(gwm_params.get("confidence_uncertainty_max", float("inf")))
                and calibrated_ok
                and best_score >= best_anchor_score + confidence_margin
            )
        )
        if (
            lifetime_preference_margin > 0.0
            and lifetime_anchor in anchor_by_node
            and best_nb != lifetime_anchor
            and best_score < anchor_by_node[lifetime_anchor][0] + lifetime_preference_margin
        ):
            best_nb = lifetime_anchor
            best_path = anchor_by_node[lifetime_anchor][1]
            fallback_reason = "lifetime_preference"
        if best_score < best_anchor_score + fallback_margin or not confidence_passed:
            best_nb = preferred_anchor_nb
            best_path = preferred_anchor_path
            fallback_reason = "anchor_fallback"
    return {
        "next_hop": best_nb,
        "path": best_path,
        "score": next((d["score"] for d in diagnostics if d["node"] == best_nb), best_score),
        "pre_fallback_next_hop": chosen_before_fallback,
        "pre_fallback_path": path_before_fallback,
        "shortest_anchor": shortest_anchor,
        "lifetime_anchor": lifetime_anchor,
        "diagnostics": diagnostics,
        "confidence_passed": confidence_passed,
        "fallback_reason": fallback_reason if best_nb != chosen_before_fallback else "",
        "confidence_margin": confidence_margin,
        "confidence_pdr_min": confidence_pdr_min,
        "confidence_break_max": confidence_break_max,
    }


def gwm_next_hop(state, src, dst, model_bundle=None):
    decision = gwm_rank_paths(state, src, dst, model_bundle)
    if decision is None:
        return None
    best_nb = decision["next_hop"]
    if best_nb is None:
        return None
    chosen_before_fallback = decision["pre_fallback_next_hop"]
    shortest_anchor = decision["shortest_anchor"]
    lifetime_anchor = decision["lifetime_anchor"]
    diagnostics = decision["diagnostics"]
    confidence_passed = decision["confidence_passed"]
    confidence_margin = decision["confidence_margin"]
    confidence_pdr_min = decision["confidence_pdr_min"]
    confidence_break_max = decision["confidence_break_max"]
    collector = state.get("gwm_decision_collector")
    if collector is not None:
        chosen_diag = next((d for d in diagnostics if d["node"] == best_nb), None)
        pre_diag = next((d for d in diagnostics if d["node"] == chosen_before_fallback), None)
        shortest_diag = next((d for d in diagnostics if d["node"] == shortest_anchor), None)
        lifetime_diag = next((d for d in diagnostics if d["node"] == lifetime_anchor), None)
        collector.append(
            {
                "src": src,
                "dst": dst,
                "chosen": best_nb,
                "pre_fallback_chosen": chosen_before_fallback,
                "shortest_anchor": shortest_anchor,
                "lifetime_anchor": lifetime_anchor,
                "chosen_score": chosen_diag["score"] if chosen_diag else np.nan,
                "pre_fallback_score": pre_diag["score"] if pre_diag else np.nan,
                "shortest_score": shortest_diag["score"] if shortest_diag else np.nan,
                "lifetime_score": lifetime_diag["score"] if lifetime_diag else np.nan,
                "margin_to_shortest": (chosen_diag["score"] - shortest_diag["score"])
                if chosen_diag and shortest_diag
                else np.nan,
                "margin_to_lifetime": (chosen_diag["score"] - lifetime_diag["score"])
                if chosen_diag and lifetime_diag
                else np.nan,
                "utility": chosen_diag["utility"] if chosen_diag else np.nan,
                "switch_gain_pred": chosen_diag["switch_gain"] if chosen_diag else np.nan,
                "pdr_pred": chosen_diag["pdr"] if chosen_diag else np.nan,
                "break_pred": chosen_diag["link_break"] if chosen_diag else np.nan,
                "uncertainty": chosen_diag["uncertainty"] if chosen_diag else np.nan,
                "calibrated_confidence": chosen_diag["calibrated_confidence"] if chosen_diag else np.nan,
                "switch_success_prob": chosen_diag["switch_success_prob"] if chosen_diag else np.nan,
                "pairwise_switch_success_prob": chosen_diag["pairwise_switch_success_prob"] if chosen_diag else np.nan,
                "used_fallback": best_nb != chosen_before_fallback,
                "fallback_reason": decision["fallback_reason"],
                "confidence_passed": confidence_passed,
                "confidence_margin": confidence_margin,
                "confidence_pdr_min": confidence_pdr_min,
                "confidence_break_max": confidence_break_max,
            }
        )
    return best_nb
