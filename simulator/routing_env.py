import math
from copy import deepcopy

import numpy as np

from models.dqn_next_hop import dqn_switch_features
from models.switch_success_classifier import preemptive_decision_features
from routing.baselines import (
    dqn_next_hop,
    dqn_rank_paths,
    gpsr_next_hop,
    gwm_next_hop,
    gwm_rank_paths,
    link_lifetime_next_hop,
    lifetime_path,
    oracle_qos_next_hop,
    oracle_stability_next_hop,
    path_min_lifetime,
    shortest_path_next_hop,
)
from simulator.channel import adjacency_from_distance, distance_matrix, edge_loss_probability
from simulator.entities import Flow, StepMetrics
from simulator.mobility import init_random_waypoint, update_random_waypoint
from simulator.ns3_trace import CsvNs3TraceProvider, Ns3LikeTraceProvider


ROUTERS = {
    "shortest_path": shortest_path_next_hop,
    "cached_shortest": shortest_path_next_hop,
    "per_packet_shortest": shortest_path_next_hop,
    "greedy_geographic": gpsr_next_hop,
    "link_lifetime": link_lifetime_next_hop,
    "predictive_lifetime": link_lifetime_next_hop,
    "dqn_next_hop": dqn_next_hop,
    "gwm_routing": gwm_next_hop,
    "oracle_stability": oracle_stability_next_hop,
    "oracle_qos": oracle_qos_next_hop,
}


class RoutingEnv:
    def __init__(self, config, seed):
        self.config = config
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        area = config["area"]
        mobility = config["mobility"]
        self.dt = float(config["time_step"])
        self.num_nodes = int(config["num_nodes"])
        self.width = float(area["width"])
        self.height = float(area["height"])
        self.radius = float(config["communication"]["radius"])
        self.random_loss_prob = float(config["communication"].get("random_loss_prob", 0.0))
        self.packet_size = int(config["traffic"].get("packet_size", 1024))
        self.max_candidates = int(config["routing"].get("max_candidate_next_hops", 5))
        self.repair_delay_steps = int(config["routing"].get("repair_delay_steps", 2))
        self.repair_overhead = int(config["routing"].get("repair_overhead", 6))
        self.feature_mode = str(config.get("world_model", {}).get("feature_mode", "simple"))
        self.gwm_ablation = dict(config.get("routing", {}).get("gwm_ablation", {}) or {})
        self.gwm_params = dict(config.get("routing", {}).get("gwm_params", {}) or {})
        self.gwm_decisions = []
        self.gwm_history = {}
        self.time_index = 0
        comm_config = config.get("communication", {})
        self.trace_provider = None
        if bool(comm_config.get("use_ns3_trace", False)):
            self.trace_provider = (
                CsvNs3TraceProvider(config, seed)
                if comm_config.get("ns3_trace_dir") or comm_config.get("trace_dir")
                else Ns3LikeTraceProvider(config, seed)
            )
        self.link_pdr = None
        self.link_loss = None
        self.link_delay = None
        self.link_contention = None
        self.positions, self.targets, self.speeds = init_random_waypoint(
            self.rng,
            self.num_nodes,
            self.width,
            self.height,
            float(mobility["speed_min"]),
            float(mobility["speed_max"]),
        )
        self.velocities = np.zeros_like(self.positions)
        if self.trace_provider is not None and hasattr(self.trace_provider, "snapshot"):
            self.positions, self.velocities = self.trace_provider.snapshot(self.time_index)
        self.queues = np.zeros(self.num_nodes, dtype=np.float32)
        self.flows = self._make_flows()
        self._refresh_links()

    def _make_flows(self):
        flows = []
        num_flows = int(self.config["traffic"]["num_flows"])
        rate = float(self.config["traffic"]["packet_rate"])
        for fid in range(num_flows):
            src, dst = self.rng.choice(self.num_nodes, size=2, replace=False)
            flows.append(Flow(fid, int(src), int(dst), rate))
        return flows

    def _refresh_links(self):
        self.distances = distance_matrix(self.positions)
        if self.trace_provider is None:
            self.adj = adjacency_from_distance(self.distances, self.radius)
            self.link_pdr = None
            self.link_loss = None
            self.link_delay = None
            self.link_contention = None
            return
        metrics = self.trace_provider.metrics(
            self.positions,
            self.velocities,
            self.queues,
            self.distances,
            self.time_index,
        )
        if "distances" in metrics:
            self.distances = metrics["distances"]
        self.adj = metrics["adj"]
        self.link_pdr = metrics["link_pdr"]
        self.link_loss = metrics["link_loss"]
        self.link_delay = metrics["link_delay"]
        self.link_contention = metrics["contention"]

    def state(self):
        return {
            "positions": self.positions.copy(),
            "velocities": self.velocities.copy(),
            "queues": self.queues.copy(),
            "adj": self.adj.copy(),
            "distances": self.distances.copy(),
            "radius": self.radius,
            "width": self.width,
            "height": self.height,
            "max_candidates": self.max_candidates,
            "feature_mode": self.feature_mode,
            "repair_delay_steps": self.repair_delay_steps,
            "repair_overhead": self.repair_overhead,
            "link_pdr": None if self.link_pdr is None else self.link_pdr.copy(),
            "link_loss": None if self.link_loss is None else self.link_loss.copy(),
            "link_delay": None if self.link_delay is None else self.link_delay.copy(),
            "link_contention": None if self.link_contention is None else self.link_contention.copy(),
        }

    def step_mobility_only(self):
        if self.trace_provider is not None and hasattr(self.trace_provider, "snapshot"):
            self.time_index += 1
            self.positions, self.velocities = self.trace_provider.snapshot(self.time_index)
            self._refresh_links()
            return
        self.positions, self.targets, self.velocities = update_random_waypoint(
            self.rng,
            self.positions,
            self.targets,
            self.speeds,
            self.width,
            self.height,
            self.dt,
        )
        self.time_index += 1
        self._refresh_links()

    def _route_path(self, router_name, src, dst, model_bundle=None, max_hops=None, time_index=0, future_states=None):
        max_hops = max_hops or self.num_nodes
        path = [src]
        seen = {src}
        for _ in range(max_hops):
            if path[-1] == dst:
                return path
            state = self.state()
            state["visited"] = seen
            state["time"] = time_index
            state["future_states"] = future_states
            state["prediction_horizon"] = int(self.config["routing"].get("prediction_horizon", 1))
            state["history_window"] = int(self.config["routing"].get("history_window", 1))
            state["gwm_ablation"] = self.gwm_ablation
            state["gwm_params"] = self.gwm_params
            state["gwm_history"] = self.gwm_history
            state["gwm_decision_collector"] = self.gwm_decisions
            state["oracle_max_expansions"] = int(self.config["routing"].get("oracle_max_expansions", 12))
            state["oracle_max_branch"] = int(self.config["routing"].get("oracle_max_branch", 6))
            if future_states is not None:
                state["rollout_fn"] = lambda s, d, c, t=time_index: evaluate_candidate_rollout(
                    future_states,
                    t,
                    int(self.config["routing"].get("prediction_horizon", 1)),
                    s,
                    d,
                    c,
                    self.queues,
                )
            fn = ROUTERS[router_name]
            if router_name in {"gwm_routing", "dqn_next_hop"}:
                nxt = fn(state, path[-1], dst, model_bundle)
            else:
                nxt = fn(state, path[-1], dst)
            if nxt is None or nxt in seen or self.adj[path[-1], nxt] == 0:
                return None
            path.append(int(nxt))
            seen.add(int(nxt))
        return None

    def _gwm_route_state(self, time_index, future_states=None):
        state = self.state()
        state["time"] = time_index
        state["future_states"] = future_states
        state["prediction_horizon"] = int(self.config["routing"].get("prediction_horizon", 1))
        state["history_window"] = int(self.config["routing"].get("history_window", 1))
        state["gwm_ablation"] = self.gwm_ablation
        state["gwm_params"] = self.gwm_params
        state["gwm_history"] = self.gwm_history
        state["gwm_decision_collector"] = self.gwm_decisions
        return state

    def _maybe_preemptive_switch(self, path, model_bundle, time_index, future_states=None):
        if path is None or len(path) < 2:
            return path, False, False
        if not self.gwm_params.get("preemptive_switch", False):
            return path, False, False
        avg_speed = float(np.mean(np.linalg.norm(self.velocities, axis=1)))
        min_speed = float(self.gwm_params.get("preemptive_min_avg_speed", 0.0))
        max_speed = float(self.gwm_params.get("preemptive_max_avg_speed", float("inf")))
        if avg_speed < min_speed or avg_speed > max_speed:
            return path, False, False
        interval = max(1, int(self.gwm_params.get("preemptive_interval", 1)))
        if time_index % interval != 0:
            return path, False, False
        state = self._gwm_route_state(time_index, future_states)
        state["visited"] = set()
        decision = gwm_rank_paths(state, path[0], path[-1], model_bundle, extra_paths=[path])
        if decision is None or decision.get("path") is None:
            return path, True, False
        diagnostics = decision.get("diagnostics", [])
        current_diag = next((d for d in diagnostics if d["path"] == path), None)
        if current_diag is None:
            return path, True, False
        new_path = [int(n) for n in decision["path"]]
        new_diag = next((d for d in diagnostics if d["path"] == new_path), None)
        switch_margin = float(self.gwm_params.get("preemptive_margin", 0.08))
        adaptive_margin = switch_margin
        adaptive_reason = ""
        if self.gwm_params.get("adaptive_preemptive_margin", False) and new_diag is not None:
            conf = float(new_diag.get("calibrated_confidence", np.nan))
            uncertainty = float(new_diag.get("uncertainty", 0.0))
            low_conf_min = float(self.gwm_params.get("adaptive_confidence_min", 0.55))
            high_unc_max = float(self.gwm_params.get("adaptive_uncertainty_max", 0.10))
            low_conf_margin = float(self.gwm_params.get("adaptive_low_conf_margin", 0.75))
            high_unc_margin = float(self.gwm_params.get("adaptive_high_uncertainty_margin", 0.75))
            if not np.isnan(conf) and conf < low_conf_min:
                adaptive_margin = max(adaptive_margin, low_conf_margin)
                adaptive_reason = "low_confidence"
            if uncertainty > high_unc_max:
                adaptive_margin = max(adaptive_margin, high_unc_margin)
                adaptive_reason = "high_uncertainty" if not adaptive_reason else adaptive_reason + "+high_uncertainty"
        switch_cost = float(self.gwm_params.get("preemptive_switch_cost", 0.02))
        score_gain = float(decision["score"]) - float(current_diag["score"]) - switch_cost
        switch_success_prob = float(new_diag.get("switch_success_prob", np.nan)) if new_diag else np.nan
        pairwise_switch_success_prob = (
            float(new_diag.get("pairwise_switch_success_prob", np.nan)) if new_diag else np.nan
        )
        old_rollout = None
        new_rollout = None
        if future_states is not None and (
            self.gwm_params.get("log_switch_outcomes", False)
            or self.gwm_params.get("log_preemptive_evaluations", False)
        ):
            horizon = int(self.config["routing"].get("prediction_horizon", 1))
            old_rollout = evaluate_candidate_rollout(future_states, time_index, horizon, path[0], path[-1], path, self.queues)
            new_rollout = evaluate_candidate_rollout(future_states, time_index, horizon, new_path[0], new_path[-1], new_path, self.queues)
        decision_row = {
            "src": path[0],
            "dst": path[-1],
            "chosen": new_path[1] if len(new_path) > 1 else np.nan,
            "pre_fallback_chosen": path[1],
            "shortest_anchor": decision.get("shortest_anchor"),
            "lifetime_anchor": decision.get("lifetime_anchor"),
            "chosen_score": decision["score"],
            "pre_fallback_score": current_diag["score"],
            "shortest_score": np.nan,
            "lifetime_score": np.nan,
            "margin_to_shortest": np.nan,
            "margin_to_lifetime": np.nan,
            "utility": np.nan,
            "chosen_utility": new_diag.get("utility", np.nan) if new_diag else np.nan,
            "current_utility": current_diag.get("utility", np.nan),
            "pdr_pred": new_diag["pdr"] if new_diag else np.nan,
            "chosen_pdr_pred": new_diag.get("pdr", np.nan) if new_diag else np.nan,
            "current_pdr_pred": current_diag.get("pdr", np.nan),
            "break_pred": new_diag["link_break"] if new_diag else np.nan,
            "chosen_break_pred": new_diag.get("link_break", np.nan) if new_diag else np.nan,
            "current_break_pred": current_diag.get("link_break", np.nan),
            "uncertainty": new_diag["uncertainty"] if new_diag else np.nan,
            "chosen_uncertainty": new_diag.get("uncertainty", np.nan) if new_diag else np.nan,
            "current_uncertainty": current_diag.get("uncertainty", np.nan),
            "calibrated_confidence": new_diag.get("calibrated_confidence", np.nan) if new_diag else np.nan,
            "chosen_calibrated_confidence": new_diag.get("calibrated_confidence", np.nan) if new_diag else np.nan,
            "current_calibrated_confidence": current_diag.get("calibrated_confidence", np.nan),
            "switch_gain_pred": new_diag.get("switch_gain", np.nan) if new_diag else np.nan,
            "chosen_switch_gain_pred": new_diag.get("switch_gain", np.nan) if new_diag else np.nan,
            "current_switch_gain_pred": current_diag.get("switch_gain", np.nan),
            "switch_success_prob": switch_success_prob,
            "pairwise_switch_success_prob": pairwise_switch_success_prob,
            "used_fallback": False,
            "fallback_reason": "preemptive_evaluation",
            "confidence_passed": decision.get("confidence_passed", True),
            "confidence_margin": decision.get("confidence_margin", np.nan),
            "confidence_pdr_min": decision.get("confidence_pdr_min", np.nan),
            "confidence_break_max": decision.get("confidence_break_max", np.nan),
            "preemptive_score_gain": score_gain,
            "score_delta": score_gain,
            "utility_delta": (new_diag.get("utility", np.nan) - current_diag.get("utility", np.nan)) if new_diag else np.nan,
            "pdr_delta": (new_diag.get("pdr", np.nan) - current_diag.get("pdr", np.nan)) if new_diag else np.nan,
            "break_delta": (new_diag.get("link_break", np.nan) - current_diag.get("link_break", np.nan)) if new_diag else np.nan,
            "uncertainty_delta": (new_diag.get("uncertainty", np.nan) - current_diag.get("uncertainty", np.nan)) if new_diag else np.nan,
            "confidence_delta": (
                new_diag.get("calibrated_confidence", np.nan) - current_diag.get("calibrated_confidence", np.nan)
            )
            if new_diag
            else np.nan,
            "switch_gain_delta": (new_diag.get("switch_gain", np.nan) - current_diag.get("switch_gain", np.nan)) if new_diag else np.nan,
            "preemptive_margin_used": adaptive_margin,
            "preemptive_margin_base": switch_margin,
            "preemptive_margin_reason": adaptive_reason,
            "old_future_utility": old_rollout["utility"] if old_rollout else np.nan,
            "new_future_utility": new_rollout["utility"] if new_rollout else np.nan,
            "future_utility_gain": (new_rollout["utility"] - old_rollout["utility"]) if old_rollout and new_rollout else np.nan,
            "old_future_pdr": old_rollout["pdr"] if old_rollout else np.nan,
            "new_future_pdr": new_rollout["pdr"] if new_rollout else np.nan,
            "future_pdr_gain": (new_rollout["pdr"] - old_rollout["pdr"]) if old_rollout and new_rollout else np.nan,
            "old_future_break": old_rollout["break_prob"] if old_rollout else np.nan,
            "new_future_break": new_rollout["break_prob"] if new_rollout else np.nan,
            "future_break_reduction": (old_rollout["break_prob"] - new_rollout["break_prob"]) if old_rollout and new_rollout else np.nan,
            "avoided_future_break": bool(old_rollout["break_prob"] > 0 and new_rollout["break_prob"] < old_rollout["break_prob"])
            if old_rollout and new_rollout
            else np.nan,
        }
        preemptive_classifier = None if model_bundle is None else model_bundle.get("preemptive_decision_classifier")
        preemptive_decision_prob = np.nan
        if preemptive_classifier is not None:
            preemptive_decision_prob = float(preemptive_classifier.predict_proba(preemptive_decision_features([decision_row]))[0, 1])
            decision_row["preemptive_decision_prob"] = preemptive_decision_prob
            min_prob = float(self.gwm_params.get("preemptive_decision_min", 0.0))
            decision_mode = str(self.gwm_params.get("preemptive_decision_mode", "score_bonus"))
            if decision_mode == "dynamic_margin":
                high_prob = float(self.gwm_params.get("preemptive_decision_high_prob", 0.55))
                low_prob = float(self.gwm_params.get("preemptive_decision_low_prob", 0.25))
                low_margin = float(self.gwm_params.get("preemptive_decision_low_margin", adaptive_margin))
                high_margin = float(self.gwm_params.get("preemptive_decision_high_margin", adaptive_margin))
                if preemptive_decision_prob >= high_prob:
                    adaptive_margin = min(adaptive_margin, low_margin)
                    adaptive_reason = "decision_high_prob" if not adaptive_reason else adaptive_reason + "+decision_high_prob"
                elif preemptive_decision_prob <= low_prob:
                    adaptive_margin = max(adaptive_margin, high_margin)
                    adaptive_reason = "decision_low_prob" if not adaptive_reason else adaptive_reason + "+decision_low_prob"
                decision_row["preemptive_margin_used"] = adaptive_margin
                decision_row["preemptive_margin_reason"] = adaptive_reason
            elif decision_mode == "replace_trigger":
                min_prob = float(self.gwm_params.get("preemptive_decision_min", 0.50))
            if decision_mode != "replace_trigger":
                score_gain += float(self.gwm_params.get("preemptive_decision_score_weight", 0.0)) * (preemptive_decision_prob - 0.5)
            decision_row["preemptive_score_gain"] = score_gain
            decision_row["score_delta"] = score_gain
            if new_path != path and min_prob > 0.0 and preemptive_decision_prob < min_prob:
                if self.gwm_params.get("log_preemptive_evaluations", False):
                    self.gwm_decisions.append(decision_row)
                return path, True, False
        else:
            decision_row["preemptive_decision_prob"] = preemptive_decision_prob
        switch_success_min = float(self.gwm_params.get("preemptive_switch_success_min", 0.0))
        if (
            new_path != path
            and switch_success_min > 0.0
            and (np.isnan(switch_success_prob) or switch_success_prob < switch_success_min)
        ):
            if self.gwm_params.get("log_preemptive_evaluations", False):
                self.gwm_decisions.append(decision_row)
            return path, True, False
        pairwise_switch_success_min = float(self.gwm_params.get("preemptive_pairwise_switch_success_min", 0.0))
        if (
            new_path != path
            and pairwise_switch_success_min > 0.0
            and (
                np.isnan(pairwise_switch_success_prob)
                or pairwise_switch_success_prob < pairwise_switch_success_min
            )
        ):
            if self.gwm_params.get("log_preemptive_evaluations", False):
                self.gwm_decisions.append(decision_row)
            return path, True, False
        trigger_passed = score_gain >= adaptive_margin
        if (
            preemptive_classifier is not None
            and str(self.gwm_params.get("preemptive_decision_mode", "score_bonus")) == "replace_trigger"
        ):
            trigger_passed = preemptive_decision_prob >= float(self.gwm_params.get("preemptive_decision_min", 0.50))
            decision_row["preemptive_margin_reason"] = (
                "decision_replace_trigger"
                if not decision_row.get("preemptive_margin_reason")
                else str(decision_row.get("preemptive_margin_reason")) + "+decision_replace_trigger"
            )
        if new_path != path and trigger_passed:
            decision_row["fallback_reason"] = "preemptive_switch"
            self.gwm_decisions.append(decision_row)
            return new_path, True, True
        if self.gwm_params.get("log_preemptive_evaluations", False):
            self.gwm_decisions.append(decision_row)
        return path, True, False

    def _maybe_lifetime_preemptive_switch(self, path, time_index):
        if path is None or len(path) < 2:
            return path, False, False
        if not self.gwm_params.get("lifetime_preemptive_switch", True):
            return path, False, False
        interval = max(1, int(self.gwm_params.get("lifetime_preemptive_interval", 1)))
        if time_index % interval != 0:
            return path, False, False
        state = self.state()
        current_life = path_min_lifetime(state, path)
        candidate_path = lifetime_path(state, path[0], path[-1])
        if candidate_path is None or candidate_path == path:
            return path, True, False
        candidate_life = path_min_lifetime(state, candidate_path)
        current_max = float(self.gwm_params.get("lifetime_preemptive_current_max", 5.0))
        margin = float(self.gwm_params.get("lifetime_preemptive_margin", 3.0))
        if current_life <= current_max and candidate_life >= current_life + margin:
            self.gwm_decisions.append(
                {
                    "src": path[0],
                    "dst": path[-1],
                    "chosen": candidate_path[1] if len(candidate_path) > 1 else np.nan,
                    "pre_fallback_chosen": path[1],
                    "fallback_reason": "lifetime_preemptive_switch",
                    "current_lifetime": current_life,
                    "candidate_lifetime": candidate_life,
                    "lifetime_gain": candidate_life - current_life,
                }
            )
            return candidate_path, True, True
        return path, True, False

    def _maybe_dqn_preemptive_switch(self, path, model_bundle, time_index, future_states=None):
        if path is None or len(path) < 2:
            return path, False, False
        if not self.gwm_params.get("dqn_preemptive_switch", False):
            return path, False, False
        interval = max(1, int(self.gwm_params.get("dqn_preemptive_interval", 1)))
        if time_index % interval != 0:
            return path, False, False
        state = self.state()
        state["visited"] = set()
        state["max_candidates"] = self.max_candidates
        decision = dqn_rank_paths(state, path[0], path[-1], model_bundle, extra_paths=[path])
        if decision is None or decision.get("path") is None:
            return path, True, False
        diagnostics = decision.get("diagnostics", [])
        current_diag = next((d for d in diagnostics if d["path"] == path), None)
        if current_diag is None:
            return path, True, False
        new_path = [int(n) for n in decision["path"]]
        new_diag = next((d for d in diagnostics if d["path"] == new_path), None)
        if new_diag is None:
            return path, True, False
        chosen_q = float(new_diag["q"])
        current_q = float(current_diag["q"])
        switch_cost = float(self.gwm_params.get("dqn_preemptive_switch_cost", 0.03))
        q_gain = chosen_q - current_q - switch_cost
        current_lifetime = float(current_diag.get("lifetime", path_min_lifetime(state, path)))
        chosen_lifetime = float(new_diag.get("lifetime", path_min_lifetime(state, new_path)))
        row = {
            "src": path[0],
            "dst": path[-1],
            "chosen": new_path[1] if len(new_path) > 1 else np.nan,
            "pre_fallback_chosen": path[1],
            "chosen_q": chosen_q,
            "current_q": current_q,
            "q_gain": q_gain,
            "score_delta": q_gain,
            "chosen_lifetime": chosen_lifetime,
            "current_lifetime": current_lifetime,
            "lifetime_gain": chosen_lifetime - current_lifetime,
            "chosen_hops": max(len(new_path) - 1, 0),
            "current_hops": max(len(path) - 1, 0),
            "hop_delta": max(len(new_path) - 1, 0) - max(len(path) - 1, 0),
            "fallback_reason": "dqn_preemptive_evaluation",
        }
        old_rollout = None
        new_rollout = None
        if future_states is not None and self.gwm_params.get("log_dqn_switch_outcomes", False):
            horizon = int(self.config["routing"].get("prediction_horizon", 1))
            old_rollout = evaluate_candidate_rollout(future_states, time_index, horizon, path[0], path[-1], path, self.queues)
            new_rollout = evaluate_candidate_rollout(
                future_states,
                time_index,
                horizon,
                new_path[0],
                new_path[-1],
                new_path,
                self.queues,
            )
            row.update(
                {
                    "old_future_utility": old_rollout["utility"],
                    "new_future_utility": new_rollout["utility"],
                    "future_utility_gain": new_rollout["utility"] - old_rollout["utility"],
                    "old_future_pdr": old_rollout["pdr"],
                    "new_future_pdr": new_rollout["pdr"],
                    "future_pdr_gain": new_rollout["pdr"] - old_rollout["pdr"],
                    "old_future_break": old_rollout["break_prob"],
                    "new_future_break": new_rollout["break_prob"],
                    "future_break_reduction": old_rollout["break_prob"] - new_rollout["break_prob"],
                }
            )
        classifier = None if model_bundle is None else model_bundle.get("dqn_switch_classifier")
        switch_prob = np.nan
        if classifier is not None:
            switch_prob = float(classifier.predict_proba(dqn_switch_features([row]))[0, 1])
            row["dqn_switch_prob"] = switch_prob
        margin = float(self.gwm_params.get("dqn_preemptive_margin", 0.08))
        mode = str(self.gwm_params.get("dqn_preemptive_mode", "margin"))
        trigger_passed = q_gain >= margin
        if mode == "classifier":
            trigger_passed = switch_prob >= float(self.gwm_params.get("dqn_switch_prob_min", 0.60))
        elif mode == "hybrid":
            trigger_passed = q_gain >= margin and switch_prob >= float(self.gwm_params.get("dqn_switch_prob_min", 0.60))
        if new_path != path and trigger_passed:
            row["fallback_reason"] = "dqn_preemptive_switch"
            self.gwm_decisions.append(row)
            return new_path, True, True
        if self.gwm_params.get("log_dqn_switch_outcomes", False):
            self.gwm_decisions.append(row)
        return path, True, False

    def _deliver_on_path(self, path):
        if path is None:
            return False, 0.0
        delay = 0.0
        success_prob = 1.0
        for a, b in zip(path[:-1], path[1:]):
            if self.link_loss is not None:
                loss = float(self.link_loss[a, b])
                hop_delay = float(self.link_delay[a, b]) if self.link_delay is not None else 0.012
            else:
                loss = edge_loss_probability(self.distances[a, b], self.radius, self.random_loss_prob)
                hop_delay = 0.012 + 0.003 * self.distances[a, b] / self.radius
            success_prob *= 1.0 - loss
            delay += hop_delay + 0.006 * self.queues[a]
            self.queues[a] += 0.35
        return bool(self.rng.random() < success_prob), delay

    def run(self, router_name, model_bundle=None, state_collector=None):
        totals = StepMetrics()
        queue_samples = []
        route_cache = {}
        repair_cooldowns = {}
        sim_time = int(self.config["simulation_time"])
        future_states = None
        if router_name in {"oracle_stability", "oracle_qos"} or (
            router_name == "gwm_routing" and self.gwm_params.get("log_switch_outcomes", False)
        ) or (
            router_name == "dqn_next_hop" and self.gwm_params.get("log_dqn_switch_outcomes", False)
        ):
            future_env = deepcopy(self)
            future_states = []
            horizon = int(self.config["routing"].get("prediction_horizon", 1))
            for _ in range(sim_time + horizon + 1):
                future_states.append(future_env.state())
                future_env.step_mobility_only()
        for _t in range(sim_time):
            if state_collector is not None:
                state_collector.append(self.state())
            before_adj = self.adj.copy()
            step = StepMetrics()
            for flow in self.flows:
                packets = max(1, int(round(flow.packet_rate * self.dt)))
                for _ in range(packets):
                    step.generated += 1
                    if router_name == "per_packet_shortest":
                        route_cache.pop(flow.flow_id, None)
                    if repair_cooldowns.get(flow.flow_id, 0) > 0:
                        repair_cooldowns[flow.flow_id] -= 1
                        step.dropped += 1
                        step.routing_overhead += self.repair_overhead
                        continue
                    path = route_cache.get(flow.flow_id)
                    if path is not None and not all(self.adj[a, b] > 0 for a, b in zip(path[:-1], path[1:])):
                        step.route_breaks += 1
                        step.dropped += 1
                        step.routing_overhead += self.repair_overhead
                        repair_cooldowns[flow.flow_id] = self.repair_delay_steps
                        route_cache.pop(flow.flow_id, None)
                        continue
                    if path is None:
                        path = self._route_path(
                            router_name,
                            flow.source,
                            flow.destination,
                            model_bundle,
                            time_index=_t,
                            future_states=future_states,
                        )
                        if path is not None:
                            route_cache[flow.flow_id] = path
                    elif router_name == "gwm_routing":
                        path, checked, switched = self._maybe_preemptive_switch(
                            path,
                            model_bundle,
                            _t,
                            future_states=future_states,
                        )
                        if checked:
                            step.preemptive_checks += 1
                        if switched:
                            step.preemptive_switches += 1
                            step.routing_overhead += self.repair_overhead
                            route_cache[flow.flow_id] = path
                    elif router_name == "predictive_lifetime":
                        path, checked, switched = self._maybe_lifetime_preemptive_switch(path, _t)
                        if checked:
                            step.preemptive_checks += 1
                        if switched:
                            step.preemptive_switches += 1
                            step.routing_overhead += self.repair_overhead
                            route_cache[flow.flow_id] = path
                    elif router_name == "dqn_next_hop":
                        path, checked, switched = self._maybe_dqn_preemptive_switch(
                            path,
                            model_bundle,
                            _t,
                            future_states=future_states,
                        )
                        if checked:
                            step.preemptive_checks += 1
                        if switched:
                            step.preemptive_switches += 1
                            step.routing_overhead += self.repair_overhead
                            route_cache[flow.flow_id] = path
                    step.routing_overhead += 1 if path is None else len(path)
                    if path is None:
                        step.dropped += 1
                    else:
                        ok, delay = self._deliver_on_path(path)
                        if ok:
                            step.delivered += 1
                            step.delay_sum += delay
                            step.throughput_bytes += self.packet_size
                        else:
                            step.dropped += 1
            self.step_mobility_only()
            for flow_id, path in list(route_cache.items()):
                if any(before_adj[a, b] and not self.adj[a, b] for a, b in zip(path[:-1], path[1:])):
                    step.route_breaks += 1
                    repair_cooldowns[flow_id] = max(repair_cooldowns.get(flow_id, 0), self.repair_delay_steps)
                    route_cache.pop(flow_id, None)
            self.queues *= 0.72
            queue_samples.append(float(np.mean(self.queues)))
            for name in vars(step):
                setattr(totals, name, getattr(totals, name) + getattr(step, name))
        if state_collector is not None:
            state_collector.append(self.state())
        pdr = totals.delivered / max(totals.generated, 1)
        avg_delay = totals.delay_sum / max(totals.delivered, 1)
        return {
            "router": router_name,
            "seed": self.seed,
            "generated": totals.generated,
            "delivered": totals.delivered,
            "pdr": pdr,
            "avg_delay": avg_delay,
            "throughput_kbps": totals.throughput_bytes * 8.0 / max(sim_time, 1) / 1000.0,
            "route_breaks": totals.route_breaks,
            "routing_overhead": totals.routing_overhead,
            "preemptive_switches": totals.preemptive_switches,
            "preemptive_checks": totals.preemptive_checks,
            "avg_queue": float(np.mean(queue_samples)) if queue_samples else 0.0,
            "drop_rate": totals.dropped / max(totals.generated, 1),
        }

    def snapshot_features(self):
        density = float(self.adj.sum() / max(self.num_nodes * (self.num_nodes - 1), 1))
        return {
            "density": density,
            "avg_queue": float(np.mean(self.queues)),
            "avg_speed": float(np.mean(np.linalg.norm(self.velocities, axis=1))),
        }


def route_utility_label(state, next_state, src, dst, candidate):
    if state["adj"][src, candidate] == 0:
        return -2.0
    dest_dist = np.linalg.norm(state["positions"][candidate] - state["positions"][dst])
    progress = 1.0 - dest_dist / math.hypot(state["width"], state["height"])
    stable = float(next_state["adj"][src, candidate])
    try:
        import networkx as nx

        graph = nx.from_numpy_array(next_state["adj"])
        future_reachable = float(nx.has_path(graph, candidate, dst))
        future_hops = float(nx.shortest_path_length(graph, candidate, dst)) if future_reachable else state["adj"].shape[0]
    except Exception:
        future_reachable = stable
        future_hops = state["adj"].shape[0]
    hop_score = 1.0 - min(future_hops / max(state["adj"].shape[0], 1), 1.0)
    queue_penalty = float(state["queues"][candidate]) * 0.08
    return 0.8 * progress + 0.8 * stable + 0.6 * future_reachable + 0.4 * hop_score - queue_penalty


def _shortest_path_from_adj(adj, src, dst):
    import networkx as nx

    graph = nx.from_numpy_array(adj)
    try:
        return nx.shortest_path(graph, src, dst)
    except nx.NetworkXNoPath:
        return None


def evaluate_candidate_rollout(states, time_index, horizon, src, dst, candidate, queues=None):
    if not states or time_index >= len(states):
        return {"utility": -2.0, "pdr": 0.0, "delay": 1.0, "break_prob": 1.0, "queue": 0.0, "repair_loss": 1.0}
    state = states[time_index]
    candidate_path = [int(n) for n in candidate] if isinstance(candidate, (list, tuple, np.ndarray)) else None
    candidate = candidate_path[1] if candidate_path is not None and len(candidate_path) > 1 else int(candidate)
    if state["adj"][src, candidate] == 0:
        return {"utility": -2.0, "pdr": 0.0, "delay": 1.0, "break_prob": 1.0, "queue": 0.0, "repair_loss": 1.0}
    queues = state["queues"] if queues is None else queues
    if candidate_path is None:
        path = _shortest_path_from_adj(state["adj"], candidate, dst)
        full_path = [src] + path if path is not None else None
    else:
        full_path = candidate_path
    if full_path is None or len(full_path) < 2:
        return {
            "utility": -1.5,
            "pdr": 0.0,
            "delay": 1.0,
            "break_prob": 1.0,
            "queue": float(queues[candidate]) / 10.0,
            "repair_loss": 1.0,
        }
    pdr_values = []
    delay_values = []
    raw_delay_values = []
    break_events = []
    sim_queues = np.array(queues, dtype=np.float32).copy()
    queue_service_decay = 0.72
    queue_arrival_increment = 0.35
    for future_state in states[time_index : min(time_index + horizon, len(states) - 1)]:
        adj = future_state["adj"]
        distances = future_state["distances"]
        path_alive = all(adj[a, b] > 0 for a, b in zip(full_path[:-1], full_path[1:]))
        break_events.append(0.0 if path_alive else 1.0)
        if not path_alive:
            pdr_values.append(0.0)
            delay_values.append(1.0)
            continue
        success_prob = 1.0
        delay = 0.0
        for a, b in zip(full_path[:-1], full_path[1:]):
            dist_ratio = distances[a, b] / max(future_state["radius"], 1e-6)
            link_loss = future_state.get("link_loss")
            link_delay = future_state.get("link_delay")
            if link_loss is not None:
                loss = float(link_loss[a, b])
                transmit_time = float(link_delay[a, b]) if link_delay is not None else 0.012
            else:
                loss = min(max(0.02 + 0.20 * max(dist_ratio - 0.55, 0.0), 0.0), 0.9)
                transmit_time = 0.012 + 0.003 * dist_ratio
            success_prob *= 1.0 - loss
            service_wait = 0.006 * float(sim_queues[a])
            delay += transmit_time + service_wait
            sim_queues[a] += queue_arrival_increment
        pdr_values.append(success_prob)
        raw_delay_values.append(delay)
        delay_values.append(min(delay / 0.35, 1.0))
        sim_queues *= queue_service_decay
    pdr = float(np.mean(pdr_values)) if pdr_values else 0.0
    delay = float(np.mean(delay_values)) if delay_values else 1.0
    raw_delay = float(np.mean(raw_delay_values)) if raw_delay_values else 0.35
    break_prob = float(np.mean(break_events)) if break_events else 1.0
    queue = float(np.mean([sim_queues[n] for n in full_path[:-1]])) / 10.0 if len(full_path) > 1 else 0.0
    repair_steps = 2.0
    repair_overhead = 6.0
    if states and "repair_delay_steps" in state:
        repair_steps = float(state.get("repair_delay_steps", repair_steps))
        repair_overhead = float(state.get("repair_overhead", repair_overhead))
    repair_loss = min(break_prob * (repair_steps / max(float(horizon), 1.0) + repair_overhead / 30.0), 1.0)
    utility = (
        1.20 * pdr
        - 0.35 * delay
        - 0.45 * break_prob
        - 0.18 * repair_loss
        - 0.08 * queue
        - 0.02 * (len(full_path) - 1)
    )
    return {
        "utility": utility,
        "pdr": pdr,
        "delay": delay,
        "raw_delay": raw_delay,
        "break_prob": break_prob,
        "queue": queue,
        "repair_loss": repair_loss,
    }
