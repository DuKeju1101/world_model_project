import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from analysis.compute_paper_stats import holm_adjust
from simulator.routing_env import RoutingEnv


ROOT = Path(__file__).resolve().parents[1]


class ReproducibilityTests(unittest.TestCase):
    def test_holm_adjustment_preserves_order_and_monotonicity(self):
        raw = pd.Series([0.04, 0.001, 0.02, 0.9])
        adjusted = holm_adjust(raw)
        self.assertTrue(np.all(adjusted >= raw))
        ordered = adjusted.iloc[np.argsort(raw.to_numpy())].to_numpy()
        self.assertTrue(np.all(np.diff(ordered) >= -1e-12))

    def test_traffic_replay_collects_nonzero_queue_states(self):
        with (ROOT / "configs" / "small.yaml").open("r", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        config["simulation_time"] = 6
        states = []
        env = RoutingEnv(config, seed=11)
        env.run("shortest_path", state_collector=states)
        self.assertEqual(len(states), 7)
        self.assertTrue(any(float(np.max(state["queues"])) > 0.0 for state in states[1:]))


if __name__ == "__main__":
    unittest.main()
