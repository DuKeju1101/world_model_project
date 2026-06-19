import numpy as np
import pandas as pd
from pathlib import Path


def _resolve_trace_dir(config, seed):
    comm = config.get("communication", {})
    trace_dir = comm.get("ns3_trace_dir") or comm.get("trace_dir")
    if not trace_dir:
        return None
    text = str(trace_dir).format(seed=int(seed))
    path = Path(text)
    if path.exists():
        return path
    seed_path = path / f"seed_{int(seed)}"
    if seed_path.exists():
        return seed_path
    return path


class CsvNs3TraceProvider:
    """Replay native ns-3 generated mobility and link metric CSV files."""

    def __init__(self, config, seed):
        self.trace_dir = _resolve_trace_dir(config, seed)
        if self.trace_dir is None:
            raise ValueError("communication.ns3_trace_dir is required for native ns-3 trace replay.")
        mobility_path = self.trace_dir / "mobility.csv"
        links_path = self.trace_dir / "links.csv"
        if not mobility_path.exists() or not links_path.exists():
            raise FileNotFoundError(
                f"Expected ns-3 trace files at {mobility_path} and {links_path}. "
                "Run the ns-3 scratch/uav-gwm-dataset program first."
            )
        self.num_nodes = int(config["num_nodes"])
        self.radius = float(config["communication"].get("radius", 300.0))
        self.pdr_threshold = float(config["communication"].get("ns3_native", {}).get("pdr_threshold", 0.35))
        self._mobility = self._load_mobility(mobility_path)
        self._links = self._load_links(links_path)

    def _load_mobility(self, path):
        df = pd.read_csv(path)
        required = {"time", "node", "x", "y", "vx", "vy"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frames = {}
        for time_value, group in df.groupby("time"):
            pos = np.zeros((self.num_nodes, 2), dtype=np.float32)
            vel = np.zeros((self.num_nodes, 2), dtype=np.float32)
            for row in group.itertuples(index=False):
                node = int(row.node)
                if 0 <= node < self.num_nodes:
                    pos[node] = [float(row.x), float(row.y)]
                    vel[node] = [float(row.vx), float(row.vy)]
            frames[int(round(float(time_value)))] = (pos, vel)
        return frames

    def _load_links(self, path):
        df = pd.read_csv(path)
        required = {"time", "src", "dst", "distance", "pdr", "delay", "reachable"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"{path} is missing columns: {sorted(missing)}")
        frames = {}
        for time_value, group in df.groupby("time"):
            pdr = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
            delay = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
            distances = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
            reachable = np.zeros((self.num_nodes, self.num_nodes), dtype=np.int32)
            contention = np.zeros((self.num_nodes, self.num_nodes), dtype=np.float32)
            for row in group.itertuples(index=False):
                src = int(row.src)
                dst = int(row.dst)
                if 0 <= src < self.num_nodes and 0 <= dst < self.num_nodes:
                    pdr[src, dst] = float(row.pdr)
                    delay[src, dst] = float(row.delay)
                    distances[src, dst] = float(row.distance)
                    reachable[src, dst] = int(row.reachable)
                    if hasattr(row, "contention"):
                        contention[src, dst] = float(row.contention)
            np.fill_diagonal(pdr, 0.0)
            np.fill_diagonal(delay, 0.0)
            np.fill_diagonal(distances, 0.0)
            np.fill_diagonal(reachable, 0)
            frames[int(round(float(time_value)))] = {
                "link_pdr": pdr,
                "link_loss": 1.0 - pdr,
                "link_delay": delay,
                "distances": distances,
                "adj": reachable,
                "contention": contention,
            }
        return frames

    def _nearest_key(self, frames, time_index):
        if int(time_index) in frames:
            return int(time_index)
        if not frames:
            raise RuntimeError(f"No ns-3 trace frames were loaded from {self.trace_dir}")
        return min(frames, key=lambda key: abs(key - int(time_index)))

    def snapshot(self, time_index):
        key = self._nearest_key(self._mobility, time_index)
        pos, vel = self._mobility[key]
        return pos.copy(), vel.copy()

    def metrics(self, positions, velocities, queues, distances, time_index):
        key = self._nearest_key(self._links, time_index)
        frame = self._links[key]
        return {
            "adj": frame["adj"].copy(),
            "link_pdr": frame["link_pdr"].copy(),
            "link_loss": frame["link_loss"].copy(),
            "link_delay": frame["link_delay"].copy(),
            "contention": frame["contention"].copy(),
            "distances": frame["distances"].copy(),
        }


class Ns3LikeTraceProvider:
    """Deterministic ns-3-style link metric provider for pilot experiments.

    This is a local pilot substitute used when native ns-3 is unavailable. It
    exposes the same kind of per-link traces we would import from ns-3:
    reachability, PDR, MAC/service delay, and contention.
    """

    def __init__(self, config, seed):
        comm = config.get("communication", {})
        pilot = comm.get("ns3_pilot", {}) or {}
        self.radius = float(comm.get("radius", 300.0))
        self.pdr_threshold = float(pilot.get("pdr_threshold", 0.42))
        self.max_range_factor = float(pilot.get("max_range_factor", 1.35))
        self.shadow_sigma = float(pilot.get("shadow_sigma", 5.5))
        self.fading_sigma = float(pilot.get("fading_sigma", 2.0))
        self.snr_base = float(pilot.get("snr_base", 17.0))
        self.path_loss_weight = float(pilot.get("path_loss_weight", 11.0))
        self.contention_weight = float(pilot.get("contention_weight", 0.16))
        self.mobility_penalty = float(pilot.get("mobility_penalty", 0.22))
        self.asymmetry = float(pilot.get("asymmetry", 0.06))
        self.seed = int(seed) + int(pilot.get("seed_offset", 1701))

    def _edge_noise(self, n, t):
        ids = np.arange(n, dtype=np.float32)
        pair = ids[:, None] * 37.0 + ids[None, :] * 17.0 + float(self.seed) * 0.13
        slow = np.sin(0.071 * float(t) + pair) + 0.5 * np.sin(0.019 * float(t) + pair * 0.37)
        fast = np.sin(0.53 * float(t) + pair * 1.91)
        shadow = self.shadow_sigma * slow / 1.5
        fading = self.fading_sigma * fast
        return shadow + fading

    def metrics(self, positions, velocities, queues, distances, time_index):
        n = int(distances.shape[0])
        dist_ratio = distances / max(self.radius, 1e-6)
        rel_vel = velocities[:, None, :] - velocities[None, :, :]
        rel_speed = np.linalg.norm(rel_vel, axis=-1) / 40.0
        density = (distances <= self.radius).sum(axis=1) / max(n - 1, 1)
        contention = density[:, None] + density[None, :]
        queue_pressure = (queues[:, None] + queues[None, :]) / 20.0

        # A compact PHY/MAC surrogate: path loss plus shadowing/fading,
        # contention and relative motion. Values are intentionally nonlinear
        # so shortest-hop distance is no longer a sufficient oracle.
        snr_margin = (
            self.snr_base
            - self.path_loss_weight * dist_ratio
            - self._edge_noise(n, time_index)
            - 7.5 * self.contention_weight * contention
            - 5.0 * self.mobility_penalty * rel_speed
            - 3.0 * queue_pressure
        )
        pdr = 1.0 / (1.0 + np.exp(-0.42 * snr_margin))
        asym = self.asymmetry * np.sin((np.arange(n)[:, None] + 1) * 0.7 + (np.arange(n)[None, :] + 3) * 1.3)
        pdr = np.clip(pdr + asym, 0.0, 0.995)
        np.fill_diagonal(pdr, 0.0)

        bidirectional_pdr = np.minimum(pdr, pdr.T)
        adj = ((bidirectional_pdr >= self.pdr_threshold) & (dist_ratio <= self.max_range_factor)).astype(np.int32)
        np.fill_diagonal(adj, 0)

        retransmits = 1.0 / np.clip(pdr, 0.05, 1.0)
        mac_delay = (
            0.008
            + 0.005 * retransmits
            + 0.010 * contention
            + 0.004 * queue_pressure
            + 0.004 * np.clip(dist_ratio, 0.0, 1.5)
        )
        mac_delay = np.clip(mac_delay, 0.0, 0.45)
        np.fill_diagonal(mac_delay, 0.0)
        return {
            "adj": adj,
            "link_pdr": pdr.astype(np.float32),
            "link_loss": (1.0 - pdr).astype(np.float32),
            "link_delay": mac_delay.astype(np.float32),
            "contention": contention.astype(np.float32),
        }
