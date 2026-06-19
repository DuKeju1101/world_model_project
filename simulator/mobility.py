import numpy as np


def init_random_waypoint(rng, num_nodes, width, height, speed_min, speed_max):
    positions = rng.uniform([0.0, 0.0], [width, height], size=(num_nodes, 2))
    targets = rng.uniform([0.0, 0.0], [width, height], size=(num_nodes, 2))
    speeds = rng.uniform(speed_min, speed_max, size=num_nodes)
    return positions, targets, speeds


def update_random_waypoint(rng, positions, targets, speeds, width, height, dt):
    delta = targets - positions
    dist = np.linalg.norm(delta, axis=1)
    reached = dist < np.maximum(1.0, speeds * dt)
    if reached.any():
        targets[reached] = rng.uniform([0.0, 0.0], [width, height], size=(reached.sum(), 2))
        delta = targets - positions
        dist = np.linalg.norm(delta, axis=1)

    direction = np.divide(delta, dist[:, None] + 1e-9)
    velocities = direction * speeds[:, None]
    positions = positions + velocities * dt
    positions[:, 0] = np.clip(positions[:, 0], 0.0, width)
    positions[:, 1] = np.clip(positions[:, 1], 0.0, height)
    return positions, targets, velocities
