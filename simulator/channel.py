import numpy as np


def distance_matrix(positions):
    diff = positions[:, None, :] - positions[None, :, :]
    return np.linalg.norm(diff, axis=-1)


def adjacency_from_distance(distances, radius):
    adj = (distances <= radius).astype(np.int32)
    np.fill_diagonal(adj, 0)
    return adj


def edge_loss_probability(distance, radius, random_loss_prob):
    load = np.clip(distance / max(radius, 1e-6), 0.0, 1.0)
    return np.clip(random_loss_prob + 0.18 * load * load, 0.0, 0.9)


def link_lifetime_seconds(pos_i, vel_i, pos_j, vel_j, radius):
    rel_pos = pos_j - pos_i
    rel_vel = vel_j - vel_i
    a = float(np.dot(rel_vel, rel_vel))
    b = 2.0 * float(np.dot(rel_pos, rel_vel))
    c = float(np.dot(rel_pos, rel_pos) - radius * radius)
    if a < 1e-9:
        return 999.0 if c <= 0 else 0.0
    disc = b * b - 4.0 * a * c
    if disc < 0:
        return 999.0 if c <= 0 else 0.0
    roots = [(-b - disc**0.5) / (2.0 * a), (-b + disc**0.5) / (2.0 * a)]
    future = [r for r in roots if r >= 0]
    return max(future) if future else 0.0
