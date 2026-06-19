# Experiment Design Summary

The source design asks for a staged GWM-Routing study:

1. Build a controllable Python UAV ad hoc simulator first.
2. Validate small-scale trends before large-scale claims.
3. Generate graph sequence data with node, edge, flow, action, and future QoS labels.
4. Train an action-conditioned graph world model.
5. Use imagined candidate evaluation for next-hop planning.
6. Compare against shortest path, GPSR-like, and link-lifetime routing first.
7. Export reproducible CSV metrics and plots for every experiment round.

This project implements the first small-scale pass.
