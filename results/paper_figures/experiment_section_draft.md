# Experiment Section Draft

## Experimental Setup

We evaluate the proposed direct-utility world-model routing method on ns-3-generated UAV/FANET traces. The strict holdout protocol uses seeds `420-429` for model and decision-classifier training, and seeds `430-449` for evaluation. Each reported main result uses 20 evaluation seeds.

The evaluated scenarios are:

- `calibrated`: moderate mobility and traffic pressure.
- `high_mobility`: higher UAV mobility and more frequent topology change.
- `high_load`: increased offered load and queue/repair pressure; finite-buffer congestion loss is not modeled.

The main method is `pwm_route`, a path-level world model that predicts future path utility and drives preemptive route switching through a decision-focused classifier.

## Baselines

We compare against:

- shortest-path routing
- link-lifetime routing
- MLP value routing
- MLP-Reg+PDS preemptive switching
- MLP-Reg hybrid routing

The MLP-Reg+PDS and MLP-Reg hybrid baselines are the strongest non-world-model baselines.

## Main Results

PWM-Route consistently improves over shortest-path and MLP value baselines. Against stronger MLP-Reg+PDS and MLP-Reg hybrid baselines, its advantage is small in the calibrated scenario, but statistically significant in the two pressure scenarios.

In high mobility, PWM-Route improves PDR over MLP-Reg+PDS by +0.00476 with 17 wins, 2 losses, and 1 tie across 20 paired seeds. In high load, PWM-Route improves PDR over MLP-Reg+PDS by +0.00485 with 18 wins, 1 loss, and 1 tie.

The result should be interpreted as a pressure-scenario gain rather than universal dominance across all regimes.

## Mechanism Analysis

The mechanism evidence shows that PWM-Route finds more beneficial preemptive switches under stress. In high mobility and high load, it produces higher cumulative future PDR gain and more positive counterfactual switches than MLP-Reg+PDS / MLP-Reg hybrid.

This supports the claim that the world model is useful because it predicts future path quality, rather than only reacting to current topology.

## Core Ablations

Two core ablations isolate the source of the gain:

- `no_preemptive`: disables anticipatory switching.
- `switch_gain_label`: replaces absolute future utility with switch-gain prediction.

PWM-Route beats both ablations on 20/20 paired seeds in high mobility and high load. In high load, it improves PDR by +0.0356 over no-preemptive and by +0.0216 over switch-gain labeling.

These ablations show that both anticipatory switching and absolute path-utility supervision are essential.

## Training Data Scaling

The training-data scaling experiment compares 2, 5, and 10 training seeds while keeping the 20 evaluation seeds fixed.

High mobility improves from train-2 to train-5 and then saturates. High load benefits strongly from the full 10-seed training set: train-10 beats train-2 and train-5 on 20/20 paired seeds.

This suggests that richer ns-3 training traces are especially important in congested and highly dynamic scenarios.

## Overhead-Reliability Tradeoff

The PWM-Route decision threshold provides operating points along a reliability--routing-cost curve. In high load, threshold 0.50 maximizes PDR, while threshold 0.70 substantially reduces switches and routing cost at the cost of lower PDR.

The method should therefore be presented as a configurable reliability--routing-cost tradeoff, not as a method that dominates every metric simultaneously.

## Model Screen

We screened larger plain GRU world models with hidden dimensions 256 and 320 on traffic-stress evaluation seeds `430-439`. Both larger variants underperformed the current hidden-160 model. We also screened a small temporal-attention model with hidden dimension 160. It was close to the GRU model in PDR and reduced delay/overhead, but did not improve the main PDR metric.

Future model improvement should therefore focus on edge-aware graph modeling or decision-objective changes, rather than increasing hidden dimension alone.

## Claim Boundary

The defensible claim is:

Direct-utility world-model routing improves packet delivery in difficult dynamic ns-3 UAV/FANET scenarios by predicting future path utility and enabling anticipatory route switching.

The current evidence does not support claiming universal dominance across all scenarios or all metrics, nor does it support claiming that the graph encoder is the source of the current gain.
