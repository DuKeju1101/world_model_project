# Experiment Section Draft

## Experimental Setup

We evaluate the proposed direct-utility world-model routing method on native ns-3 UAV/FANET traces. The strict holdout protocol uses seeds `420-429` for model and decision-classifier training, and seeds `430-449` for evaluation. Each reported main result uses 20 evaluation seeds.

The evaluated scenarios are:

- `calibrated`: moderate mobility and traffic pressure.
- `high_mobility`: higher UAV mobility and more frequent topology change.
- `traffic_stress`: high traffic load and stronger congestion/repair pressure.

The main method is `gwm_direct_utility`, a path-level world model that predicts future path utility and drives preemptive route switching through a decision-focused classifier.

## Baselines

We compare against:

- shortest-path routing
- link-lifetime routing
- DQN next-hop routing
- DQN+PDS preemptive switching
- DQN hybrid routing

The DQN+PDS and DQN hybrid baselines are the strongest non-GWM baselines.

## Main Results

The proposed GWM consistently improves over shortest-path and DQN next-hop baselines. Against stronger DQN+PDS and DQN hybrid baselines, the GWM advantage is small in the calibrated scenario, but statistically significant in the two pressure scenarios.

In high mobility, GWM improves PDR over DQN+PDS by +0.00476 with 17 wins, 2 losses, and 1 tie across 20 paired seeds. In traffic stress, GWM improves PDR over DQN+PDS by +0.00485 with 18 wins, 1 loss, and 1 tie.

The result should be interpreted as a pressure-scenario gain rather than universal dominance across all regimes.

## Mechanism Analysis

The mechanism evidence shows that GWM helps by discovering more beneficial preemptive route switches under stress. In high mobility and traffic stress, GWM produces higher cumulative future PDR gain and more successful switches than DQN+PDS / DQN hybrid.

This supports the claim that the world model is useful because it predicts future path quality, rather than only reacting to current topology.

## Core Ablations

Two core ablations isolate the source of the gain:

- `no_preemptive`: disables anticipatory switching.
- `switch_gain_label`: replaces absolute future utility with switch-gain prediction.

Direct-utility GWM beats both ablations on 20/20 paired seeds in high mobility and traffic stress. In traffic stress, direct-utility GWM improves PDR by +0.0356 over no-preemptive and by +0.0216 over switch-gain labeling.

These ablations show that both anticipatory switching and absolute path-utility supervision are essential.

## Training Data Scaling

The training-data scaling experiment compares 2, 5, and 10 training seeds while keeping the 20 evaluation seeds fixed.

High mobility improves from train-2 to train-5 and then saturates. Traffic stress benefits strongly from the full 10-seed training set: train-10 beats train-2 and train-5 on 20/20 paired seeds.

This suggests that richer ns-3 training traces are especially important in congested and highly dynamic scenarios.

## Overhead-Reliability Tradeoff

The GWM decision threshold provides operating points along a reliability-overhead curve. In traffic stress, threshold 0.50 maximizes PDR, while threshold 0.70 substantially reduces switches and overhead at the cost of lower PDR.

The method should therefore be presented as a configurable reliability-overhead tradeoff, not as a method that dominates every metric simultaneously.

## Model Screen

We screened larger plain GRU world models with hidden dimensions 256 and 320 on traffic-stress evaluation seeds `430-439`. Both larger variants underperformed the current hidden-160 model. We also screened a small temporal-attention model with hidden dimension 160. It was close to the GRU model in PDR and reduced delay/overhead, but did not improve the main PDR metric.

Future model improvement should therefore focus on edge-aware graph modeling or decision-objective changes, rather than increasing hidden dimension alone.

## Claim Boundary

The defensible claim is:

Direct-utility world-model routing improves packet delivery in difficult dynamic ns-3 UAV/FANET scenarios by predicting future path utility and enabling anticipatory route switching.

The current evidence does not support claiming universal dominance across all scenarios or all metrics, nor does it support claiming that the graph encoder is the source of the current gain.
