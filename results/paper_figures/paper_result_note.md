# Paper Result Note: PWM-Route on ns-3-Generated Traces

## Current Main Claim

The current strongest method is `pwm_route`, with direct path-utility ranking and decision-focused preemptive switching. Under the strict holdout protocol, it consistently beats shortest-path and MLP value baselines, and it significantly outperforms MLP-Reg+PDS / MLP-Reg hybrid in the high-mobility and high-load scenarios.

## 20-Seed Main Results

| Scenario | PWM-Route PDR | MLP-Reg+PDS PDR | MLP-Reg hybrid PDR | Shortest PDR |
|---|---:|---:|---:|---:|
| Calibrated | 0.3556 | 0.3548 | 0.3538 | 0.3219 |
| High mobility | 0.2762 | 0.2714 | 0.2706 | 0.2532 |
| High load | 0.4094 | 0.4046 | 0.4041 | 0.3696 |

## Present-State Routing Heuristics

The controlled replay comparison includes the following present-state heuristics:

- `cached_shortest`: globally computed shortest path cached until break.
- `per_packet_shortest`: shortest path recomputed for each packet.
- `greedy_geographic`: greedy forwarding without perimeter recovery.

| Scenario | PWM-Route | Cached shortest | Per-packet shortest | Greedy geographic |
|---|---:|---:|---:|---:|
| Calibrated | 0.3556 | 0.3219 | 0.3165 | 0.2790 |
| High mobility | 0.2762 | 0.2532 | 0.2517 | 0.2102 |
| High load | 0.4094 | 0.3696 | 0.3593 | 0.3122 |

PWM-Route beats Cached shortest, Per-packet shortest, and Greedy geographic on 20/20 paired seeds in all three scenarios. These are controlled heuristics, not AODV, OLSR, or GPSR protocol-stack implementations.

## Statistical Interpretation

PWM-Route's improvement over MLP-Reg+PDS is not statistically meaningful in the calibrated scenario (Holm-adjusted `p=0.896`, 9 wins / 9 losses / 2 ties). This scenario should be treated as a low-pressure setting where several predictive policies behave similarly.

In high mobility, PWM-Route is stronger than MLP-Reg+PDS by +0.00476 PDR with 17 wins / 2 losses / 1 tie (Holm-adjusted `p=0.000878`), and stronger than MLP-Reg hybrid by +0.00561 PDR with 18 wins / 1 loss / 1 tie (adjusted `p=0.000773`).

In high load, PWM-Route is stronger than MLP-Reg+PDS by +0.00485 PDR with 18 wins / 1 loss / 1 tie (Holm-adjusted `p=0.000773`), and stronger than MLP-Reg hybrid by +0.00532 PDR with 20 wins / 0 losses (adjusted `p=0.000023`).

## Mechanism Evidence

The mechanism evidence supports the story that PWM-Route helps by discovering more beneficial preemptive switches under stress. In high mobility and high load, PWM-Route produces more positive counterfactual switches and higher cumulative future PDR gain than MLP-Reg+PDS / MLP-Reg hybrid.

The tradeoff is that PWM-Route uses higher simulator routing cost and, in high load, higher delay than MLP-Reg+PDS. The paper presents this as a reliability-versus-routing-cost tradeoff.

## Decision Classifier Ablation

A same-protocol ablation was added for `decision_replace_050` versus `base_no_decision`.

| Scenario | No decision classifier PDR | Decision classifier PDR | Paired delta |
|---|---:|---:|---:|
| High mobility | 0.2752 | 0.2762 | +0.0010 |
| High load | 0.4044 | 0.4094 | +0.0050 |

The decision classifier is decisive in high load: it wins on 20/20 seeds (`Wilcoxon p=0.000088`) and also reduces delay by about 0.00695 while increasing switching/overhead. In high mobility, the gain is small and not significant, so this ablation should be framed as "critical under high load" rather than universally dominant.

## Core PWM-Route Ablations

Two same-protocol 20-seed ablations were added for the pressure scenarios.

| Scenario | Main PWM-Route | No preemptive switching | Switch-gain label |
|---|---:|---:|---:|
| High mobility | 0.2762 | 0.2623 | 0.2460 |
| High load | 0.4094 | 0.3739 | 0.3878 |

PWM-Route beats no-preemptive on 20/20 seeds in both scenarios. The paired PDR gain is +0.0139 in high mobility and +0.0356 in high load. This strongly supports the claim that anticipatory switching is a core source of the method's advantage.

PWM-Route also beats the switch-gain-label variant on 20/20 seeds in both scenarios. The paired PDR gain is +0.0302 in high mobility and +0.0216 in high load. This supports the current label design: predicting absolute path utility is more reliable than directly predicting switch gain under these ns-3-generated traces.

## Training Data Scaling

A 2/5/10 training-seed scaling curve was added for the two pressure scenarios while keeping the 20 evaluation seeds fixed.

| Scenario | Train 2 | Train 5 | Train 10 |
|---|---:|---:|---:|
| High mobility | 0.2706 | 0.2752 | 0.2762 |
| High load | 0.3953 | 0.3928 | 0.4094 |

In high mobility, performance improves from 2 to 5 seeds and then saturates near 10 seeds. In high load, the full 10-seed training set is clearly better than both smaller training sets: +0.0142 PDR over train-2 and +0.0167 over train-5, with 20/20 seed wins in both paired comparisons. This supports the claim that the world model benefits from richer ns-3 training traces, especially under traffic pressure.

## Overhead-Aware Operating Points

The decision threshold scan includes three operating points for all scenarios. In high load, raising the threshold from 0.50 to 0.70 reduces average switches from 406.4 to 115.6 and simulator routing cost from 43994.7 to 42456.0, while PDR drops from 0.4094 to 0.3969. The aggressive PWM-Route setting maximizes delivery, while conservative thresholds reduce routing activity.

## Model Screen

A conservative traffic-stress-only model screen was run on evaluation seeds `430-439`.

| Model | PDR |
|---|---:|
| GRU hidden 160 | 0.4114 |
| GRU hidden 256 | 0.4039 |
| GRU hidden 320 | 0.4039 |
| Temporal attention hidden 160 | 0.4109 |

Both larger GRU variants lose to the current hidden-160 model on 0/10 paired seeds. The temporal-attention variant is close in PDR but still slightly lower than the current GRU model; it does reduce delay, breaks, overhead, and switches in this 10-seed screen. This suggests that the current limitation is not simple model capacity. Temporal attention may be useful as a lower-overhead operating variant, but it should not replace the main model unless it is further improved.

## Current Limitation

The advantage is stable but not overwhelming. The supported framing is that PWM-Route improves delivery reliability in difficult dynamic ns-3-generated scenarios, with counterfactual mechanism evidence showing better anticipatory switching.

## Next Experiments

1. If model improvement is still desired, test edge-aware temporal graph modeling or decision-objective changes; plain larger GRUs and the current small temporal-attention variant do not improve main PDR.
2. Extend high load to 30 or 50 seeds only if tighter confidence intervals are needed.
3. Keep graph encoder claims conservative unless a stronger graph model beats the current no-graph direct-utility model.
