# 实验章节中文初稿

## 5. Experimental Setup

### 5.1 ns-3 Trace-Based Evaluation

为了避免仅在简化 Python 仿真中验证方法，本文使用 ns-3 生成的 UAV/FANET trace 进行路由评估。每个 trace 包含 UAV 节点动态移动、链路质量变化、丢包、拥塞、路径断裂以及路由修复代价等信息。与静态拓扑或理想链路模型相比，ns-3 trace 能更真实地反映动态无线网络中链路质量退化、突发流量和 route repair 对端到端投递性能的影响。

本文采用 strict holdout 评估协议。world model 和 preemptive decision classifier 只在 seeds `420-429` 上训练，所有最终指标均在未见过的 seeds `430-449` 上评估。每个主要场景包含 20 个 evaluation seeds。

### 5.2 Scenarios

本文评估三个 ns-3 场景：

- `calibrated`：中等移动速度和中等流量压力，用于检验普通动态场景下的表现。
- `high_mobility`：更高 UAV 移动速度，拓扑变化更频繁，用于检验高机动条件下的路径预测能力。
- `traffic_stress`：更高流量负载和更强拥塞压力，用于检验 world model 在 route break、repair loss 和队列压力更明显时的收益。

这三个场景对应从低压力到高压力的逐步增强。本文不假设 world model 在所有场景中都显著优于传统方法，而是重点验证其是否在动态压力更高的场景中体现优势。

### 5.3 Baselines

本文比较以下方法：

- AODV-like：按需发现 shortest path，并缓存路径直到断路。
- OLSR-like：主动式 shortest path 刷新，模拟 proactive link-state routing。
- GPSR-like：基于节点位置的 greedy geographic forwarding。
- Shortest path：基于当前拓扑选择最短路径。
- Link lifetime：倾向选择预测链路寿命更长的路径。
- DQN next-hop：基于 DQN 的 next-hop 路由 baseline。
- DQN+PDS：带 predictive/preemptive switching 的 DQN baseline。
- DQN hybrid：结合 DQN 与启发式修正的强 baseline。
- GWM-direct：本文主方法，使用 path-level world model 预测候选路径 future utility，并通过 decision-focused preemptive switching 进行路径切换。

其中 AODV-like、OLSR-like 和 GPSR-like 用于覆盖传统 ad hoc routing protocol 风格的对比；DQN+PDS 和 DQN hybrid 是本文最强的学习型非 GWM baseline。

### 5.4 Metrics

本文报告以下指标：

- Packet Delivery Ratio, PDR：成功投递数据包比例，是主要优化指标。
- Average delay：成功投递数据包的平均端到端延迟。
- Route breaks：路径断裂次数。
- Routing overhead：路由控制开销。
- Preemptive switches：提前切换次数。

为了避免只比较均值，本文同时报告 paired seed-level delta、wins/losses/ties、95% confidence interval 和 Wilcoxon signed-rank test。

## 6. Results

### 6.1 Main Results

主结果表明，GWM-direct 在所有场景中均明显优于 AODV-like、OLSR-like、GPSR-like、shortest path 和 DQN next-hop。相对传统协议风格 baseline，GWM-direct 在三个场景中均取得 20/20 paired seeds 全胜。

在 calibrated 场景中，GWM-direct 与 DQN+PDS/DQN hybrid 的差距很小，优势不显著；这说明在低压力场景中，强预测式 baseline 已经足够有效，world model 的额外收益有限。

在 high_mobility 场景中，GWM-direct 相比 DQN+PDS 的 PDR 提升为 `+0.00476`，20 个 paired seeds 中取得 17 胜、2 负、1 平，Wilcoxon p-value 为 `0.000293`。相比 DQN hybrid，GWM-direct 提升 `+0.00561`，取得 18 胜、1 负、1 平。

在 traffic_stress 场景中，GWM-direct 相比 DQN+PDS 的 PDR 提升为 `+0.00485`，取得 18 胜、1 负、1 平；相比 DQN hybrid 提升 `+0.00532`，取得 20 胜、0 负。该结果说明，在高流量和高修复压力场景下，显式预测 future path utility 能为路由决策带来稳定收益。

因此，本文主结论不是 GWM 在所有场景、所有指标上压倒性领先，而是 GWM 在高动态、高压力场景中能稳定提升投递可靠性。

### 6.2 Mechanism Evidence

为了分析 GWM 为什么有效，本文统计了每次 preemptive switch 之后未来窗口内的 PDR gain、break reduction、switch success rate 和 cumulative future PDR gain。

结果显示，GWM 的优势并不是来自每一次切换都减少断路，而是来自在压力场景中发现更多有收益的提前切换机会。与 DQN+PDS/DQN hybrid 相比，GWM 在 high_mobility 和 traffic_stress 中产生更多 successful switches，并获得更高的 cumulative future PDR gain。

这支持本文的机制解释：world model 通过预测候选路径未来质量，使路由器能够在当前路径尚未断裂前主动切换到未来收益更高的路径。

### 6.3 Core Ablations

本文进一步通过核心消融验证方法设计的必要性。

第一，`no_preemptive` 消融关闭提前切换机制。结果显示，GWM-direct 在 high_mobility 和 traffic_stress 中均以 20/20 seeds 全胜。high_mobility 中 PDR 从 `0.2623` 提升到 `0.2762`；traffic_stress 中从 `0.3739` 提升到 `0.4094`。这说明 anticipatory switching 是方法收益的核心来源。

第二，`switch_gain_label` 消融将 absolute future utility label 替换为 switch-gain label。GWM-direct 同样在两个压力场景中均以 20/20 seeds 全胜。high_mobility 中 PDR 从 `0.2460` 提升到 `0.2762`；traffic_stress 中从 `0.3878` 提升到 `0.4094`。这说明直接预测候选路径未来绝对效用比预测相对 switch gain 更稳定。

第三，decision classifier 消融显示，在 traffic_stress 场景中，decision-focused switching classifier 将 PDR 从 `0.4044` 提升到 `0.4094`，20/20 seeds 全胜，并降低平均 delay。这说明 decision classifier 在高流量压力场景中对识别有效切换具有重要作用。

### 6.4 Training Data Scaling

本文比较了 2、5、10 个 training seeds 对 GWM 性能的影响，evaluation seeds 固定为 `430-449`。

在 high_mobility 中，PDR 从 train-2 的 `0.2706` 提升到 train-5 的 `0.2752`，再到 train-10 的 `0.2762`，表现出先提升后接近饱和的趋势。

在 traffic_stress 中，train-10 明显优于 train-2 和 train-5。train-10 PDR 为 `0.4094`，而 train-2 为 `0.3953`，train-5 为 `0.3928`；paired comparison 中 train-10 对 train-2/train-5 均取得 20/20 seeds 全胜。该结果说明，压力场景下 world model 更依赖丰富的 ns-3 动态训练数据。

### 6.5 Overhead-Reliability Tradeoff

GWM-direct 的主要代价是更多 preemptive switches 和 routing overhead。为分析该权衡，本文扫描 decision threshold `0.50`、`0.65`、`0.70`。

在 traffic_stress 中，threshold `0.50` 获得最高 PDR `0.4094`，对应 switches `406.4` 和 overhead `43994.7`。当 threshold 提高到 `0.70` 时，switches 降至 `115.6`，overhead 降至 `42456.0`，但 PDR 降至 `0.3969`。

这说明本文方法不是在所有指标上同时占优，而是提供了一个可调的 reliability-overhead operating curve。激进阈值适合追求高投递率的场景，保守阈值适合控制开销更重要的场景。

### 6.6 Model Screen

为了判断当前性能是否受限于模型容量，本文在 traffic_stress 的 evaluation seeds `430-439` 上筛选了更大的 GRU world model 和 temporal attention world model。

结果显示，GRU hidden 160 的 PDR 为 `0.4114`，GRU hidden 256 和 320 均约为 `0.4039`，均低于当前主模型。temporal attention hidden 160 的 PDR 为 `0.4109`，接近但仍略低于 GRU hidden 160；不过 attention 版本减少了 delay、break、overhead 和 switches。

因此，当前瓶颈不是简单模型容量。后续若继续提升模型，应优先考虑 edge-aware temporal graph modeling 或 decision-objective 改进，而不是单纯增大 GRU hidden dimension。

## 7. Discussion

实验结果表明，world model 的优势主要出现在高动态和高流量压力场景。在 calibrated 场景中，传统预测式 baseline 已经能够较好处理网络变化，因此 GWM 的额外收益不显著。该现象说明 world model 并非无条件优于所有路由方法，而是在未来风险、route repair loss 和队列压力更明显时更有价值。

本文方法的另一个重要边界是 overhead。GWM 通过更多提前切换提升投递可靠性，因此会带来额外控制开销。threshold scan 表明该开销可以通过 decision threshold 调节。

最后，虽然项目最初目标包含 graph world model，但当前最强结果来自 path-level no-graph direct-utility world model。因此论文表述应强调 world-model routing framework 和 future path utility prediction，而不应过度声称 graph encoder 是当前性能来源。
