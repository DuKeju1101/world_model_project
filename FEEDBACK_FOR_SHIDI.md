# GWM-Routing 复核反馈（师兄独立验证版）

> 师兄把你的 per-seed 结果**独立重算**了一遍、加了多重比较校正、并审了代码打包。
> 下面分「好消息 / 新查出的问题 / 必改清单 / 叙事重构 / 修复骨架 / 下一步」。

---

## TL;DR

数据**没问题**，统计**比你以为的更稳**，但有几个「标签 + 打包」硬伤会在投稿时被审稿人一眼抓到。
先改 3 件事，再把叙事重心换一下，这篇就干净了。**核心方法本身是成立的，别慌。**

---

## Part 1 — 好消息（先吃定心丸）

1. **零编造。** 我把 `table_ad_hoc_networks_all_runs.csv` 的逐 seed 明细重算 mean PDR，和你 `table_main_20seed` 的 15 个数字**全部 100% 吻合**（误差 < 1e-6）。
2. **统计扛过多重比较校正。** 主对比族 12 个 paired Wilcoxon，加 Holm 校正后 **10 个仍显著（p_holm < 1e-3）**。高动态 / 高负载场景对 DQN+PDS、DQN hybrid 的赢面是真的、稳的，不是多重比较捡漏。死掉的只有 calibrated 那两个——而你本来就承认它们不显著。**直接在论文里写「Holm-corrected」，这是加分项。**
3. **你真正的硬核，被你自己埋没了。** 这两个 ablation 都是 20/20 全胜、效应大：
   - **anticipatory switching 是主机制**：关掉 preemptive，高动态 -1.4pp、高负载 -3.6pp。
   - **absolute-utility 标签 > switch-gain 标签**：换成 switch-gain，高动态掉到 0.246（**-3pp**）。
   → **这两个才是论文卖点。** 现在你的 headline 是「+0.5pp 打败 DQN+PDS」，那是最弱的一条，要换下来。

---

## Part 2 — 我们新查出的问题（比第一轮更硬，因为带证据）

### 🔴 P0-1　仓库当前跑不起来（BLOCKER）
`.gitignore` 里的 `data/` 一条，把**源码模块** `data/generate_dataset.py`（特征提取 + 世界模型样本生成的核心）一起排除了。
- `git ls-files` 显示 **data/ 一个文件都没被追踪**。
- **12 个实验脚本** `from data.generate_dataset import ...`（含 `run_small_experiment.py`）→ fresh clone 直接 `ModuleNotFoundError`。
- README 引用的 `configs/small.yaml` 也**不在仓库里**。
- **后果**：审稿人/任何人 clone 下来第一行就崩。复现性直接挂零。

### 🔴 P0-2　AODV-like 就是 shortest_path（seed 级坐实）
`simulator/routing_env.py:28` → `"aodv_like": shortest_path_next_hop`（和 shortest 同一个函数）。
- 我逐 seed 对比：三个场景**每个 seed 的 PDR 字节级完全相同**。OLSR-like 才是真不同（每包重算变体）。
- 即：你表里的「AODV-like」和「Shortest path」是**同一个东西列了两次**，而且都用全局邻接矩阵（零控制开销、瞬间全知拓扑），比真 AODV 强太多。Ad Hoc Networks 的审稿人是协议专家，这个会被秒抓。

### 🟠 P1-3　发表数字没有 backend 记录
`models/temporal_world_model.py` 在 torch 加载失败时会**静默退化**成 sklearn `MLPRegressor`（README 自己提过那台 Windows 机 c10.dll 加载失败）。但 `results/paper_figures/` 里**没有任何 `torch_gru` / `sklearn` 标记**，无法证明发表数字来自 GRU 而非 fallback。

### 🟠 P1-4　「DQN」不是 DQN（第一轮已提，复核确认）
`models/dqn_next_hop.py:32` 的 `train_dqn_q_regressor` 是 sklearn `MLPRegressor` 直接回归手工 utility 标签——无 Bellman / TD / Q-learning / reward / replay，docstring 自己写「deliberately simpler」。论文里十几处叫它「DQN+PDS / strong DQN-based policies / learned values」是**事实性误述**。
> 注意：你的 GWM 和这个 baseline **回归同一个标签**，所以真实对比是「5 帧 GRU vs 单帧 MLP」——这是个干净的时序消融，别包装成「打败 deep RL」。

### 🟠 P1-5　「ns-3 native」被高估
`ns3/scratch/uav-gwm-dataset.cc:119` 的 per-link PDR 是手写 sigmoid `LogisticPdr(snr,...)`，**不是 ns-3 实测丢包**；而且你装了 FlowMonitor 生成真实端到端投递 `flow_stats.csv` 却没用。ns-3 给的是真 mobility + SNR，但驱动路由的投递率是公式。论文要精确写成「ns-3-trace-driven 评估 + logistic 链路投递模型」。

---

## Part 3 — 必改清单（整合两轮，按优先级）

| 优先级 | 问题 | 改法 | 位置 |
|---|---|---|---|
| **P0** | 仓库跑不起来 | 把 3 个 .py 从 data/ 忽略里救出来；补 `configs/small.yaml` 或删 README 引用 | `.gitignore` |
| **P0** | AODV-like ≡ shortest | 删 aodv_like，**或**实现真·局部视野 AODV（带控制开销）；至少明说二者实现等价 | `routing_env.py:28` |
| **P0** | 「DQN」误述 | 全文+表+图改名「监督 value 回归 baseline (MLP-Reg)」，**或**真上 TD-DQN | `dqn_next_hop.py` + 全文 |
| **P1** | ns-3 表述 | 精确写「trace-driven + logistic 链路模型」，承认 FlowMonitor 未用 | §5/§7 |
| **P1** | backend 不可证 | 训练加 `assert backend=='torch_gru'`，把 backend 写进每个结果 CSV | `run_small_experiment.py:108` |
| **P1** | 核心增量小 | headline 换成下面 Part 4 的写法；calibrated 老实说不显著 | §6 |
| **P2** | GWM 命名 | 主模型无图编码器，改名 e.g. "Path-level World-Model Routing (PWM-Route)" | 全文 |
| **P2** | 多重比较 | 报告时写 "Holm-corrected"（你能扛过，是加分） | §5 |

---

## Part 4 — 叙事重构（提到台前 / 撤下）

**新 headline（推荐）**：
> GWM-direct 在高动态/高负载场景下**显著优于传统路由原则**（vs shortest/AODV-style +2.3~+4.0pp，Holm 校正后 p<1e-3），并优于单帧学习路由（+1.5~+3.5pp）。相对加了抢先切换的**同源学习 baseline**，提升边际但在压力场景稳定（Holm 后仍显著）。消融证明性能来自 **anticipatory switching + absolute-utility 监督**（两者均 20/20 全胜），而非模型容量。

**从台前撤下**：
- ❌ 把「+0.5pp 打败 DQN+PDS」当主卖点
- ❌ calibrated 场景对强 baseline 的优势（不显著）
- ❌ "Graph World Model"（主模型没用图）
- ❌ "deep RL / DQN" 标签

---

## Part 5 — 修复骨架（可直接抄）

**Fix 1 — gitignore 把源码救出来**
```gitignore
# 只忽略大数据，保留源码模块
data/*
!data/__init__.py
!data/generate_dataset.py
!data/validate_ns3_trace.py
```

**Fix 2 — 最省事的诚实改名**（本篇推荐，不用重跑）
全局把 `DQN+PDS → MLP-Reg+PDS`、`DQN hybrid → MLP-Reg hybrid`、`DQN next-hop → MLP value baseline`，方法节点明「监督回归 utility 标签的单帧 MLP，与世界模型共享训练标签，差异仅在时序建模与切换触发」。
> 若想保留「DQN」，就得真上 TD：`Q(s,a) ← r + γ·max_a' Q(s',a')` 在 trace MDP 上离线拟合（工作量大，列 future work 即可）。

**Fix 3 — 真·局部视野 AODV（让它区别于全局最短路）**
```python
# 关键差异：不给全局邻接矩阵；route discovery 付泛洪开销；坏路前继续用旧缓存
def aodv_local(state, src, dst, ttl=网络直径):
    if cache.get((src,dst)) and path_alive(cache[(src,dst)]):
        return cache[(src,dst)]          # 用旧路直到断
    overhead += flood_RREQ_cost(state)   # 真实控制开销计入 overhead
    path = bfs_with_ttl(local_view, src, dst, ttl)  # 受限视野，非全局
    cache[(src,dst)] = path
    return path
```

**Fix 4 — backend 断言 + 记录**（防 sklearn 静默 fallback）
```python
assert models[0].backend == "torch_gru", f"FALLBACK 了: {models[0].backend}"
pred_metrics["backend"] = models[0].backend   # 写进每个结果 CSV
```

---

## Part 6 — 下一步（≤3 条，别 scope creep）

1. **先做 P0 三条**（gitignore + 去重 AODV + DQN 改名）——零新实验，纯清理，但救回复现性和可信度。
2. **重报统计**：加 Holm-corrected p 值（你已经能过），把 ablation 两条提为主贡献。
3. **可选**：把一个场景的 PDR 调到更现实区间（0.7+），让差异更可读——或在文里论证为何选这个高损 stress 区间（现在全场 0.25~0.41，审稿人会问「为什么这么低」）。

---

## Part 7 — venue 裁决

- **做完 P0+P1 后**：可以投 Ad Hoc Networks，但叙事必须按 Part 4 重构、baseline 必须洗干净，否则协议审稿人风险高。
- **更稳的选择**：定位成诚实的 application paper（path-level world-model routing），降到偏 networking-ML 的刊（如 Computer Communications / Connection Science）更稳，desk-reject 风险小。
- **不要**：在 baseline 还叫「DQN/AODV」、仓库还跑不起来的状态下硬投——这是 desk-reject / major-revision 的高发组合。

---

*复核方法：逐 seed 重算 + Holm 校正脚本见 `AUDIT_phaseA_stats.py`；代码审计覆盖 simulator/routing/models/ns3/configs/manuscript 全部核心文件。原始 ns-3 trace 与模型权重未在仓库（gitignore），故未做 ns-3 数字的端到端复现，只做了静态审计 + 逻辑审查。*
