# 项目审核问题逐条处理报告

更新时间：2026-06-22

## 已完成

1. **仓库无法从零运行**：已修改 `.gitignore`，保留 `data/` 下三个源码文件；补充 `configs/small.yaml`、`scipy` 依赖和端到端 smoke 配置。
2. **AODV-like 与 shortest 重复**：已删除 `aodv_like/olsr_like/gpsr_like` 路由入口，统一使用 `Cached shortest`、`Per-packet shortest` 和 `Greedy geographic`。发布 CSV 已迁移到新 ID；旧名称只存在于发布迁移映射中，不再是可运行路由或论文标签。
3. **DQN 名称与实现不符**：方法、表格、图和结果说明统一改为 `MLP value`、`MLP-Reg+PDS` 和 `MLP-Reg hybrid`。代码新增 `train_mlp_value_regressor`，并明确其不是 TD/DQN。
4. **Torch 静默回退**：所有正式配置增加 `require_torch: true`；两个主训练入口会在 backend 不是 Torch 时立即失败。
5. **缺少 backend 证据**：新增 `model_backend_manifest.csv`，并在 paper-ready CSV 中增加 backend 字段。三个场景均具有直接 `torch_gru`、ensemble=2 运行证据，且 20 个 seed 与论文主结果逐项一致，最大 PDR 差值均为 0。
6. **ns-3 native 表述过强**：全文改为 ns-3-generated/trace-driven，并明确 PDR、delay、contention 来自生成器的 logistic link model，FlowMonitor 输出当前未参与回放。
7. **多重比较未校正**：统计脚本新增 Holm 校正，结果表增加 `wilcoxon_p_holm`。12 个主比较中 10 个在校正后显著；calibrated 对两个强 MLP 基线不显著。
8. **主方法无图编码器却使用 GWM/Graph 叙事**：论文方法名改为 `PWM-Route`，贡献限定为 path-level temporal world modeling，不再把增益归因于图编码器。
9. **routing overhead 不是控制报文开销**：论文和图轴改称 `simulator routing cost`，明确它由路径处理及固定 repair/switch penalty 构成，不代表控制包或字节数。
10. **traffic stress 不等于真实拥塞**：显示名改为 `High load`，明确该配置测试 offered load、queue delay 和 routing pressure，未实现 finite-buffer congestion loss。
11. **机制日志被误称为真实结果**：统一改称 five-step trace-based counterfactual outcomes，不再使用 `realized packet outcome` 表述。
12. **ns-3 种子脚本不完整**：新增 `ns3/generate_paper_traces.sh`，统一生成三个场景的 420--449 种子并自动验证。
13. **依赖和验证不足**：补充 `scipy`；新增单元测试验证 Holm 校正和非零队列采样；smoke 实验已完整通过。
14. **低 PDR 缺乏解释**：Discussion 明确 0.25--0.41 是 disruption-heavy 设计区间，并说明不同场景不能被解释为纯负载响应。
15. **论文与图表不同步**：重新生成全部 PDF/PNG 图、统计表和显示标签，并重新编译 `paper/main.pdf`。

## 已修代码，但历史主结果保留限制

16. **训练样本的 queue history 全零**：数据生成器新增默认 `traffic_replay` 模式，采样时真实执行流量并记录非零队列状态；测试已验证。为保证现有论文数字可复现，旧正式配置显式标记为 `mobility_only_legacy`，论文也披露这一限制。采用修复后队列轨迹的三场景主实验尚未重跑，因此当前论文不能声称增益来自学习到的队列动态。

## 未伪装成已完成的后续工作

17. **完整 AODV/OLSR/GPSR 协议栈和真实控制报文开销**：本轮通过删除错误协议标签和收缩结论消除了事实性错误，但没有实现完整协议栈。若论文需要直接宣称超过这些协议，必须在 ns-3 中新增原生协议对比并重跑。
18. **基于 FlowMonitor 的逐包结果回放**：当前已准确披露未使用 FlowMonitor；将机制标签升级为真实 packet-outcome 标签仍需新增数据接口和实验。

## 验证记录

- `python -m unittest discover -s tests -v`：2/2 通过。
- `configs/small.yaml` smoke：完整训练和 shortest/PWM-Route 评估通过，backend 为 `torch_gru`。
- calibrated/high-mobility/high-load provenance 均完成直接核对；三场景逐 seed 最大 PDR 差值均为 0。
- Holm 重算：10/12 主比较校正后显著。
- LaTeX：`paper/main.pdf` 编译成功，共 11 页；论文图由 Matplotlib PDF 后端重新生成。
