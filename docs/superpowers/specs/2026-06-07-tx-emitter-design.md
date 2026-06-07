## TX Emitter Design — 2026-06-07

目标：实现发端中等保真模块化仿真，优先验证 Tx pre-emphasis 与 DAC 频响对频谱/星座/BER 的影响。

高层架构：
- PRBS -> Mapper -> RRC -> TxPreemphasis -> DACModel -> IQ Modulator -> Channel

第一个里程碑（已批准）：
- 实现 `PRBS` 驱动（使用现有 `tx/prbs.py`）。
- 实现 `TxPreemphasis`（频域逆 DAC 响应的乘积）。
- 实现 `DACModel`（单极点低通或指定阶数）。
- 将两者集成到 `main.py` 的发射链路，并输出 PSD/星座/BER 以便验证。

文件组织（第一阶段变更）：
- `tx/preemphasis.py` — 提供频域预均衡工具函数 `apply_preemphasis_freq`。
- `tx/dac.py` — 提供 `apply_dac_model` 来模拟 DAC 低通频响。
- `main.py` — 集成并提供快速端到端运行脚本（仅修改，不自动提交 git）。

验证：在无噪声与有噪声下分别查看 PSD 和星座图，观察加入/关闭 pre-emphasis 与 DACModel 的差异。记录 BER 曲线用于后续对比。

提交策略：在你本地验证并批准后，我会根据需要帮助你创建并提交 git 提交。
