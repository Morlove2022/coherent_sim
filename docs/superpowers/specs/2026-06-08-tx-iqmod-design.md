## TX IQ Modulator Design — 2026-06-08

目标：实现并验证发端的 `IQModulator` 模块，模拟光载波上载（基带->光场）、激光器相位噪声（线宽）、以及可选的频偏与 IQ 不平衡，便于评估相位噪声与频偏对频谱、星座与 BER 的影响。

范围（第一阶段）
- 实现 `tx/iq_modulator.py`：包含相位噪声生成与上载函数。
- 添加单元测试 `tests/test_iq_modulator.py`：验证相位噪声统计、频偏造成的频谱偏移、IQ 不平衡对星座的影响。
- 在 `main.py` 添加可选路径以在发射链路中调用 `IQModulator`（默认不开启，以便回归测试）。
- 集成测试：端到端短链路（打开/关闭相位噪声与频偏）并记录 PSD/星座/BER。

设计要点
- 接口与数据类型：
  - 输入：基带复数时域信号（I + jQ），采样率 `fs`（Hz），参数字典 `params`。
  - 输出：复数的光场信号 E_out(t) = (I(t) + jQ(t)) * exp(j*(2π f_offset t + phi(t)))，与采样时刻向量 `t` 长度一致。
  - 函数签名示例：
    - `generate_wiener_phase_noise(n_samples, fs, linewidth, seed=None)` — 返回累积相位 `phi(t)`。
    - `apply_iq_modulator(baseband, fs, f_offset=0.0, linewidth=100e3, iq_imbalance=None, seed=None)` — 返回上载后的光场。

- 相位噪声建模（Wiener 过程）:
  - 激光线宽（Lorentzian）对应的相位噪声可近似为累积高斯步长：phi[k+1]=phi[k]+N(0, sigma^2)，其中 sigma^2 = 2π * linewidth / fs。
  - 实现细节：用复数单位幅度 e^{j phi(t)} 乘以基带。

- 频偏处理：
  - 在 `apply_iq_modulator` 中通过乘以 `exp(j*2π*f_offset*t)` 引入恒定频偏，支持负/正值。

- IQ 不平衡（可选参数）：
  - 支持 `iq_imbalance = {'gain_imb': g, 'phase_imb': deg}`，在上载前对 I/Q 应用不平衡变换：
    I' = (1+g) * I
    Q' = exp(j*phase_imb) * Q
  - 提供开关以便单元测试能对比有/无不平衡的星座差异。

测试计划
- 单元测试 `tests/test_iq_modulator.py`：
  1. 相位噪声方差随时间线性增长：生成多段 phi(t)，估计步长统计，验证理论关系 sigma_step^2 ≈ 2π*linewidth/fs。
  2. 频偏在 PSD 上产生中心频率偏移：对一个正弦基带，上载后用 Welch 估计 PSD，确认峰值位移 ≈ f_offset。
  3. IQ 不平衡引入星座畸变：用 QPSK 输入，对比有/无不平衡时星座的幅相偏移。

- 集成测试更新：
  - 在 `tests/test_integration.py` 新增场景（可选开启），或在现有集成测试中以参数方式运行：
    * 无相位噪声/无频偏（回归基线，BER ≈ 0）
    * 有相位噪声（linewidth=100kHz），观察星座逐次扩散与相位跟踪需求的提示
    * 有频偏（例如 f_offset = 1e6 Hz），观察 PSD 峰值移动并记录 BER 变化

可配置参数（默认值建议）
- `linewidth`: 100e3 (Hz)
- `f_offset`: 0.0 (Hz)
- `iq_imbalance`: None 或 {'gain_imb': 0.05, 'phase_imb': 2.0}（幅度为 5%，相位为 2°）

输出与可观测项
- 导出中间信号以便分析：`baseband_pre_upload`、`phase(t)`、`E_out`。
- 记录并保存 PSD（Welch）、星座图和 BER 表格（OSNR/linewidth/f_offset 的扫描可选）。

里程碑与时间表（明天）
- 30–60 分钟：实现 `tx/iq_modulator.py` 中的 `generate_wiener_phase_noise` 与 `apply_iq_modulator`。
- 30 分钟：添加 `tests/test_iq_modulator.py` 并运行单元测试。
- 30–60 分钟：在 `main.py` 中加入开关并做一次短的端到端集成验证；记录 PSD/星座/BER。

后续扩展（非必须，后续任务）
- 实现更物理的激光相位噪声（多分量模型）、PLL/载波恢复模块并评估补偿性能。
- 添加可视化与批量扫描脚本以绘制 OSNR/linewidth/f_offset 的性能曲线。

交付物
- `tx/iq_modulator.py`（实现 + 文档注释）
- `tests/test_iq_modulator.py`（覆盖上述单元测试）
- `main.py` 的小改动（可打开/关闭 IQModulator）
- 运行结果日志/示例图（PSD/星座）
