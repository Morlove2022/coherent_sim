import numpy as np


def generate_wiener_phase_noise(n_samples, fs, linewidth, seed=None):
    """
    生成 Wiener 相位噪声序列（累积高斯步）。

    近似模型：phi[k+1] = phi[k] + delta, delta ~ N(0, sigma_step^2)
    sigma_step^2 = 2*pi*linewidth / fs

    返回：phi（长度 n_samples 的实数数组）
    """
    rng = np.random.RandomState(seed)
    sigma2 = 2.0 * np.pi * linewidth / float(fs)
    sigma = np.sqrt(sigma2)
    # 增量
    deltas = rng.randn(n_samples) * sigma
    # 累积得到相位
    phi = np.cumsum(deltas)
    return phi


def apply_iq_modulator(baseband, fs, f_offset=0.0, linewidth=100e3, iq_imbalance=None, seed=None):
    """
    将基带 I+jQ 上载到光载波并加入相位噪声与频偏。

    参数：
    - baseband: 复数 numpy 数组（I + jQ），时域采样
    - fs: 采样率（Hz）
    - f_offset: 频率偏移（Hz），上载时乘以 exp(j*2pi*f_offset*t)
    - linewidth: 激光线宽（Hz），用于生成相位噪声
    - iq_imbalance: 可选字典 {'gain_imb': g, 'phase_imb': deg}
    - seed: 随机种子（可选）

    返回：tuple (E_out, baseband_preupload, phi)
    - E_out: 上载后的光场复数数组
    - baseband_preupload: 施加 IQ 不平衡后的基带（I'+jQ'），用于可视化/测试
    - phi: 生成的相位噪声序列
    """
    n = len(baseband)
    t = np.arange(n) / float(fs)

    # 拆分 I/Q
    I = np.real(baseband)
    Q = np.imag(baseband)

    # 应用 IQ 不平衡（如果给定）
    if iq_imbalance is not None:
        g = float(iq_imbalance.get('gain_imb', 0.0))
        phase_deg = float(iq_imbalance.get('phase_imb', 0.0))
        # 幅度不平衡：对 I 做 (1+g) 缩放
        Ip = (1.0 + g) * I
        # 相位不平衡：对 Q 乘以复数相位因子
        phase_rad = np.deg2rad(phase_deg)
        Qp = Q * np.exp(1j * phase_rad)
        baseband_pre = Ip + 1j * Qp
    else:
        baseband_pre = I + 1j * Q

    # 生成相位噪声
    phi = generate_wiener_phase_noise(n, fs, linewidth, seed=seed)

    # 频偏项
    carrier = np.exp(1j * (2.0 * np.pi * f_offset * t + phi))

    # 上载：基带乘以载相
    E_out = baseband_pre * carrier

    return E_out, baseband_pre, phi
