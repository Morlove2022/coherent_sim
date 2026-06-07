import numpy as np

def _single_pole_dac_response(freqs, fc, order=1):
    """
    单极点 DAC 频响模型（复数频响）。

    freqs: 频率数组（Hz）
    fc: 截止/极点频率（Hz）
    order: 极点阶数
    返回 H(f)
    """
    return 1.0 / (1.0 + 1j*(freqs/fc))**order

def _inverse_response(freqs, fc, order=1, eps=1e-6):
    """
    计算预均衡所需的逆频响 H_pre = 1 / H_dac，使用 eps 避免除零。
    """
    H = _single_pole_dac_response(freqs, fc, order=order)
    return 1.0 / (H + eps)

def apply_preemphasis_freq(signal, fs, fc=70e9, order=1, nfft=None):
    """
    在频域对基带时域信号施加预均衡（inverse DAC 响应）。

    参数：
    - signal: 复数 numpy 数组，时域采样点（基带 I+jQ）
    - fs: 采样率（Hz）
    - fc: DAC 極点频率（Hz），预设 70 GHz
    - order: 极点阶数
    - nfft: FFT 长度，如为 None 则使用大于等于信号长度的 2 的幂

    返回：与输入同长度的时域信号（复数）
    """
    n = len(signal)
    # 选择 FFT 长度，默认使用不小于信号长度的 2 的幂
    if nfft is None:
        nfft = 2**int(np.ceil(np.log2(n)))

    # 频域转换
    SIG = np.fft.fft(signal, n=nfft)
    # 构建频率坐标（包含正负频率）
    freqs = np.fft.fftfreq(nfft, d=1.0/fs)
    # 计算预均衡频响并乘到频域信号上
    Hpre = _inverse_response(freqs, fc, order=order)
    SIG = SIG * Hpre
    # 变回时域并截取原始长度
    out = np.fft.ifft(SIG)[:n]
    return out
