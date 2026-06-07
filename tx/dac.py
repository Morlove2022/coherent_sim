import numpy as np

def single_pole_dac_response(freqs, fc, order=1):
    """
    单极点低通 DAC 频响（幅相复值）。

    freqs: 频率数组（Hz）
    fc: 截止/角频率（Hz）
    order: 极点阶数（默认为 1）
    返回 H(f)
    """
    return 1.0 / (1.0 + 1j*(freqs/fc))**order

def apply_dac_model(signal, fs, fc=70e9, order=1, nfft=None):
    """
    在频域对时域信号应用 DAC 的低通频响模型。

    参数：
    - signal: 复数 numpy 数组，时域采样点
    - fs: 采样率（Hz）
    - fc: DAC 截止频率（Hz）
    - order: 极点阶数
    - nfft: FFT 长度，默认使用不小于信号长度的 2 的幂

    返回: 与输入同长度的时域信号（经过 DAC 频响后）
    """
    n = len(signal)
    # 选择 FFT 长度以提升频域分辨率
    if nfft is None:
        nfft = 2**int(np.ceil(np.log2(n)))

    # FFT -> 乘以频响 -> IFFT
    SIG = np.fft.fft(signal, n=nfft)
    freqs = np.fft.fftfreq(nfft, d=1.0/fs)
    H = single_pole_dac_response(freqs, fc, order=order)
    SIG = SIG * H
    out = np.fft.ifft(SIG)[:n]
    return out
