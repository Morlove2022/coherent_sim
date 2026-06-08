import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import upfirdn, welch

from tx.mapper import qpsk_mapper
from tx.rrc import rrc
from tx.prbs import prbs15  # PRBS 发生器，生成可复现的伪随机比特序列
from tx.preemphasis import apply_preemphasis_freq  # 频域预均衡函数（逆 DAC 响应）
from tx.dac import apply_dac_model  # 模拟 DAC 低通频响
from tx.iq_modulator import apply_iq_modulator  # IQ 调制器（可选，一般用于仿真光场）
from channel.awgn import add_awgn  # 添加高斯白噪声

NSYM = 100000
SPS = 8
BETA = 0.01
SPAN = 64
RS = 90e9

# --- Generate bits (PRBS) and map to QPSK symbols (keep bits for BER calculation)
bits_x = prbs15(2*NSYM)
bits_y = prbs15(2*NSYM)
sx = qpsk_mapper(bits_x)
sy = qpsk_mapper(bits_y)

# Transmitted constellation plots (X and Y polarizations)
plt.figure()
plt.scatter(sx.real, sx.imag, s=1)
plt.title("Transmitted Constellation (X-pol)")
plt.grid()

plt.figure()
plt.scatter(sy.real, sy.imag, s=1)
plt.title("Transmitted Constellation (Y-pol)")
plt.grid()

h = rrc(BETA, SPAN, SPS)

# sampling rate（采样率 = 符号率 * 每符号采样点）
fs = RS * SPS

# upsample and shape（升采样并做 RRC 成形）
tx_x = upfirdn(h, sx, up=SPS)

# apply TX pre-emphasis (inverse DAC) and DAC frequency response model
# 这里先做频域预均衡（模拟 DSP 对 DAC 频响的补偿），随后再施加真实 DAC 的频响
DAC_FC = 70e9
DAC_ORDER = 1
# 先把预均衡施加到基带时域信号上
tx_x = apply_preemphasis_freq(tx_x, fs, fc=DAC_FC, order=DAC_ORDER)
# 然后通过 DAC 模型（低通）恢复实际器件响应
tx_x = apply_dac_model(tx_x, fs, fc=DAC_FC, order=DAC_ORDER)

# add channel noise（最后再加噪声表示信道中的 AWGN）
tx_x = add_awgn(tx_x, 25)

rx_x = upfirdn(h, tx_x)

# --- Process Y polarization through same TX/channel/RX chain so we can compute BER
tx_y = upfirdn(h, sy, up=SPS)
# 对 Y 偏振同样处理：预均衡 -> DAC 响应 -> 加噪声
tx_y = apply_preemphasis_freq(tx_y, fs, fc=DAC_FC, order=DAC_ORDER)
tx_y = apply_dac_model(tx_y, fs, fc=DAC_FC, order=DAC_ORDER)
tx_y = add_awgn(tx_y, 25)

# 可选：将基带上载为光场，加入相位噪声与频偏以进行更高保真仿真
# 默认不开启；如果需要打开，请设置 USE_IQ_MOD = True 并配置参数
USE_IQ_MOD = False
if USE_IQ_MOD:
    # 示例参数（用户可根据需求调整）
    IQ_PARAMS = dict(f_offset=0.0, linewidth=100e3, iq_imbalance=None, seed=0)
    # 将 X 偏振上载为光场（E_out_x），并返回 pre-upload 基带与相位序列
    E_out_x, base_pre_x, phi_x = apply_iq_modulator(tx_x, fs, **IQ_PARAMS)
    E_out_y, base_pre_y, phi_y = apply_iq_modulator(tx_y, fs, **IQ_PARAMS)

rx_y = upfirdn(h, tx_y)

delay = len(h) - 1
rx_sym = rx_x[delay::SPS][:len(sx)]
rx_sym_y = rx_y[delay::SPS][:len(sy)]

plt.figure()
plt.scatter(rx_sym.real, rx_sym.imag, s=1)
plt.title("Constellation")
plt.grid()

# --- BER calculation for X polarization (compare transmitted bits_x with recovered bits)
n_sym_rx = len(rx_sym)
n_comp = min(n_sym_rx, NSYM)
if n_comp == 0:
    print("Warning: no received symbols available for BER calculation")
else:
    rx_sym_trim = rx_sym[:n_comp]
    # undo normalization used in mapper: symbols were divided by sqrt(2)
    rx_scaled = rx_sym_trim * np.sqrt(2)
    b0_hat = (rx_scaled.real > 0).astype(int)
    b1_hat = (rx_scaled.imag > 0).astype(int)
    bits_x_hat = np.empty(2*n_comp, dtype=int)
    bits_x_hat[0::2] = b0_hat
    bits_x_hat[1::2] = b1_hat
    bits_x_tx = bits_x[:2*n_comp]
    ber_x = np.mean(bits_x_hat != bits_x_tx)
    print(f"BER (X-pol) over {n_comp} symbols: {ber_x:.6e}")

# --- BER calculation for Y polarization
n_sym_rx_y = len(rx_sym_y)
n_comp_y = min(n_sym_rx_y, NSYM)
if n_comp_y == 0:
    print("Warning: no received symbols available for Y-pol BER calculation")
else:
    rx_sym_trim_y = rx_sym_y[:n_comp_y]
    rx_scaled_y = rx_sym_trim_y * np.sqrt(2)
    b0_hat_y = (rx_scaled_y.real > 0).astype(int)
    b1_hat_y = (rx_scaled_y.imag > 0).astype(int)
    bits_y_hat = np.empty(2*n_comp_y, dtype=int)
    bits_y_hat[0::2] = b0_hat_y
    bits_y_hat[1::2] = b1_hat_y
    bits_y_tx = bits_y[:2*n_comp_y]
    ber_y = np.mean(bits_y_hat != bits_y_tx)
    print(f"BER (Y-pol) over {n_comp_y} symbols: {ber_y:.6e}")

f, pxx = welch(tx_x, fs=fs, return_onesided=False, nperseg=8192)
f = np.fft.fftshift(f)
pxx = np.fft.fftshift(pxx)

plt.figure()
plt.plot(f/1e9, 10*np.log10(pxx))
plt.title("PSD")
plt.xlabel("Frequency (GHz)")
plt.grid()

# Received PSD (after matched filter and channel)
nperseg_rx = min(8192, len(rx_x))
f_rx, pxx_rx = welch(rx_x, fs=fs, return_onesided=False, nperseg=nperseg_rx)
f_rx = np.fft.fftshift(f_rx)
pxx_rx = np.fft.fftshift(pxx_rx)

plt.figure()
plt.plot(f_rx/1e9, 10*np.log10(pxx_rx))
plt.title("Received PSD")
plt.xlabel("Frequency (GHz)")
plt.grid()

plt.show()
