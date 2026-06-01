import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import upfirdn, welch

from tx.mapper import pm_qpsk, qpsk_mapper
from tx.rrc import rrc
from channel.awgn import add_awgn

NSYM = 100000
SPS = 8
BETA = 0.01
SPAN = 64
RS = 90e9

# --- Generate bits and map to QPSK symbols (keep bits for BER calculation)
bits_x = np.random.randint(0, 2, 2*NSYM)
bits_y = np.random.randint(0, 2, 2*NSYM)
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

tx_x = upfirdn(h, sx, up=SPS)
tx_x = add_awgn(tx_x, 25)

rx_x = upfirdn(h, tx_x)

delay = len(h) - 1
rx_sym = rx_x[delay::SPS][:len(sx)]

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

fs = RS * SPS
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
