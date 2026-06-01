import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import upfirdn, welch

from tx.mapper import pm_qpsk
from tx.rrc import rrc
from channel.awgn import add_awgn

NSYM = 100000
SPS = 8
BETA = 0.01
SPAN = 64
RS = 90e9

sx, sy = pm_qpsk(NSYM)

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
