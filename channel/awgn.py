import numpy as np

def add_awgn(sig, snr_db):
    p = np.mean(np.abs(sig)**2)
    snr = 10**(snr_db/10)
    noise_var = p/snr
    noise = (np.random.randn(len(sig)) + 1j*np.random.randn(len(sig))) * np.sqrt(noise_var/2)
    return sig + noise
