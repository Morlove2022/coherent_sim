import unittest
import numpy as np
from tx.preemphasis import apply_preemphasis_freq
from tx.dac import apply_dac_model


class TestPreemphasis(unittest.TestCase):
    def test_preemphasis_inverse_of_dac(self):
        # 随机信号通过预均衡再 DAC 后应接近原始信号
        rng = np.random.RandomState(0)
        n = 2048
        fs = 90e9 * 4
        sig = (rng.randn(n) + 1j*rng.randn(n))
        sig_pre = apply_preemphasis_freq(sig, fs, fc=70e9, order=1)
        sig_dac = apply_dac_model(sig_pre, fs, fc=70e9, order=1)
        err = np.max(np.abs(sig - sig_dac))
        self.assertLess(err, 1e-3)

    def test_preemphasis_boosts_high_freq(self):
        # 低频与高频正弦；预均衡后高频成分相对幅度应提高
        n = 4096
        fs = 90e9 * 2
        t = np.arange(n)/fs
        lowf = 1e9
        highf = 40e9
        sig = np.exp(2j*np.pi*lowf*t) + 0.5*np.exp(2j*np.pi*highf*t)
        sig_pre = apply_preemphasis_freq(sig, fs, fc=70e9, order=1)
        # 计算频谱能量比
        S = np.fft.fft(sig)
        Sp = np.fft.fft(sig_pre)
        # index of near freqs
        freqs = np.fft.fftfreq(n, d=1.0/fs)
        idx_low = np.argmin(np.abs(freqs - lowf))
        idx_high = np.argmin(np.abs(freqs - highf))
        ratio_before = np.abs(S[idx_high]) / np.abs(S[idx_low])
        ratio_after = np.abs(Sp[idx_high]) / np.abs(Sp[idx_low])
        self.assertGreater(ratio_after, ratio_before)


if __name__ == '__main__':
    unittest.main()
