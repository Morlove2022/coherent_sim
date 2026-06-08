import unittest
import numpy as np
from tx.iq_modulator import generate_wiener_phase_noise, apply_iq_modulator


class TestIQModulator(unittest.TestCase):
    def test_phase_noise_step_variance(self):
        fs = 1e9
        linewidth = 100e3
        n = 10000
        phi = generate_wiener_phase_noise(n, fs, linewidth, seed=1)
        deltas = np.diff(phi)
        # 理论步长方差
        sigma2_theory = 2.0 * np.pi * linewidth / fs
        sigma2_emp = np.var(deltas)
        # 允许 30% 误差
        self.assertAlmostEqual(sigma2_emp, sigma2_theory, delta=0.3 * sigma2_theory)

    def test_frequency_offset_shifts_psd(self):
        # 基带为单频正弦，施加频偏后观察 PSD 峰值的位移
        fs = 10e6
        n = 8192
        f_sig = 100e3
        t = np.arange(n) / fs
        baseband = np.exp(1j * 2.0 * np.pi * f_sig * t)
        f_offset = 500e3
        E, _, _ = apply_iq_modulator(baseband, fs, f_offset=f_offset, linewidth=0.0, seed=2)
        # 估计频谱峰值
        S = np.fft.fftshift(np.fft.fft(E))
        freqs = np.fft.fftshift(np.fft.fftfreq(n, d=1.0/fs))
        peak_freq = freqs[np.argmax(np.abs(S))]
        # 期望峰值约为 f_sig + f_offset
        self.assertAlmostEqual(peak_freq, f_sig + f_offset, delta=fs/n)

    def test_iq_imbalance_applied(self):
        fs = 1e6
        n = 1024
        # 制造简单 QPSK 基带
        bits = np.random.RandomState(0).randint(0, 2, 2*n)
        from tx.mapper import qpsk_mapper
        base = qpsk_mapper(bits)
        iq_imbalance = {'gain_imb': 0.1, 'phase_imb': 5.0}
        E, pre, _ = apply_iq_modulator(base, fs, f_offset=0.0, linewidth=0.0, iq_imbalance=iq_imbalance)
        # 预上载基带应包含幅度和相位不平衡
        I_orig = np.real(base)
        Q_orig = np.imag(base)
        I_exp = (1.0 + iq_imbalance['gain_imb']) * I_orig
        Q_exp = Q_orig * np.exp(1j * np.deg2rad(iq_imbalance['phase_imb']))
        base_exp = I_exp + 1j * Q_exp
        # 验证 pre 返回值与理论变换一致
        err = np.max(np.abs(pre - base_exp))
        self.assertLess(err, 1e-12)


if __name__ == '__main__':
    unittest.main()
