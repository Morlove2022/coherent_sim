import unittest
import numpy as np
from scipy.signal import upfirdn
from tx.prbs import prbs15
from tx.mapper import qpsk_mapper
from tx.rrc import rrc
from tx.preemphasis import apply_preemphasis_freq
from tx.dac import apply_dac_model
from channel.awgn import add_awgn


class TestIntegration(unittest.TestCase):
    def test_end_to_end_no_noise(self):
        # 端到端短链路，无噪声，应当恢复出原始符号（BER ~ 0）
        NSYM = 2000
        SPS = 4
        BETA = 0.01
        SPAN = 32
        RS = 10e9

        bits = prbs15(2*NSYM)
        sx = qpsk_mapper(bits)
        h = rrc(BETA, SPAN, SPS)
        # upsample and shape
        tx = upfirdn(h, sx, up=SPS)
        fs = RS * SPS
        # preemphasis + DAC
        tx = apply_preemphasis_freq(tx, fs, fc=70e9, order=1)
        tx = apply_dac_model(tx, fs, fc=70e9, order=1)
        # matched filter (apply same rrc) and downsample
        rx = upfirdn(h, tx)
        delay = len(h) - 1
        rx_sym = rx[delay::SPS][:len(sx)]
        # scale and hard decision
        rx_scaled = rx_sym * np.sqrt(2)
        b0_hat = (rx_scaled.real > 0).astype(int)
        b1_hat = (rx_scaled.imag > 0).astype(int)
        bits_hat = np.empty(2*len(rx_sym), dtype=int)
        bits_hat[0::2] = b0_hat
        bits_hat[1::2] = b1_hat
        ber = np.mean(bits_hat != bits[:2*len(rx_sym)])
        self.assertEqual(ber, 0.0)

    def test_ber_increases_with_noise(self):
        # 简单测试：在不同 OSNR 下 BER 应该随噪声增大
        NSYM = 2000
        SPS = 4
        BETA = 0.01
        SPAN = 32
        RS = 10e9

        bits = prbs15(2*NSYM)
        sx = qpsk_mapper(bits)
        h = rrc(BETA, SPAN, SPS)
        tx = upfirdn(h, sx, up=SPS)
        fs = RS * SPS
        tx = apply_preemphasis_freq(tx, fs, fc=70e9, order=1)
        tx = apply_dac_model(tx, fs, fc=70e9, order=1)

        def run_with_osnr(osnr_db):
            rx_chain = add_awgn(tx, osnr_db)
            rx = upfirdn(h, rx_chain)
            delay = len(h) - 1
            rx_sym = rx[delay::SPS][:len(sx)]
            rx_scaled = rx_sym * np.sqrt(2)
            b0_hat = (rx_scaled.real > 0).astype(int)
            b1_hat = (rx_scaled.imag > 0).astype(int)
            bits_hat = np.empty(2*len(rx_sym), dtype=int)
            bits_hat[0::2] = b0_hat
            bits_hat[1::2] = b1_hat
            ber = np.mean(bits_hat != bits[:2*len(rx_sym)])
            return ber

        ber_high = run_with_osnr(25)
        ber_mid = run_with_osnr(15)
        ber_low = run_with_osnr(5)

        # BER at high OSNR should be <= mid <= low (噪声高，BER 增)
        self.assertLessEqual(ber_high, ber_mid + 1e-9)
        self.assertLessEqual(ber_mid, ber_low + 1e-9)


if __name__ == '__main__':
    unittest.main()
