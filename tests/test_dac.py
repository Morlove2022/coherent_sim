import unittest
import numpy as np
from tx.dac import single_pole_dac_response


class TestDACResponse(unittest.TestCase):
    def test_dc_gain_is_one(self):
        freqs = np.array([0.0, 1e9, 10e9])
        H = single_pole_dac_response(freqs, fc=70e9, order=1)
        self.assertAlmostEqual(np.abs(H[0]), 1.0, places=6)

    def test_high_freq_attenuation(self):
        freqs = np.array([0.0, 1e9, 200e9])
        H = single_pole_dac_response(freqs, fc=70e9, order=1)
        self.assertTrue(np.abs(H[2]) < np.abs(H[1]) < np.abs(H[0]))


if __name__ == '__main__':
    unittest.main()
