import unittest
import numpy as np
from tx.prbs import prbs15


class TestPRBS(unittest.TestCase):
    def test_length_and_type(self):
        n = 1000
        bits = prbs15(n)
        self.assertEqual(len(bits), n)
        self.assertTrue(bits.dtype == np.int64 or bits.dtype == np.int32)

    def test_statistical_balance(self):
        # 统计 1 的比例应接近 50%
        bits = prbs15(10000)
        frac = np.mean(bits)
        self.assertAlmostEqual(frac, 0.5, delta=0.02)


if __name__ == '__main__':
    unittest.main()
