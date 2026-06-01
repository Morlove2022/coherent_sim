import numpy as np

def qpsk_mapper(bits):
    b0 = bits[0::2]
    b1 = bits[1::2]
    symbols = (2*b0 - 1) + 1j*(2*b1 - 1)
    return symbols / np.sqrt(2)

def pm_qpsk(nsym):
    bits_x = np.random.randint(0, 2, 2*nsym)
    bits_y = np.random.randint(0, 2, 2*nsym)
    return qpsk_mapper(bits_x), qpsk_mapper(bits_y)
