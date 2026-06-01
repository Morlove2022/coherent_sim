import numpy as np

def prbs15(length):
    state = 0x7fff
    bits = []
    for _ in range(length):
        new_bit = ((state >> 14) ^ (state >> 13)) & 1
        bits.append(state & 1)
        state = ((state << 1) | new_bit) & 0x7fff
    return np.array(bits)
