import numpy as np

def rrc(beta, span, sps):
    N = span * sps
    t = np.arange(-N/2, N/2 + 1) / sps
    h = np.zeros(len(t))

    for k, tk in enumerate(t):
        if np.isclose(tk, 0.0):
            # analytic limit at t=0
            h[k] = 1 - beta + 4*beta/np.pi
        elif beta != 0 and np.isclose(abs(tk), 1.0/(4*beta)):
            # analytic limit at t = +/- 1/(4*beta)
            # formula from standard RRC derivation
            h[k] = (beta/np.sqrt(2)) * ((1 + 2/np.pi) * np.sin(np.pi/(4*beta))
                                       + (1 - 2/np.pi) * np.cos(np.pi/(4*beta)))
        else:
            num = np.sin(np.pi*tk*(1-beta)) + 4*beta*tk*np.cos(np.pi*tk*(1+beta))
            den = np.pi*tk*(1-(4*beta*tk)**2)
            h[k] = num/den

    h /= np.sqrt(np.sum(h**2))
    return h
