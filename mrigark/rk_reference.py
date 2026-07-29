"""Independent single-rate RK reference stepper, used to cross-validate the MRI
integrator in the degenerate f_fast==0 limit.  Solves all stages simultaneously
(implicit-capable) so it works for both explicit and DIRK induced tableaux."""
import numpy as np
from scipy.optimize import fsolve


def rk_step(A, b, c, f, t, y, H):
    A = np.array(A.tolist(), dtype=float)
    b = np.array([float(x) for x in b])
    c = np.array([float(x) for x in c])
    n = len(b)
    m = len(y)

    def R(Kflat):
        K = Kflat.reshape(n, m)
        out = np.zeros_like(K)
        for i in range(n):
            Yi = y + H * sum(A[i, j] * K[j] for j in range(n))
            out[i] = K[i] - f(t + c[i] * H, Yi)
        return out.ravel()

    K = fsolve(R, np.tile(f(t, y), n), xtol=1e-13).reshape(n, m)
    return y + H * sum(b[i] * K[i] for i in range(n))
