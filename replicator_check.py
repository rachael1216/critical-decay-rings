"""Full-simplex integrations for critical decay and phase drift in a five-strategy game."""
import numpy as np
from scipy.integrate import solve_ivp


def run(tolerance):
    n = 5
    xi = 1/n
    f = np.exp(-2j*np.pi*np.outer(np.arange(n), np.arange(n))/n)
    q = f[:, 1]/np.sqrt(n)
    theta, harmonic = 5., -5. + 10.j
    values = np.array([0, 1j*theta, harmonic, harmonic.conjugate(), -1j*theta])
    payoff = ((f*values) @ f.conj().T/n).real
    b = xi
    c3 = 1j*theta*(harmonic-1j*theta)/(n*b*(2j*theta-harmonic))
    kappa, nu, omega = -c3.real, c3.imag, b*theta

    # Four independent coordinates ensure exact simplex mass in reconstruction.
    def full(v):
        return np.r_[v, 1-v.sum()]

    def rhs(t, v):
        x = full(v)
        gx = payoff @ x
        return (x*(gx - x @ gx))[:-1]

    t = np.arange(2400*12+1)*2*np.pi/12
    x0 = xi*(1 + .22*np.real(f[:, 1]) + .07*np.imag(f[:, 2]))
    sol = solve_ivp(rhs, (0, t[-1]), x0[:-1], rtol=tolerance, atol=tolerance*.01,
                    t_eval=t, method="DOP853")
    if not sol.success:
        raise RuntimeError(sol.message)
    x = np.vstack([sol.y, 1-sol.y.sum(axis=0)])
    y = x-xi
    if x.min() <= 0:
        raise ValueError("Population left the positive simplex")
    inv = 1/np.mean(y**2,axis=0)
    phase = np.unwrap(np.angle(q.conj() @ y))-omega*t
    # Per-period averaging suppresses the small oscillatory coordinate correction.
    tmean = t[:-1].reshape(-1,12).mean(axis=1)
    iphase = phase[:-1].reshape(-1,12).mean(axis=1)
    it = inv[:-1].reshape(-1,12).mean(axis=1)
    for part in (.5, .8):
        mask = tmean > t[-1]*part
        slope = np.polyfit(tmean[mask],it[mask],1)[0]
        log_slope = np.polyfit(np.log(tmean[mask]),iphase[mask],1)[0]
        print(f"rtol {tolerance:g}, last {1-part:.0%}: "
              f"RMS slope {slope:.7f} (theory {n*kappa:.7f}), "
              f"phase per log(t) {log_slope:.7f} (theory {nu/(2*kappa):.7f})")


if __name__ == "__main__":
    for tol in (2e-10, 2e-11):
        run(tol)
