"""Check off-quotient attraction at order three and instantaneous cancellation at order four."""
import numpy as np
from scipy.integrate import solve_ivp


def matrix(eigenvalues):
    n = len(eigenvalues)
    f = np.exp(-2j*np.pi*np.outer(np.arange(n), np.arange(n))/n)
    result = (f * eigenvalues) @ f.conj().T / n
    if np.max(np.abs(result.imag)) > 1e-13:
        raise ValueError("Spectrum is not conjugate symmetric.")
    return result.real


def check_order_three(model, tolerance):
    n, k = 9, 3
    # Eigenvalues of the physical Jacobian; its mean is irrelevant on the simplex.
    positive = np.array([-.6+.25j, -.8-.4j, 1j, -1.2+.3j])
    J = matrix(np.r_[-1., positive, positive[::-1].conj()])
    angles = 2*np.pi*np.arange(n)/n
    if model == "LV":
        xi = 1.
        x0 = 1.1 + .36*np.cos(k*angles) + .22*np.cos(angles+.3) + .12*np.sin(2*angles)
        def rhs(_, x):
            return x*(J @ (x-1))
    else:
        xi = 1/n
        x0 = (1+.38*np.cos(k*angles-.4)+.25*np.sin(angles)+.09*np.cos(2*angles))/n
        # Choose G=N J up to a constant matrix so that the mean payoff eigenvalue is zero.
        G = n * (J + np.ones((n,n))/n)
        def rhs(_, u):
            x = np.r_[u, 1-u.sum()]
            rate = G @ x
            return (x*(rate - x @ rate))[:-1]
    t = np.arange(0., 100.025, .05)
    sol = solve_ivp(rhs, (0., t[-1]), x0 if model == "LV" else x0[:-1],
                    t_eval=t, method="DOP853", rtol=tolerance, atol=.01*tolerance)
    if not sol.success:
        raise RuntimeError(sol.message)
    x = sol.y if model == "LV" else np.vstack([sol.y, 1-sol.y.sum(axis=0)])
    if x.min() <= 0:
        raise RuntimeError("Trajectory is outside the positive domain.")
    h = x/xi-1
    mode = np.exp(-1j*k*angles)
    z = mode.conj() @ h/n
    projected = 2*np.real(mode[:, None] * z)
    transverse = np.sqrt(np.mean((h - projected)**2, axis=0))
    V = np.sum(h - np.log1p(h), axis=0) if model == "LV" else -np.mean(np.log1p(h), axis=0)
    late = t >= 60.
    radius = np.sqrt(np.mean(projected[:,late]**2, axis=0))
    print(f"{model}, rtol={tolerance:.0e}: transverse fractional RMS at 0/100 "
          f"{transverse[0]:.9g}/{transverse[-1]:.3g}; V(0)={V[0]:.10f}, "
          f"late V=[{V[late].min():.12f}, {V[late].max():.12f}]; "
          f"late projected RMS=[{radius.min():.7f}, {radius.max():.7f}]")
    return V[-1]


def check_order_four():
    n, k, a = 8, 2, .1
    J = matrix(np.array([-1, -.8+.2j, 1j, -1.1-.3j, -1.4, -1.1+.3j, -1j, -.8-.2j]))
    theta = 2*np.pi*np.arange(n)/n
    y0 = 2*a*np.cos(k*theta)
    alternating = (-1.)**np.arange(n)
    def rhs(_, y):
        return (1+y)*(J @ y)
    times = np.array([.005, .01, .02])
    sol = solve_ivp(rhs, (0., times[-1]), y0, t_eval=times, method="DOP853",
                    rtol=2e-12, atol=2e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    signal = alternating @ (sol.y - y0[:,None])/n
    print("LV order 4: initial derivative of alternating mode",
          f"{alternating @ rhs(0.,y0)/n:.3g};")
    print("  t =", times, " alternating increment / t^2 =", signal / times**2,
          f" (limit {-2*a*a:.5f})")


if __name__ == "__main__":
    for model in ("LV", "Replicator"):
        coarse = check_order_three(model, 2e-10)
        fine = check_order_three(model, 2e-12)
        print(f"  absolute difference in V(100): {abs(coarse-fine):.3g}")
    check_order_four()
