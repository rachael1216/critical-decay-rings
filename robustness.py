"""Compare the critical one-site estimator with specified departures from its assumptions.

The two five-population cases are those of Fig. 1. Keep the primary frequency
and the target eigenvalue fixed. Alter either the linear growth rate or the
eigenvectors, or sample the unchanged critical trajectory on an independent clock.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from single_site import STARTS, SAMPLES, slope, estimates
from quotient import fundamental, matrix


PERIOD = 2*np.pi
END = 2*max(STARTS)
STEP = .5
RATES = (-1e-4, -1e-5, -1e-6, 0., 1e-6, 1e-5, 1e-4)
MIXING = (.001, .01, .03)
ROOT = Path(__file__).resolve().parent


def system(pole, mu, eps):
    """Use a similarity of the *linear* operator. Keep the product in site coordinates."""
    spec = [-1., mu+1j, pole, pole.conjugate(), mu-1j]
    a0 = matrix(spec)
    transform = np.eye(5)
    transform[0, :2] = (1-eps, eps)
    a = transform @ a0 @ np.linalg.inv(transform)
    if not np.allclose(a @ np.ones(5), -1., atol=1e-13, rtol=0):
        raise ValueError("The uniform equilibrium changed")
    vals = np.linalg.eigvals(a)
    mismatch = max(min(abs(x-vals)) for x in spec)
    if mismatch > 2e-13:
        raise ValueError("The target spectrum changed")
    return a, np.linalg.norm(a-a0, "fro")/np.linalg.norm(a0, "fro"), mismatch


def project_irregular(solution):
    """Jointly fit an intercept and harmonics 1 and 2 at the measured times."""
    times = np.arange(0., END*PERIOD, STEP)
    samples = 1+solution(times)
    starts = np.searchsorted(times, PERIOD*np.arange(END+1))
    u = np.empty((5, END), complex)
    cond = 0.
    for k in range(END):
        block = slice(starts[k], starts[k+1])
        phase = times[block]-PERIOD*k
        design = np.column_stack((np.ones_like(phase), np.cos(phase), np.sin(phase),
                                  np.cos(2*phase), np.sin(2*phase)))
        fit, _, rank, sv = np.linalg.lstsq(design, samples[:, block].T, rcond=None)
        if rank != 5:
            raise ValueError("Insufficient phase coverage")
        cond = max(cond, float(sv[0]/sv[-1]))
        u[:, k] = (fit[1]-1j*fit[2])/(2*fit[0])
    return u, cond


def drift_from_first(u):
    power = abs(u)**2
    t = PERIOD*np.arange(u.shape[-1])
    energy = PERIOD*(np.cumsum(power, axis=-1)-power)
    beta = .5*slope(t, 1/power)
    chi = slope(energy, np.unwrap(np.angle(u), axis=-1))
    return 2j-1/(beta-1j*(chi+1))


def calculate(name, pole, mu, eps, refine=False):
    jac, change, mismatch = system(pole, mu, eps)
    rtol = 2e-12 if refine else 2e-11
    init = .12*fundamental(5, 1).real
    sol = solve_ivp(lambda _, h: (1+h)*(jac @ h), (0., END*PERIOD), init,
                    method="DOP853", rtol=rtol, atol=.01*rtol, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)
    x = 1+sol.sol(np.arange(END*SAMPLES)*(PERIOD/SAMPLES)).reshape(5, END, SAMPLES)
    if x.min() <= 0:
        raise ValueError("Nonpositive trajectory")
    kind = "mix" if eps else ("growth" if mu else "critical")
    modes = [(kind, None, 1.)]
    if not mu and not eps:
        u, cond = project_irregular(sol.sol)
        modes.append(("fixed_step", u, cond))
    result = []
    for test, u, cond in modes:
        for n in STARTS:
            if u is None:
                fitted = estimates(x[:, n:2*n], PERIOD)[0]["drift"]
            else:
                fitted = drift_from_first(u[:, n:2*n])
            for m, value in enumerate(fitted):
                result.append(dict(case=name, test=test, refinement=int(refine), site=m,
                                   first_cycle=n, end_exclusive=2*n,
                                   mu=mu, abs_mu_n_period=abs(mu)*n*PERIOD, epsilon=eps,
                                   relative_matrix_change=change, spectrum_error=mismatch,
                                   sample_step=STEP if u is not None else PERIOD/SAMPLES,
                                   design_condition=cond if u is not None else "",
                                   target_re=pole.real, target_im=pole.imag,
                                   estimate_re=value.real, estimate_im=value.imag,
                                   relative_error=abs(value/pole-1)))
        print(name, test, mu, eps, "refined", refine,
              "late max = %.6g" % max(r["relative_error"] for r in result[-5:]), flush=True)
    return result


def main():
    rows = []
    for name, p in [("LV5a", -1+1j), ("LV5b", -1+3j)]:
        for mu in RATES:
            rows.extend(calculate(name, p, mu, 0.))
        for eps in MIXING:
            rows.extend(calculate(name, p, 0., eps))
        for mu, eps in [(-1e-4, 0.), (1e-4, 0.), (0., .03)]:
            rows.extend(calculate(name, p, mu, eps, True))
    with (ROOT/"robustness.csv").open("w", newline="") as h:
        writer = csv.DictWriter(h, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
