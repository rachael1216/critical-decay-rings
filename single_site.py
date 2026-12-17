"""Three estimates of the damped pole using only one scalar observation.

Run python3 single_site.py. The time domain estimators receive a scalar trace
and the reference period. A separate test obtains this period from peak times. The model parameters are used only to integrate
the equations and calculate errors. No samples or noise replicates are removed.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from quotient import extended, fundamental, matrix


OUT = Path(__file__).resolve().parent
SAMPLES = 12
CYCLES = 1600
STARTS = (25, 50, 100, 200, 400, 800)
N_REPLICATES = 400
SEED = 20261213


def examples():
    # List the physical Jacobian eigenvalues, ordered by Fourier index.
    yield "LV4", 1, [-1, 1j, -1, -1j], False
    for name, pole in (("LV5a", -1+1j), ("LV5b", -1+3j), ("LV5z", -.5+1.5j)):
        yield name, 1, [-1, 1j, pole, pole.conjugate(), -1j], False
    yield "LV6", 1, [-1, 1j, -1+2j, -1.5, -1-2j, -1j], False
    lifted = -extended([1, -1j, 1-2j, 1+2j, 1j])
    yield "LV10", 2, lifted, False
    yield "Rep5", 1, [0, 1j, -1+2j, -1-2j, -1j], True
    for g in (.3, 1.0):
        phi = (1+np.sqrt(5))/2
        c = (2-(phi-1)*g)/phi
        u = np.exp(2j*np.pi*np.arange(5)/5)
        poles = -(1-g*u+c*u**2)/(1-g+c)
        j = 1 if poles[1].imag > 0 else -1
        yield f"gain{g:g}", j, poles, False


def trajectory(j, spectrum, simplex):
    """Integrate the full dynamics in deviations relative to equilibrium."""
    n = len(spectrum)
    jacobian = matrix(spectrum)
    initial = .12 * fundamental(n, j).real
    if n == 10:
        # Break exact five-site repetition.
        initial += .03 * fundamental(n, 1).real
    if simplex:
        initial = .22 * fundamental(n, 1).real + .07 * fundamental(n, 2).imag
        initial = initial[:-1]

        def rhs(_, v):
            h = np.append(v, -v.sum())
            growth = jacobian @ h
            return ((1+h) * (growth - (1+h) @ growth / n))[:-1]
    else:
        def rhs(_, h):
            return (1+h) * (jacobian @ h)

    period = 2*np.pi / spectrum[j].imag
    sol = solve_ivp(rhs, (0, (CYCLES+30)*period), initial, method="DOP853",
                    rtol=2e-11, atol=2e-13, dense_output=True)
    if not sol.success:
        raise RuntimeError(sol.message)

    def observe(reference_period):
        times = np.arange(CYCLES*SAMPLES) * (reference_period/SAMPLES)
        if times[-1] > sol.t[-1]:
            raise ValueError("Observation times exceed the integrated interval")
        h = sol.sol(times)
        if simplex:
            h = np.vstack([h, -h.sum(axis=0)])
        if h.min() <= -1:
            raise ValueError("A trajectory left the positive state space")
        return (1+h).reshape(n, CYCLES, SAMPLES)

    def site_zero(times):
        if times[-1] > sol.t[-1]:
            raise ValueError("Insufficient observation time")
        return 1+sol.sol(times)[0]

    return observe, period, site_zero


def slope(x, y):
    """Least-squares slope with an intercept, along the last axis."""
    centered = x - x.mean(axis=-1, keepdims=True)
    return (centered*y).sum(axis=-1) / (centered**2).sum(axis=-1)


def estimates(trace, period):
    """Each row supplies one site, with consecutive cycles along axis -2."""
    normalized = trace / trace.mean(axis=-1, keepdims=True) - 1
    coefficients = np.fft.rfft(normalized, axis=-1) / trace.shape[-1]
    first, second = coefficients[..., 1], coefficients[..., 2]
    power = abs(first)**2
    time = period*np.arange(trace.shape[-2])
    energy = period*(np.cumsum(power, axis=-1) - power)
    beta = .5 * slope(time, 1/power)
    phase = np.unwrap(np.angle(first), axis=-1)
    chi = slope(energy, phase)
    omega = 2*np.pi / period
    slow = 2j*omega - omega**2 / (beta - 1j*(chi+omega))
    # Partial out constant and linear time from the cumulative power.
    # Its slope in the joint phase regression is the nonlinear phase rate.
    centered_time = time - time.mean()
    energy_slope = slope(time, energy)
    residual = (energy - energy.mean(axis=-1, keepdims=True)
                - energy_slope[..., None]*centered_time)
    chi_joint = slope(residual, phase)
    omega_joint = omega + slope(time, phase) - chi_joint*energy_slope
    corrected = (2j*omega_joint
                 - omega_joint**2 / (beta - 1j*(chi_joint+omega_joint)))
    gain = ((first.conj()**2*second).sum(axis=-1)
            / (power**2).sum(axis=-1))
    shape = 2j*omega - 1j*omega / gain
    if not np.isfinite([slow, shape, corrected]).all():
        raise ArithmeticError("Degenerate estimate")
    return {"drift": slow, "shape": shape, "joint": corrected}, omega_joint, beta, chi


def add_rows(rows, case, first_cycle, kind, level, data, reference_period, truth):
    predictions, estimated_frequency, beta, chi = estimates(data, reference_period)
    for method, values in predictions.items():
        errors = np.atleast_1d(abs(values-truth)/abs(truth))
        q10, median, q90 = np.quantile(errors, [.1, .5, .9])
        rows.append(dict(case=case, first_cycle=first_cycle, end_exclusive=2*first_cycle,
                         test=kind, level=level, method=method, count=errors.size,
                         relative_q10=q10, relative_median=median, relative_q90=q90,
                         relative_max=errors.max(), target_re=truth.real, target_im=truth.imag,
                         first_re=values[0].real, first_im=values[0].imag,
                         joint_omega_first=estimated_frequency[0],
                         drift_beta_first=beta[0], drift_chi_first=chi[0]))


def from_peaks(site_zero, n):
    """Use a scalar pilot on a fixed time grid, then sample in estimated cycles."""
    step = .25
    duration = 500.
    while True:
        t = np.arange(0, duration, step)
        x = site_zero(t)
        peaks = np.flatnonzero((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]))+1
        if len(peaks) >= n//2:
            break
        duration *= 2
    lo, hi = n//4, n//2
    reference = (t[peaks[hi-1]]-t[peaks[lo-1]])/(hi-lo)
    t = np.arange(n*SAMPLES, 2*n*SAMPLES)*(reference/SAMPLES)
    data = site_zero(t).reshape(1, n, SAMPLES)
    predictions, estimated, _, _ = estimates(data, reference)
    return 2*np.pi/reference, estimated[0], predictions["joint"][0]


def main():
    rng = np.random.default_rng(SEED)
    rows, pilots = [], []
    mixed_rng = np.random.default_rng(SEED+1)
    for case, j, spectrum, simplex in examples():
        observe, period, site_zero = trajectory(j, spectrum, simplex)
        clean = observe(period)
        pole = spectrum[2*j]
        for k in STARTS:
            add_rows(rows, case, k, "clean_sites", 0., clean[:, k:2*k], period, pole)
        print(case, "largest relative errors across sites on [800,1600)",
              *(f"{r['method']}={r['relative_max']:.5g}" for r in rows[-3:]), flush=True)
        for k in (200, 400, 800):
            coarse, fitted, value = from_peaks(site_zero, k)
            omega = spectrum[j].imag
            pilots.append(dict(case=case, first_cycle=k, omega=omega, pilot=coarse,
                               joint=fitted, pilot_error=abs(coarse/omega-1),
                               joint_frequency_error=abs(fitted/omega-1),
                               target_re=pole.real, target_im=pole.imag,
                               estimated_re=value.real, estimated_im=value.imag,
                               relative_pole_error=abs(value-pole)/abs(pole)))
        if case not in ("LV5a", "LV5b"):
            continue
        for k in STARTS:
            # Each noise realization is common to all estimators.
            noise = rng.standard_normal((N_REPLICATES, k, SAMPLES))
            for sigma in (1e-4, 1e-3):
                data = clean[0, k:2*k] + sigma*noise
                add_rows(rows, case, k, "measurement_sd", sigma, data, period, pole)
        for bias in (-1e-5, 1e-5):
            reference_period = period/(1+bias)
            shifted = observe(reference_period)
            for k in STARTS:
                add_rows(rows, case, k, "frequency_bias", bias, shifted[:1, k:2*k],
                         reference_period, pole)
            k = STARTS[-1]
            data = shifted[0, k:2*k] + .001*mixed_rng.standard_normal((N_REPLICATES,k,SAMPLES))
            add_rows(rows, case, k, "bias_with_sd_0.001", bias, data, reference_period, pole)
    with (OUT/"peak_pilot.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=pilots[0].keys())
        writer.writeheader()
        writer.writerows(pilots)
    with (OUT/"single_site.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
