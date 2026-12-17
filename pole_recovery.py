"""Infer a damped second-harmonic pole from a five-site LV transient.

Run with Python 3, NumPy and SciPy. Results go to pole_recovery.csv.
Only the data generator receives the stable pole.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp


def generate(stable_pole, samples_per_period=12, periods=1600):
    n = 5
    fourier = np.exp(-2j * np.pi * np.outer(np.arange(n), np.arange(n)) / n)
    # Spectrum of the interaction C. The physical Jacobian at x=1 is -C.
    eigenvalues = [1, -1j, -stable_pole, -stable_pole.conjugate(), 1j]
    interaction = ((fourier * eigenvalues) @ fourier.conj().T / n).real
    times = np.arange(samples_per_period * periods + 1) * (
        2 * np.pi / samples_per_period)
    initial = 0.12 * fourier[:, 1].real
    # y=x-1, so the full five-dimensional vector field is quadratic.
    result = solve_ivp(lambda t, y: -(1+y) * (interaction @ y),
                       (0, times[-1]), initial, t_eval=times, method="DOP853",
                       rtol=2e-11, atol=2e-13)
    if not result.success:
        raise RuntimeError(result.message)
    return times, result.y


def period_averages(times, displacement, omega):
    """Mean time, inverse squared per-site RMS, and demodulated phase per period."""
    n = displacement.shape[0]
    q = np.exp(-2j*np.pi*np.arange(n)/n) / np.sqrt(n)
    mode = q.conj() @ displacement
    phase = np.unwrap(np.angle(mode * np.exp(-1j*omega*times)))
    rms_squared = np.mean(displacement**2, axis=0)
    samples_per_period = round(2*np.pi / (omega*(times[1]-times[0])))

    def cycle_means(values):
        return values[:-1].reshape(-1, samples_per_period).mean(axis=1)

    return cycle_means(times), cycle_means(1/rms_squared), cycle_means(phase)


def recover(times, displacement, omega, b, start_cycle, end_cycle):
    n = displacement.shape[0]
    t, inv_rms, phase_residual = (v[start_cycle:end_cycle] for v in
                                  period_averages(times, displacement, omega))
    # Physical transient laws are R^-2 ~ n*kappa*t and
    # arg(q^*y)-omega*t ~ [nu/(2*kappa)] log t + constant.
    kappa = np.polyfit(t, inv_rms, 1)[0]/n
    log_slope = np.polyfit(np.log(t), phase_residual, 1)[0]
    nu = 2*kappa*log_slope
    theta = omega/b
    numerator = theta**2/n
    offset = theta/(n*b)
    alpha_delta = numerator/(kappa-1j*(nu+offset))
    inferred = -alpha_delta.real + 1j*(2*omega-alpha_delta.imag)
    return kappa, log_slope, inferred


def main():
    rows = []
    for truth in (-1+1j, -1+3j):
        times, y = generate(truth)
        for first, last in ((400, 800), (800, 1600), (1200, 1600)):
            kappa, log_slope, estimate = recover(times, y, 1.0, -1.0, first, last)
            rows.append({
                "true_re": truth.real, "true_im": truth.imag,
                "first_cycle": first, "end_cycle_exclusive": last,
                "kappa_est": kappa, "log_phase_slope_est": log_slope,
                "pole_re_est": estimate.real, "pole_im_est": estimate.imag,
                "rel_complex_error": abs(estimate-truth)/abs(truth)})
            print(f"pole {truth}, cycles [{first},{last}): kappa {kappa:.6f}, "
                  f"phase slope {log_slope:.6f}, pole {estimate:.6f}, "
                  f"relative error {rows[-1]['rel_complex_error']:.3%}")
    destination = Path(__file__).with_name("pole_recovery.csv")
    with destination.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
