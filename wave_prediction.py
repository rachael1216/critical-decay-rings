"""Use one site at threshold to predict the periodic branch above it.

Read single_site.csv and the independent shooting solutions in shooting.csv.
Equation parameters specify the equilibrium and linear pole at the test gain.
No off-threshold trajectory is used to infer either nonlinear coefficient.
"""
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT/"single_site.csv").open() as stream:
        fits = {row["case"]: row for row in csv.DictReader(stream)
                if row["test"] == "clean_sites" and row["first_cycle"] == "800"
                and row["method"] == "drift"}
    with (ROOT/"shooting.csv").open() as stream:
        orbits = list(csv.DictReader(stream))
    rows = []
    for orbit in orbits:
        g, h = float(orbit["g"]), float(orbit["h"])
        fit = fits[f"gain{g:g}"]
        beta, chi = float(fit["drift_beta_first"]), float(fit["drift_chi_first"])
        phi = (1+np.sqrt(5))/2
        c0 = (2-(phi-1)*g)/phi
        c = c0 + h
        xi0 = 1/(1-g+c0)
        u = np.exp(2j*np.pi/5)
        pole = -(1-g*u+c*u**2)/(1-g+c)
        mu, omega = pole.real, abs(pole.imag)
        predicted_swing = 4*xi0*np.sqrt(mu/beta)
        linear_period = 2*np.pi/omega
        predicted_period = 2*np.pi/(omega+mu*chi/beta)
        # Independent truncation benchmark, evaluated from the critical spectrum.
        j = 1 if (-(1-g*u+c0*u**2)*xi0).imag > 0 else -1
        omega0 = (-(1-g*u**j+c0*u**(2*j))*xi0).imag
        pole2 = -(1-g*u**(2*j)+c0*u**(4*j))*xi0
        cubic = -1j*omega0-omega0**2/(2j*omega0-pole2)
        exact_ratio = -cubic.imag/cubic.real
        analytic_period = 2*np.pi/(omega+mu*exact_ratio)
        measured_period = float(orbit["period"])
        measured_swing = float(orbit["measured_peak_to_peak"])
        rows.append(dict(g=g, h=h, beta=beta, chi=chi, growth=mu, linear_frequency=omega,
                         predicted_shift_per_growth=chi/beta,
                         observed_shift_per_growth=(2*np.pi/measured_period-omega)/mu,
                         measured_amplitude=measured_swing, predicted_amplitude=predicted_swing,
                         measured_period=measured_period, linear_period=linear_period,
                         predicted_period=predicted_period, exact_ratio=exact_ratio,
                         analytic_period=analytic_period,
                         analytic_period_error=abs(analytic_period/measured_period-1),
                         amplitude_error=abs(predicted_swing/measured_swing-1),
                         linear_period_error=abs(linear_period/measured_period-1),
                         corrected_period_error=abs(predicted_period/measured_period-1)))
        print(f"g={g:g}, h={h:g}, predicted T={predicted_period:.7f}, "
              f"observed T={measured_period:.7f}, "
              f"period errors {rows[-1]['linear_period_error']:.5%} -> "
              f"{rows[-1]['corrected_period_error']:.5%}")
    with (ROOT/"wave_prediction.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
