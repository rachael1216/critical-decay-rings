"""Use single-site estimates to predict a different experiment at spatial period five.

Read the calibrated and peak-based one-site results. Only omega and p enter
the predicted coefficient in relative population coordinates. A new input
phase sweep in the full ring supplies the independent comparison.
"""
import csv
from math import gcd
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from angular_prediction import fourth_order_terms
from single_site import examples, matrix


ROOT = Path(__file__).resolve().parent
OBSERVATION = 2.
AMPLITUDE = .01


def predicted(omega, pole):
    # In cyclic order 0, j, 2j, -2j, -j the physical linear spectrum
    # determines every nonuniform label. The uniform entry is immaterial.
    spectrum = np.array([0, 1j*omega, pole, pole.conjugate(), -1j*omega])
    return sum(fourth_order_terms(-spectrum, 1., OBSERVATION))


def measured(j, spectrum, simplex, points, rtol):
    n = len(spectrum)
    angles = 2*np.pi*np.arange(points)/points
    basis = np.exp(-2j*np.pi*j*np.arange(n)/n)
    perturbation = AMPLITUDE*np.real(basis[:, None]*np.exp(1j*angles))
    jacobian = matrix(spectrum)
    if simplex:
        perturbation = perturbation[:-1]

    def recover(flat):
        h = flat.reshape(perturbation.shape)
        return np.vstack((h, -h.sum(axis=0))) if simplex else h

    def rhs(_, flat):
        h = recover(flat)
        rate = jacobian @ h
        if simplex:
            rate -= ((1+h)*rate).mean(axis=0)
        result = (1+h)*rate
        return (result[:-1] if simplex else result).ravel()

    sol = solve_ivp(rhs, (0, OBSERVATION), perturbation.ravel(), method="DOP853",
                    rtol=rtol, atol=.01*rtol, t_eval=[OBSERVATION])
    if not sol.success:
        raise RuntimeError(sol.message)
    projection = basis.conj() @ recover(sol.y[:, -1])/n
    return (projection @ np.exp(4j*angles))/points/AMPLITUDE**4


def main():
    with (ROOT/"single_site.csv").open() as stream:
        fits = {r["case"]:complex(float(r["first_re"]), float(r["first_im"]))
                for r in csv.DictReader(stream) if r["method"] == "drift"
                and r["test"] == "clean_sites" and r["first_cycle"] == "800"}
    with (ROOT/"peak_pilot.csv").open() as stream:
        pilots = {r["case"]:(float(r["joint"]), complex(float(r["estimated_re"]),
                            float(r["estimated_im"]))) for r in csv.DictReader(stream)
                  if r["first_cycle"] == "800"}
    rows = []
    for name, j, spectrum, simplex in examples():
        if len(spectrum)//gcd(j, len(spectrum)) != 5:
            continue
        omega, true_p = spectrum[j].imag, spectrum[2*j]
        coefficients = {"calibrated": predicted(omega, fits[name]),
                        "from_peaks": predicted(*pilots[name]),
                        "true_spectrum": predicted(omega, true_p)}
        empirical = measured(j, spectrum, simplex, 128, 2e-13)
        coarse = measured(j, spectrum, simplex, 64, 2e-12)
        print(name, "relative complex errors", {m:abs(c/empirical-1)
                                               for m, c in coefficients.items()})
        for method, value in coefficients.items():
            rows.append(dict(case=name, method=method, time=OBSERVATION,
                             amplitude=AMPLITUDE, predicted_re=value.real,
                             predicted_im=value.imag, observed_re=empirical.real,
                             observed_im=empirical.imag,
                             relative_complex_error=abs(value/empirical-1),
                             grid_solver_difference=abs(coarse/empirical-1)))
    with (ROOT/"inferred_angular.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
