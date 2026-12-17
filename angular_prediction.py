"""Finite-time fourth-order response on a five-site LV ring, including its phase."""
import csv
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm


def fourth_order_terms(eigenvalues, equilibrium, time):
    """Exact variation equations on fourth-degree monomials, evaluated by matrix exponential."""
    n = len(eigenvalues)
    interaction = eigenvalues[(-np.arange(1, 5)) % n]
    r1, r2, r3, _ = interaction
    b1, b2, b3, b4 = -equilibrium * interaction
    # Coordinates: a1^4, a1^2*a2, a2^2, a1*a3, a4^(1,3), a4^(2,2).
    generator = np.diag([4*b1, 2*b1+b2, 2*b2, b1+b3, b4, b4])
    generator[1, 0] = -r1
    generator[2, 1] = -2*r1
    generator[3, 1] = -(r1+r2)
    generator[4, 3] = -(r1+r3)
    generator[5, 2] = -r2
    return expm(time*generator)[4:, 0]/16


def measure(C, amplitude, equilibrium, time, n_angles, tolerance):
    n = len(C)
    angles = 2*np.pi*np.arange(n_angles)/n_angles
    f = np.exp(-2j*np.pi*np.arange(n)/n)
    initial = amplitude*np.real(f[:, None] * np.exp(1j*angles))
    def rhs(_, flat):
        y = flat.reshape(initial.shape)
        return (-(equilibrium+y)*(C@y)).ravel()
    sol = solve_ivp(rhs, (0, time), initial.ravel(), method="DOP853",
                    atol=tolerance*0.01, rtol=tolerance, t_eval=[time])
    if not sol.success:
        raise RuntimeError(sol.message)
    displacement = sol.y[:, -1].reshape(initial.shape)
    Z = f.conj() @ displacement / n
    return np.mean(Z * np.exp(4j*angles))


def run():
    n, equilibrium, time = 5, 1., 2.
    idx = np.arange(n)
    F = np.exp(-2j*np.pi*np.outer(idx, idx)/n)
    shift = np.roll(np.eye(n), 1, axis=0)
    phi = (1+np.sqrt(5))/2
    g, c = 1., (3-phi)/phi
    roots = np.exp(2j*np.pi*idx/n)
    prescribed = np.array([1., -1j, 1-2j, 1+2j, 1j])
    cases = [
        ("prescribed", prescribed, ((F*prescribed) @ F.conj().T/n).real),
        ("two_gain", 1-g*roots+c*roots**2, np.eye(n)-g*shift+c*(shift@shift))
    ]
    rows = []
    for name, eigenvalues, matrix in cases:
        mixed, doubled = fourth_order_terms(eigenvalues, equilibrium, time)
        coefficient = mixed + doubled
        print(name, "coefficient", coefficient, "1+3", mixed, "2+2", doubled)
        for A in (.01, .02, .04, .08, .16):
            observed = measure(matrix, A, equilibrium, time, 64, 2e-12)
            refined = measure(matrix, A, equilibrium, time, 128, 2e-13)
            normalized = refined / A**4
            rel_error = abs(normalized/coefficient - 1)
            phase_error = np.degrees(np.angle(normalized/coefficient))
            numerical_difference = abs(observed-refined)/abs(refined)
            rows.append(dict(model=name, amplitude=A, time=time,
                             predicted_coefficient_re=coefficient.real,
                             predicted_coefficient_im=coefficient.imag,
                             channel13_re=mixed.real, channel13_im=mixed.imag,
                             channel22_re=doubled.real, channel22_im=doubled.imag,
                             measured_Z_minus4_re=refined.real,
                             measured_Z_minus4_im=refined.imag,
                             measured_coefficient_re=normalized.real,
                             measured_coefficient_im=normalized.imag,
                             relative_complex_error=rel_error,
                             phase_error_degrees=phase_error,
                             relative_grid_solver_difference=numerical_difference))
            print(f"  A={A:.2f}: measured/A^4={normalized.real:.8f}"
                  f"{normalized.imag:+.8f}j  rel={rel_error:.4g} "
                  f"phase_error(deg)={phase_error:.5f}  grid/tol={numerical_difference:.2g}")
    with Path(__file__).with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    run()
