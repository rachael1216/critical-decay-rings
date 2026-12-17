"""Full-period shooting and Floquet validation for the five-site LV ring (r=1).

Run python3 shooting.py. Writes shooting.csv next to this script.
Requires NumPy and SciPy. All quantities are in the model's physical time.
"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root


def solve_orbit(g, h):
    """Return validation metrics, the dense augmented trajectory, and site peak times."""
    n = 5
    identity = np.eye(n)
    shift = np.roll(identity, 1, axis=0)
    phase = 2*np.pi*np.arange(n)/n
    phi = (1 + np.sqrt(5))/2
    c0 = (2 - (phi-1)*g)/phi
    xi0 = 1/(1-g+c0)
    u = np.exp(2j*np.pi/n)
    theta = (1-g*u+c0*u**2).imag
    harmonic = 1-g*u**2+c0*u**4
    t0 = 2*np.pi/(xi0*abs(theta))
    predicted = 4*xi0*abs(harmonic-2j*theta)/abs(theta)*np.sqrt(phi*h/(2*harmonic.real))
    c = c0 + h
    xi = 1/(1-g+c)
    matrix = identity - g*shift + c*(shift @ shift)
    mu = (-xi*(1-g*u+c*u**2)).real

    def flow(x):
        return x*(1 - matrix @ x)

    def augmented(_, state):
        x = state[:n]
        jac = np.diag(1 - matrix @ x) - x[:, None]*matrix
        tangent = jac @ state[n:].reshape(n, n)
        return np.r_[flow(x), tangent.ravel()]

    def integrate(x, period, rtol, dense=False):
        result = solve_ivp(augmented, (0, period), np.r_[x, identity.ravel()],
                           method='DOP853', rtol=rtol, atol=rtol/100,
                           dense_output=dense)
        if not result.success:
            raise RuntimeError(result.message)
        return result

    # The phase section is perpendicular to the sine component of the first mode.
    section = np.sin(phase)
    @lru_cache(maxsize=2)
    def endpoint(params):
        x = np.asarray(params[:n])
        period = params[-1]
        y = integrate(x, period, 2e-12).y[:, -1]
        x1 = y[:n]
        residual = np.r_[x1-x, section @ (x-xi)]
        jacobian = np.zeros((n+1, n+1))
        jacobian[:n, :n] = y[n:].reshape(n, n) - identity
        jacobian[:n, n] = flow(x1)
        jacobian[n, :n] = section
        return residual, jacobian

    guess = np.r_[xi + predicted/2*np.cos(phase), t0]
    solved = root(lambda p: endpoint(tuple(p))[0], guess,
                  jac=lambda p: endpoint(tuple(p))[1], tol=2e-11)
    if np.max(np.abs(solved.fun)) > 2e-10:
        raise RuntimeError(solved.message)
    x, period = solved.x[:n], solved.x[-1]
    # Reintegrate at a tighter tolerance independently of the root solver.
    check = integrate(x, period, 2e-13, dense=True)
    final = check.y[:, -1]
    residual = np.linalg.norm(final[:n]-x, ord=np.inf)
    multipliers = np.linalg.eigvals(final[n:].reshape(n, n))
    neutral = np.argmin(abs(multipliers-1))
    neutral_error = abs(multipliers[neutral]-1)
    other = max(abs(np.delete(multipliers, neutral)))
    relaxation = -np.log(other)/period

    grid = np.linspace(0, period, 501)
    states = check.sol(grid)[:n]
    velocities = states*(1-matrix @ states)
    peaks, swings = [], []
    for site in range(n):
        vel = velocities[site]
        turning = []
        for direction in (1, -1):
            mask = (direction*vel[:-1] > 0) & (direction*vel[1:] <= 0)
            intervals = np.flatnonzero(mask)
            if len(intervals) != 1:
                raise RuntimeError('Expected one peak and one trough per site.')
            i = intervals[0]
            turning.append(brentq(lambda t: flow(check.sol(t)[:n])[site],
                                  grid[i], grid[i+1], xtol=5e-14))
        peak, trough = turning
        peaks.append(peak)
        swings.append(check.sol(peak)[site] - check.sol(trough)[site])
    peak_phase = ((np.array(peaks)-peaks[0])/period) % 1
    order = np.argsort(peak_phase)
    expected = (-int(np.sign(theta))*np.arange(n)) % n
    lag_error = np.max(abs((peak_phase[order]-np.arange(n)/n + 0.5) % 1 - 0.5))
    amplitude = np.mean(swings)
    if not (residual < 2e-10 and 0.7 < amplitude/predicted < 1.3
            and 0.7 < period/t0 < 1.3 and neutral_error < 2e-9
            and other < 1 and np.array_equal(order, expected) and lag_error < 1e-8):
        raise RuntimeError('Independent periodic-orbit checks failed.')
    metrics = dict(g=g, h=h, onset_c=c0, onset_period=t0, period=period,
                predicted_peak_to_peak=predicted, measured_peak_to_peak=amplitude,
                amplitude_ratio=amplitude/predicted, period_ratio=period/t0,
                radial_multiplier=other, measured_rate=relaxation,
                predicted_rate=2*mu, rate_ratio=relaxation/(2*mu),
                peak_order='-'.join(map(str, order)), max_phase_error=lag_error,
                closure_inf=residual, neutral_error=neutral_error,
                min_component=states.min())
    return metrics, check.sol, np.asarray(peaks)


def shoot(g, h):
    return solve_orbit(g, h)[0]


if __name__ == '__main__':
    rows = [shoot(g, h) for g in (0.3, 1.0) for h in (0.0005, 0.002)]
    path = Path(__file__).with_name('shooting.csv')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print('g={g:.1f}, h={h:g}, T={period:.6f}, amplitude ratio={amplitude_ratio:.5f}, '
              'rate ratio={rate_ratio:.5f}, peaks={peak_order}'.format(**row))
