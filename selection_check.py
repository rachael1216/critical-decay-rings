"""Reproduce the zero-frequency selection figure using NumPy, SciPy and Matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from figure_style import BLUE, RUST, INK, configure, title
import numpy as np
from scipy.integrate import solve_ivp


N = 5
M = np.arange(N)
FOURIER = np.exp(-2j * np.pi * np.outer(M, M) / N)
N_STARTS = 5


def select(x0, xi, H):
    """Solve projected log equations by Newton steps inside the positive polygon."""
    v = np.zeros(2)
    for _ in range(60):
        p = xi + H @ v
        gradient = H.T @ np.log(p / x0)
        if np.linalg.norm(gradient) < 5e-14:
            return p
        hessian = H.T @ (H / p[:, None])
        direction = np.linalg.solve(hessian, gradient)
        step = 1.0
        while step > 1e-12:
            candidate = xi + H @ (v - step * direction)
            if candidate.min() > 0:
                residual = np.linalg.norm(H.T @ np.log(candidate / x0))
                if residual < np.linalg.norm(gradient):
                    break
            step *= 0.5
        else:
            raise RuntimeError("Newton search stalled.")
        v -= step * direction
    raise RuntimeError("Selector did not converge.")


def setup(kind):
    if kind == "LV":
        phi = (1 + np.sqrt(5)) / 2
        shift = np.roll(np.eye(N), 1, axis=0)
        C = np.eye(N) - shift / phi + shift @ shift
        xi = 1 / (2 - 1 / phi)
        return 1, xi, lambda t, x: x * (1 - C @ x)

    eig = np.array([0, -2 + 0.7j, 0, 0, -2 - 0.7j])
    G = ((FOURIER * eig) @ FOURIER.conj().T / N).real

    def replicator(t, x):
        payoff = G @ x
        return x * (payoff - x @ payoff)

    return 2, 1 / N, replicator


def initial_state(kind, k, xi, i):
    angle = 2 * np.pi * k * M / N
    phase = 2 * np.pi * (i + 0.20) / N
    profile = np.exp((0.65 + 0.10 * i) * np.cos(angle - phase)
                     + 0.73 * np.cos(2 * angle + 0.9 * phase + 0.4))
    return xi * profile if kind == "LV" else profile / profile.sum()


def compute(kind, i, k, xi, rhs, H):
    x0 = initial_state(kind, k, xi, i)
    p = select(x0, xi, H)
    t = np.linspace(0, 220, 1101)
    sol = solve_ivp(rhs, (0, t[-1]), x0, method="DOP853", t_eval=t,
                    rtol=2e-12, atol=2e-14, max_step=0.5)
    if not sol.success or sol.y.min() <= 0:
        raise RuntimeError(sol.message)
    # Probe the differential along a common unit direction, tangent to the simplex.
    direction = np.cos(2 * np.pi * k * M / N + 0.3 * i)
    direction += 0.6 * np.sin(4 * np.pi * k * M / N)
    direction -= direction.mean()
    direction /= np.linalg.norm(direction)
    eps = 1e-5 * xi
    difference = (select(x0 + eps * direction, xi, H)
                  - select(x0 - eps * direction, xi, H)) / (2 * eps)
    derivative = H @ np.linalg.solve(H.T @ (H / p[:, None]),
                                     H.T @ (direction / x0))
    sensitivity_error = np.linalg.norm(difference - derivative) / np.linalg.norm(derivative)
    endpoint_error = np.linalg.norm(sol.y[:, -1] - p) / np.linalg.norm(p)
    invariant_drift = np.linalg.norm(H.T @ np.log(sol.y / x0[:, None]), axis=0).max()
    return sol, p, np.array([endpoint_error, invariant_drift, sensitivity_error])


def main():
    configure()
    fig,axes=plt.subplots(1,3,figsize=(6.69,2.5),layout='constrained',
                          gridspec_kw={'width_ratios':(1,1,1.14)})
    title(axes[2],'c','Endpoint error')
    for ax,kind,letter,color in zip(axes[:2],('LV','Replicator'),'ab',(BLUE,RUST)):
        k,xi,rhs=setup(kind)
        fk=FOURIER[:,k]
        H=np.sqrt(2/N)*np.column_stack((fk.real,fk.imag))
        angles=np.pi+(2*np.arange(N+1)+1)*np.pi/N
        poly=np.exp(1j*angles)/(2*np.cos(np.pi/N))
        ax.fill(poly.real,poly.imag,facecolor='#f1f2f1',edgecolor='#777e81',lw=.9,zorder=-2)
        all_errors=[]
        for i in range(N_STARTS):
            sol,p,errors=compute(kind,i,k,xi,rhs,H)
            all_errors.append(errors)
            projected=fk.conj() @ sol.y / (N*xi)
            target=fk.conj() @ p / (N*xi)
            ax.plot(projected.real,projected.imag,color=color,lw=1.2)
            ax.plot(projected[0].real,projected[0].imag,'o',color=color,ms=3.8,mfc='white')
            ax.plot(target.real,target.imag,'x',color=INK,ms=4.8,mew=1.1)
            err=np.linalg.norm(sol.y-p[:,None],axis=0)/np.linalg.norm(p)
            # Show the entire integration, including the floating-point plateau.
            axes[2].semilogy(sol.t,np.where(err>0,err,np.nan),color=color,
                             ls='-' if kind=='LV' else '--',lw=.85,
                             label=kind if i==0 else None)
        print(kind,'max relative endpoint error / max log-invariant drift / '
              'max relative differential error:',np.max(all_errors,axis=0))
        title(ax,letter,f'{kind}, $j={k}$')
        ax.set(aspect='equal',xlim=(-.64,.68),ylim=(-.65,.65),
               xticks=[-.5,0,.5],yticks=[-.5,0,.5],xlabel=r'$\mathrm{Re}\,z/\xi$')
        if kind=='LV':
            ax.set_ylabel(r'$\mathrm{Im}\,z/\xi$')
        else:
            ax.tick_params(labelleft=False)
    axes[2].set(xlabel='Time $t$',ylabel=r'$\|x(t)-x^\ast\|_2/\|x^\ast\|_2$',
                xlim=(0,220),xticks=[0,100,200],yticks=[1.,1e-4,1e-8,1e-12,1e-16])
    axes[2].legend(loc='upper right',labelspacing=.2)
    fig.savefig(Path(__file__).with_name('selection_check.pdf'))
    plt.close(fig)


if __name__=='__main__':
    main()
