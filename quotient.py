"""Compare independent finite LV rings with identical dynamics on repeated profiles.

Run python3 quotient.py to regenerate quotient.pdf and quotient.csv (NumPy,
SciPy, Matplotlib). Spectra below belong to C, and J=-C, r=xi=1.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from figure_style import BLUE, RUST, TEAL, INK, GRAY, configure, title


OUT = Path(__file__).resolve().parent
BASE = [(5, 1, [1, -1j, 1-2j, 1+2j, 1j]),
        (6, 1, [1, -1j, 1-2j, 1.5, 1+2j, 1j]),
        (6, 2, [1, 1-2j, -1j, 1.5, 1j, 1+2j])]
PERIOD = 2*np.pi
TIMES = np.arange(80*24 + 1)*PERIOD/24
CUES = 2*np.pi*np.arange(64)/64


def matrix(spectrum):
    n = len(spectrum)
    fourier = np.exp(-2j*np.pi*np.outer(np.arange(n), np.arange(n))/n)
    raw = ((fourier*np.asarray(spectrum)) @ fourier.conj().T)/n
    assert np.max(abs(raw.imag)) < 1e-12
    return raw.real


def extended(spectrum):
    n = len(spectrum)
    angle = np.pi*np.arange(2*n)/n
    # Even Fourier labels describe the n-periodic subspace; all odd labels
    # have a uniformly damped real part with conjugate-symmetric frequencies.
    eigenvalues = (1.4+.15*np.cos(angle)) + .35j*np.sin(angle)
    eigenvalues[::2] = spectrum
    return eigenvalues


def integrate(c, initial, times):
    shape = initial.shape
    def lv(_, flat):
        y = flat.reshape(shape)
        return (-(1+y)*(c @ y)).ravel()
    solution = solve_ivp(lv, (0, times[-1]), initial.ravel(),
                         method='DOP853', t_eval=times, rtol=2e-11, atol=2e-13)
    if not solution.success:
        raise RuntimeError(solution.message)
    return solution.y.reshape(shape + (-1,))


def fundamental(n, k):
    return np.exp(-2j*np.pi*np.arange(n)*k/n)


def angular_coefficient(c, k, amplitude):
    f = fundamental(len(c), k)
    initial = amplitude*np.real(f[:, None]*np.exp(1j*CUES))
    y = integrate(c, initial, [2.])[:, :, -1]
    z = f.conj() @ y/len(c)
    return abs(np.mean(z*np.exp(4j*CUES)))


def rms(y):
    return np.sqrt(np.mean(y*y, axis=0))


def period_average(vec):
    return vec[:-1].reshape(-1, 24).mean(axis=1)


def experiment(n, k, spectrum):
    c, enlarged = matrix(spectrum), matrix(extended(spectrum))
    # Construct the fundamental independently on each spatial grid.
    y = integrate(c, .12*fundamental(n, k).real, TIMES)
    yy = integrate(enlarged, .12*fundamental(2*n, 2*k).real, TIMES)
    per_node, full_per_node = rms(y), rms(yy)
    small_curve = 1/np.sqrt(period_average(per_node**-2))
    large_curve = 1/np.sqrt(period_average(full_per_node**-2))
    harmonics = np.array([[angular_coefficient(m, idx, a) for a in (.04, .08, .16)]
                           for m, idx in ((c, k), (enlarged, 2*k))])
    norm_ratio = np.linalg.norm(yy, axis=0)/np.linalg.norm(y, axis=0)
    row = dict(n=n, k=k, full_n=2*n, full_k=2*k, spatial_period=n//np.gcd(n,k),
               max_node_difference=np.max(abs(yy - np.tile(y, (2, 1)))),
               max_rms_difference=np.max(abs(full_per_node-per_node)),
               min_euclidean_ratio=norm_ratio.min(), max_euclidean_ratio=norm_ratio.max(),
               final_rms_small=per_node[-1], final_rms_large=full_per_node[-1],
               small_Zminus4_A016=harmonics[0, -1], large_Zminus4_A016=harmonics[1, -1])
    assert row['max_node_difference'] < 5e-9
    return row, small_curve, large_curve, harmonics


def transverse_test():
    n, k, spectrum = BASE[0]
    c = matrix(extended(spectrum))
    times = np.linspace(0, 10., 251)
    base = .12*fundamental(2*n, 2*k).real
    v = np.cos(2*np.pi*np.arange(2*n)/(2*n)) + .4*np.sin(6*np.pi*np.arange(2*n)/(2*n))
    perturbed = integrate(c, base + 1e-3*v/rms(v), times)
    exact = integrate(c, base, times)
    parallel = .5*(perturbed + np.roll(perturbed, n, axis=0))
    off = rms(perturbed-parallel)
    return times, off, rms(parallel-exact)


def main():
    configure()
    all_cases = [experiment(*config) for config in BASE]
    with (OUT/'quotient.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(all_cases[0][0]))
        writer.writeheader()
        writer.writerows(item[0] for item in all_cases)
    fig,(spatial,decay,transverse) = plt.subplots(1,3,figsize=(6.69,2.35),layout='constrained')
    title(spatial,'a','Five-site translation')
    title(decay,'b','RMS relaxation')
    title(transverse,'c','Transverse perturbation')
    for n,matrix_c,k,marker in ((5,matrix(BASE[0][2]),1,'o'),
                                (10,matrix(extended(BASE[0][2])),2,'s')):
        snapshot=integrate(matrix_c,.12*fundamental(n,k).real,[2.])[:,0]
        if n==10:
            spatial.plot(range(n),snapshot,'-',color=GRAY,lw=.7,zorder=0)
        spatial.plot(range(n),snapshot,marker,ms=3.4 if n==5 else 5.8,mew=1,
                     color=INK if n==5 else BLUE,mfc=INK if n==5 else 'none',label=f'$N={n}$')
    spatial.axvline(4.5,ls=':',lw=.9,color=GRAY)
    spatial.set(xlabel='Site $m$',ylabel='$x_m(2)-1$',xticks=[0,2,4,6,8],xlim=(-.5,9.5),
                ylim=(-.195,.147),yticks=[-.1,0,.1])
    spatial.legend(loc='lower center',ncol=2,columnspacing=1)
    for idx,(row,small,large,values) in enumerate(all_cases):
        d=row['spatial_period']
        col,mark=(BLUE,'o') if d==5 else ((RUST,'s') if d==6 else (TEAL,'^'))
        cycles=np.arange(80)+.5
        decay.plot(cycles,small,lw=1.2,color=col)
        section=slice(2+idx*3,None,16)
        decay.plot(cycles[section],large[section],marker=mark,mfc='white',mec=col,
                   mew=.9,ls='none',ms=4,label=f'$d={d}$')
        print(row)
    decay.set(xlabel='Linear periods',ylabel=r'$\langle R^{-2}\rangle^{-1/2}$',
              xlim=(0,80),ylim=(.036,.09),yticks=[.04,.06,.08])
    decay.legend(loc='lower left',handlelength=.7,labelspacing=.2)
    t,off,parallel_error=transverse_test()
    transverse.semilogy(t,off,color=BLUE,label=r'$R_\perp$')
    transverse.semilogy(t[1:],parallel_error[1:],color=RUST,ls='--',label=r'$D_\parallel$')
    transverse.set(xlabel='Time $t$',ylabel='RMS displacement',xlim=(0,10),
                   ylim=(2e-10,2.5e-3),yticks=[1e-9,1e-7,1e-5,1e-3])
    transverse.legend(loc='upper right',labelspacing=.2)
    print(f'Ten-site transverse RMS: initial {off[0]:.7g}, t=10 {off[-1]:.7g}; '
          f'peak longitudinal RMS deviation {parallel_error.max():.7g}')
    fig.savefig(OUT/'quotient.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
