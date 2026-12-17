"""Compare local critical dynamics of four circulant LV rings. Run after inferred_angular.py."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from figure_style import BLUE, RUST, TEAL, GRAY, INK, configure, title

# Eigenvalues of C in the manuscript's Fourier convention, f_j(m)=exp(-2πijm/N).
# In all cases the physical-time Jacobian is -C, the equilibrium is 1, and r=1.
CASES = [
    (4, 1, [1, -1j, 1, 1j]),
    (5, 1, [1, -1j, 1-2j, 1+2j, 1j]),
    (6, 1, [1, -1j, 1-2j, 1.5, 1+2j, 1j]),
    (6, 2, [1, 1-2j, -1j, 1.5, 1j, 1+2j]),
]
OUT = Path(__file__).resolve().parent
PERIOD = 2*np.pi
CYCLES = 320
SAMPLES = 24


def solve(n, k, spectrum, tolerance, equilibrium=1.0):
    fm = np.exp(-2j*np.pi*np.outer(np.arange(n), np.arange(n))/n)
    matrix = np.real_if_close((fm*np.asarray(spectrum)) @ fm.conj().T/n).real
    initial = 0.12*equilibrium*fm[:, k].real
    times = np.arange(CYCLES*SAMPLES+1)*PERIOD/SAMPLES

    def dynamics(t, y):
        return -(equilibrium+y)*(matrix @ y)

    result = solve_ivp(dynamics, (0, times[-1]), initial, method="DOP853",
                       t_eval=times, rtol=tolerance, atol=tolerance*0.01)
    if not result.success:
        raise RuntimeError(result.message)
    modes = fm.conj().T @ result.y/n
    power = np.abs(modes)**2
    rms2 = np.sum(power, axis=0)
    # Average the measured inverse squared RMS over whole linear periods.
    tm = times[:-1].reshape(-1, SAMPLES).mean(axis=1)
    inv = (1/rms2[:-1]).reshape(-1, SAMPLES).mean(axis=1)
    late = tm > times[-1]/2
    slope = np.polyfit(tm[late], inv[late], 1)[0]
    log_integral = np.sum(np.log1p(result.y/equilibrium), axis=0)
    return times, power, tm, inv, slope, np.ptp(log_integral), result.y


def phase_harmonics(n, spectrum):
    """Sweep the initial phase at fixed observation time, isolating response harmonic -4."""
    phases = 2*np.pi*np.arange(64)/64
    fm = np.exp(-2j*np.pi*np.outer(np.arange(n), np.arange(n))/n)
    matrix = ((fm*np.asarray(spectrum)) @ fm.conj().T/n).real
    results = []
    for amplitude in (0.04, 0.08, 0.16):
        initial = amplitude*(fm[:, 1, None]*np.exp(1j*phases)).real

        def batch(t, state):
            y = state.reshape(n, -1)
            return (-(1+y)*(matrix @ y)).ravel()

        solution = solve_ivp(batch, (0, 2), initial.ravel(), method="DOP853",
                             rtol=1e-12, atol=1e-14, t_eval=[2])
        if not solution.success:
            raise RuntimeError(solution.message)
        response = fm[:, 1].conj() @ solution.y[:, -1].reshape(n, -1)/n
        results.append(abs(np.mean(response*np.exp(4j*phases))))
    return np.asarray(results)


def original_ring_comparison():
    """Use the two-gain LV ring, r=1, on the E1 boundary, with physical frequency one."""
    for n in (4, 5, 6):
        phase = np.exp(2j*np.pi*np.arange(n)/n)

        def parameters(g):
            c = (g*phase[1].real-1)/(phase[1]**2).real
            return c, 1-g*phase+c*phase**2

        def frequency_condition(g):
            _, lam = parameters(g)
            return abs(lam[1].imag) - lam[0].real

        g = brentq(frequency_condition, 0.85 if n != 6 else 1.01, 1.48)
        c, lam = parameters(g)
        xi = 1/lam[0].real
        theta = lam[1].imag
        predicted = theta**2*lam[2].real/(xi*abs(lam[2]-2j*theta)**2)
        slope = solve(n, 1, lam, 2e-10, equilibrium=xi)[4]
        print(f"the two-gain LV ring, N={n}, g={g:.8f}, c={c:.8f}, omega={xi*abs(theta):.6f}, "
              f"RMS prefactors {predicted**-.5:.6f} vs {slope**-.5:.6f}")


def main():
    configure()
    fig, axes = plt.subplots(1,3,figsize=(6.69,2.43),layout='constrained')
    pred, (angular_ax,errors) = plt.subplots(1,2,figsize=(6.69,2.89),gridspec_kw={'width_ratios':[1.,1.1]})
    pred.subplots_adjust(left=.099,right=.975,top=.872,bottom=.294,wspace=.39)
    energies, rates, portrait = axes.flat
    title(energies, 'a', 'Modal energy')
    title(rates, 'b', 'Relaxation')
    title(angular_ax, 'a', 'Initial-phase sweep at $t=2$')
    title(portrait, 'c', 'Period-three profile')
    amplitudes = np.array([.04,.08,.16])
    for i, (n,k,spectrum) in enumerate(CASES):
        t,power,tm,inv,slope,invariant_drift,states = solve(n,k,spectrum,2e-10)
        fine_slope = solve(n,k,spectrum,2e-11)[4]
        color,marker = [(GRAY,'o'),(BLUE,'o'),(RUST,'s'),(TEAL,'^')][i]
        if i < 3:
            response = phase_harmonics(n,spectrum)
            print(f'N={n}, k={k}, |Z_-4|:',response)
            h = spectrum[2*k%n]
            predicted = h.real/abs(h+2j)**2
            print(f'slope {slope:.8f}, tighter {fine_slope:.8f}, prediction {predicted:.8f}, '
                  f'RMS prefactors {predicted**-.5:.8f} and {slope**-.5:.8f}')
            rate_kwargs = dict(lw=1.4) if i < 2 else dict(marker='s', mfc='white', ms=3.4,
                                                          ls='none', markevery=(12,32))
            rates.plot(tm,inv-inv[0],color=color,label=f'$N={n}$',**rate_kwargs)
            if i == 1:
                angular_ax.plot(amplitudes,response/amplitudes**4,'o-',color=BLUE,label='Prescribed, $N=5$')
            else:
                angular_ax.plot(amplitudes,response/amplitudes**4, 'o' if i==0 else '+',
                                color=GRAY if i==0 else RUST, mfc='none', mew=.9,
                                label='$N=4,6$' if i==0 else None)
        else:
            print(f'N={n}, k={k}, slope {slope:.8f}, tighter {fine_slope:.8f}, '
                  f'log-invariant range {invariant_drift:.4g}')
            x = 1+states[:3]
            level = np.prod(x[:,0])
            grid = np.linspace(.85,1.15,260)
            xx,yy = np.meshgrid(grid,grid)
            portrait.contour(xx,yy,xx*yy*(3-xx-yy),levels=[level],colors=[INK],linewidths=1.3)
            late = slice(-SAMPLES-1,-1,2)
            portrait.plot(x[0,late],x[1,late], 'o', ms=3.5, mfc='white',mec=TEAL,mew=1)
            portrait.plot(1,1,'+',color=GRAY,ms=6)
            portrait.set(xlabel='$x_0$',ylabel='$x_1$',xlim=(.85,1.15),ylim=(.85,1.15),
                         xticks=[.9,1,1.1],yticks=[.9,1,1.1],aspect='equal')
        if (n,k)==(6,1):
            keep = (t>0)&(t<26)
            for m,c,ls in ((1,BLUE,'-'),(2,RUST,'--'),(3,TEAL,'-')):
                modal = power[m] if m==3 else power[m]+power[-m]
                energies.semilogy(t[keep],modal[keep],color=c,ls=ls,label=f'$E_{m}$')
    phi=(1+np.sqrt(5))/2
    c=(2-(phi-1))/phi
    roots=np.exp(2j*np.pi*np.arange(5)/5)
    original=phase_harmonics(5,1-roots+c*roots**2)
    print('Two-gain five-site |Z_-4|:',original)
    angular_ax.plot(amplitudes,original/amplitudes**4,'s--',color=RUST,
                    mfc='white',label='Two gains, $N=5$')
    energies.set(xlabel='Time $t$',ylabel='Mean-square displacement',xlim=(0,26),
                 yticks=[1e-12,1e-9,1e-6,1e-3],ylim=(2e-13,4e-2))
    energies.legend(loc='lower right', ncol=3, columnspacing=.5, fontsize=8, handlelength=1.15)
    rates.set(xlabel='Time $t$',ylabel=r'$\langle R^{-2}\rangle_t-\langle R^{-2}\rangle_0$',
              xlim=(0,2020),ylim=(-40,2120))
    rates.legend(loc='upper left',ncol=1,labelspacing=.23,fontsize=8)
    from angular_prediction import fourth_order_terms
    import csv
    for eig, color in [(CASES[1][2], BLUE), (1-roots+c*roots**2,RUST)]:
        limit = abs(sum(fourth_order_terms(np.array(eig),1.,2.)))
        angular_ax.axhline(limit,color=color,lw=.85,ls=':',zorder=.5)
    angular_ax.set(xlabel='Input amplitude $A$',ylabel=r'$|Z_{-4}|/A^4$',
                   xticks=amplitudes,xlim=(.027,.177),ylim=(-.002,.031))
    angular_ax.legend(loc='center left',ncol=1,labelspacing=.25, fontsize=8.3)
    title(errors,'b','Prediction from one site')
    with (OUT/'inferred_angular.csv').open() as f:
        data = list(csv.DictReader(f))
    cases = ['LV5a','LV5b','LV5z','LV10','Rep5','gain0.3','gain1']
    for method,label,marker,color,dx in [('calibrated','Calibrated frequency','o',BLUE,-.16),
                                      ('from_peaks','Peak-based frequency','^',RUST,.16),
                                      ('true_spectrum','Known spectrum','s',GRAY,0)]:
        table = {r['case']:100*float(r['relative_complex_error']) for r in data if r['method']==method}
        errors.plot(np.arange(7)+dx,[table[k] for k in cases],marker, color=color,
                    ms=4.6, mfc=color if method=='calibrated' else 'white',label=label)
    errors.set(yscale='log', xlim=(-.55,6.55),ylim=(.001,.85),xticks=np.arange(7),
               xticklabels=['2','3','4','6','7','8','9'],xlabel='System in Table S1',
               ylabel='Complex response error (%)')
    errors.set_yticks([.001,.01,.1,.5],['0.001','0.01','0.1','0.5'])
    errors.set_axisbelow(True)
    errors.grid(axis='y',color='#dee1e3',lw=.55)
    errors.minorticks_off()
    pred.legend(*errors.get_legend_handles_labels(),loc='lower center',ncol=3,
                handlelength=1.,columnspacing=2.,fontsize=9.1,bbox_to_anchor=(.527,-.005))
    pred.savefig(OUT/'prediction.pdf',metadata={'CreationDate':None})
    plt.close(pred)
    fig.savefig(OUT/'ring_comparison.pdf',metadata={'CreationDate':None})
    plt.close(fig)
    original_ring_comparison()


if __name__=='__main__':
    main()
