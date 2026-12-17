"""Recompute Fig. 1 from site 0, and finite-window diagnostics for all nine systems."""
import csv
from pathlib import Path
import numpy as np

from single_site import SAMPLES, N_REPLICATES, STARTS, examples, trajectory, estimates

ROOT = Path(__file__).resolve().parent


def save(name, rows):
    with (ROOT / (name+'.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    n = STARTS[-1]
    with (ROOT / 'single_site.csv').open() as f:
        clean = [r for r in csv.DictReader(f) if r['test'] == 'clean_sites']
    curves, diagnostics, stress = [], [], []
    for case, j, spectrum, simplex in examples():
        observe, period, site_zero = trajectory(j, spectrum, simplex)
        omega, pole = 2*np.pi/period, spectrum[2*j]
        # No spatial projection: sample a scalar trace only.
        def window(T):
            return site_zero(np.arange(n*SAMPLES, 2*n*SAMPLES)*(T/SAMPLES)).reshape(n, SAMPLES)
        x = window(period)
        values, _, beta, chi = estimates(x, period)
        coeff = np.fft.rfft(x/x.mean(axis=1, keepdims=True)-1)/SAMPLES
        U, V = coeff[:, 1], coeff[:, 2]
        power = abs(U)**2
        S = period*(np.cumsum(power)-power)
        phase = np.unwrap(np.angle(U))
        H = 1j*omega/(2j*omega-pole)
        factor = omega/(abs(H)**2*abs(pole))
        row = dict(case=case, omega=omega, p_re=pole.real, p_im=pole.imag,
                   H_abs=abs(H), amplification=factor, median_V=np.median(abs(V)),
                   corr=np.corrcoef(np.arange(n), S)[0, 1], beta=beta, chi=chi,
                   site0_re=values['drift'].real, site0_im=values['drift'].imag,
                   site0_rel_error=abs(values['drift']/pole-1))
        for method in values:
            old, = [r for r in clean if r['case']==case and r['method']==method
                    and int(r['first_cycle'])==n]
            assert abs(values[method]-complex(float(old['first_re']),float(old['first_im']))) < 1e-8
            row[method+'_max'] = float(old['relative_max'])
        diagnostics.append(row)
        if case in ('LV5a','LV5b'):
            for i in range(n):
                curves.append(dict(case=case, cycle=n+i, U_re=U[i].real, U_im=U[i].imag,
                                   inverse_change=(1/power[i]-1/power[0])/(2*period),
                                   S=S[i], phase_change=phase[i]-phase[0]))
        if case == 'gain0.3':
            # The same standard normal draws are paired across methods and biases.
            noise = .001*np.random.default_rng(91707).standard_normal((N_REPLICATES,n,SAMPLES))
            for bias in (0., -1e-5, 1e-5):
                T = period/(1+bias)
                trial = estimates(window(T)+noise, T)[0]
                for method, p in trial.items():
                    err = abs(p/pole-1)
                    lo, med, hi = np.quantile(err, [.1,.5,.9])
                    stress.append(dict(case=case, site=0, first_cycle=n, count=N_REPLICATES,
                                       bias=bias, sigma=.001, method=method,
                                       q10=lo, median=med, q90=hi))
    save('site0_curves', curves)
    save('conditioning', diagnostics)
    save('paired_noise', stress)
    log2 = np.log(2)
    print('Limiting correlation',(.75-log2)/np.sqrt((1-2*log2**2)/12))
    for n in STARTS:
        for method in ('drift', 'joint', 'shape'):
            subset = [r for r in clean if int(r['first_cycle'])==n and r['method']==method]
            hardest = max(subset, key=lambda r:float(r['relative_max']))
            print(n, method, hardest['case'], float(hardest['relative_max']))


if __name__=='__main__':
    main()
