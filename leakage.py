"""Adjacent-cycle correction. See Sec. S1.7 for the error analysis and protocol.

The correction uses only the fundamental of the same sensor in the next
reference cycle. Both waveform estimators use the same n-1 response cycles.
New systems are integrated in log coordinates. No waveform fit uses p.
"""
import csv
from math import gcd
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from single_site import examples, trajectory, STARTS, estimates

OUT = Path(__file__).resolve().parent
TRIALS = 400
SEED = 20261215
# Case, number of sites, signed index, angular frequency, target, simplex.
# The remaining nonuniform modes have linear rate -1. The uniform LV rate
# is -1, and the uniform label is removed on the simplex.
EXTRA = [
    ("A",  4,  1, 1.25, -3.0+0j, False),
    ("B",  5, -1,  .80,  -.6+.2j, True),
    ("C",  6,  1, 1.40, -1.8+3.4j, False),
    ("D",  7,  2,  .65,  -.9-.7j, True),
    ("E",  8, -3, 1.10,  -.7+2.1j, False),
    ("F",  9,  1,  .95, -2.4-1.1j, True),
    ("G", 15,  3,  .55, -1.3+1.9j, False),
    ("H", 14, -2, 1.35, -1.1+2.7j, True),
]


def waveform(x, period):
    """One record along the final two axes. The returned estimates share a window."""
    samples = x.shape[-1]
    f = np.fft.rfft(x/x.mean(axis=-1, keepdims=True)-1, axis=-1)/samples
    a, v = f[...,1], f[...,:-1,2]
    step = np.diff(a, axis=-1)
    a = a[...,:-1]
    s = np.arange(samples)/samples
    def D(m):
        return np.mean(s*np.exp(-2j*np.pi*m*s))
    corrected = v-D(1)*step-D(3)*step.conj()
    omega = 2*np.pi/period
    def pole(second):
        H = (a.conj()**2*second).sum(-1)/(abs(a)**4).sum(-1)
        return 2j*omega-1j*omega/H
    return pole(v),pole(corrected)


def extra_solution(size,j,omega,p,simplex,refined=False):
    """Log abundances or independent log ratios. Return dense relative levels."""
    eig = np.full(size,-1.,complex)
    eig[j],eig[-j] = 1j*omega,-1j*omega
    eig[(2*j)%size],eig[(-2*j)%size] = p,p.conjugate()
    if simplex:
        eig[0] = 0.
    theta = 2*np.pi*np.arange(size)/size
    F = np.exp(-1j*theta[:,None]*np.arange(size)[None,:])
    full = (F*eig)@F.conj().T/size
    assert abs(full.imag).max()<1e-12
    matrix = full.real
    x0 = 1+.16*np.cos(j*theta+.37)+.025*np.sin(theta-.29)
    if simplex:
        def level(z):
            r = np.exp(np.concatenate([z,np.zeros_like(z[:1])],axis=0))
            return r/r.mean(axis=0)
        def fun(t,z):
            growth = matrix@(level(z)-1)
            return growth[:-1]-growth[-1]
        z0 = np.log(x0[:-1]/x0[-1])
    else:
        level = np.exp
        z0 = np.log(x0)
        def fun(t,z):
            return matrix@np.expm1(z)
    tol = 2e-12 if refined else 2e-11
    period = 2*np.pi/omega
    sol = solve_ivp(fun,(0.,(2*max(STARTS)+1)*period),z0,method="DOP853",
                    dense_output=True,rtol=tol,atol=.01*tol)
    if not sol.success:
        raise RuntimeError(sol.message)
    def observe(L):
        ts = np.arange(2*max(STARTS)*L)*(period/L)
        return level(sol.sol(ts)).reshape(size,-1,L)
    return observe,period


def clean_rows(case,kind,x,j,T,p,rows,refined=0):
    count,_,L = x.shape
    for n in (STARTS if not refined else [max(STARTS)]):
        data = x[:,n:2*n]
        uncorrected,corrected = waveform(data,T)
        drift = estimates(data,T)[0]["drift"]
        for k in range(count):
            row = dict(case=case,kind=kind,N=count,j=j,d=count//gcd(count,j),
                       omega=2*np.pi/T,target_re=p.real,target_im=p.imag,
                       L=L,first_cycle=n,response_cycles=n-1,site=k,refined=refined)
            for method,result in zip(("raw","corrected","drift"),(uncorrected,corrected,drift)):
                z=result[k]
                row[method+"_re"], row[method+"_im"]=z.real,z.imag
                row[method+"_error"]=abs(z/p-1)
            rows.append(row)


def noise_rows(case,x,T,p,rows,rng):
    """The same draws are used for all methods and both noise levels within a case."""
    n=max(STARTS)
    clean=x[0,n:2*n]
    noise=rng.standard_normal((TRIALS,*clean.shape))
    for sigma in [1e-4,1e-3]:
        y=clean+sigma*noise
        raw,corrected=waveform(y,T)
        drift=estimates(y,T)[0]["drift"]
        for method,z in zip(("raw","corrected","drift"),(raw,corrected,drift)):
            err=abs(z/p-1)
            if not np.isfinite(err).all():
                raise ValueError('Nonfinite noisy estimate')
            q10,median,q90=np.quantile(err,[.1,.5,.9])
            rows.append(dict(case=case,site=0,L=clean.shape[1],first_cycle=n,noise_sd=sigma,
                             trials=TRIALS,method=method,q10=q10,median=median,q90=q90,
                             above_ten_percent=int((err>.1).sum())))


def write(name,rows):
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    rows,stresses=[],[]
    for i,(case,N,j,omega,p,game) in enumerate(EXTRA):
        print("New spectrum",case,flush=True)
        obs,T=extra_solution(N,j,omega,p,game)
        for L in (5,6,12):
            data=obs(L)
            clean_rows(case,'new',data,j,T,p,rows)
        noise_rows(case,data,T,p,stresses,np.random.default_rng(SEED+i))
        finer,T=extra_solution(N,j,omega,p,game,refined=True)
        clean_rows(case,'new',finer(12),j,T,p,rows,refined=1)
    for i,(case,j,spec,game) in enumerate(examples()):
        print("Table S1",case,flush=True)
        obs,T,_=trajectory(j,spec,game)
        data=obs(T)
        clean_rows(case,'original',data,j,T,spec[2*j],rows)
        noise_rows(case,data,T,spec[2*j],stresses,np.random.default_rng(SEED+8+i))
    write('leakage',rows)
    write('leakage_noise',stresses)
    for group in ['new','original']:
        for n in STARTS:
            subset=[r for r in rows if r['first_cycle']==n and r['kind']==group and r['L']==12 and not r['refined']]
            print(group,n,len(subset),'raw, corrected, drift maxima in percent',
                  [round(100*max(r[m+'_error'] for r in subset),6) for m in ['raw','corrected','drift']])


if __name__=='__main__':
    main()
