"""Recover the physical rates in the oriented five-site model at onset.

Only the calibrated positive frequency and the estimated damped pole
are arguments of recover(). The remaining columns are for validation.
"""
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
theta = 2 * math.pi / 5
s1, s2 = math.sin(theta), math.sin(2*theta)
a1, a2 = math.cos(theta), math.cos(2*theta)


def recover(omega, p):
    if omega <= 0 or p.imag == 0:
        raise ValueError("A nonzero carrier and a nonreal doubled pole are required")
    j = 1 if p.imag > 0 else -1
    scale = j / (s1**2 + s2**2)
    u = scale * (s1*omega + s2*p.imag)
    v = scale * (s1*p.imag - s2*omega)
    xi = a1*u - a2*v
    if xi == 0:
        raise ValueError("Singular equilibrium scaling")
    return j, u/xi, v/xi, xi-u+v, p.real + (a1-a2)*(u+v)


def evaluate():
    with (ROOT / 'leakage.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            if (row['case'] not in ('gain0.3','gain1') or row['L'] != '12'
                    or row['refined'] != '0' or row['first_cycle'] != '800'):
                continue
            w = float(row['omega'])
            measured = complex(float(row['drift_re']), float(row['drift_im']))
            j,g,c,r,delta = recover(w,measured)
            truth = complex(float(row['target_re']),float(row['target_im']))
            g0 = float(row['case'][4:])
            c0 = (a1*g0-1)/a2
            reference = (int(row['j']),g0,c0,1.,0.)
            if max(abs(x-y) for x,y in zip(recover(w,truth),reference)) > 1e-12:
                raise ValueError('Inconsistent exact spectrum')
            yield dict(case=row['case'], site=int(row['site']),omega=w,
                       estimated_p_re=measured.real,estimated_p_im=measured.imag,
                       estimated_j=j,estimated_g=g,estimated_c=c,estimated_r=r,
                       residual=delta, true_j=reference[0],true_g=g0,true_c=c0,true_r=1.,
                       error_g=abs(g/g0-1),error_c=abs(c/c0-1),error_r=abs(r-1))


def main():
    rows=list(evaluate())
    with (ROOT/'critical_gains.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        if row['site']==0:
            print('One-site inversion',row)


if __name__=='__main__':
    main()
