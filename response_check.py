"""Render the two full finite-time pole-recovery experiments (NumPy, SciPy, Matplotlib).

Run python3 response_check.py. The script integrates each five-dimensional
trajectory once using pole_recovery.py and checks its estimates against the
distributed CSV before plotting. All three panels use the same two trajectories.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from figure_style import BLUE, GRAY, RUST, configure, title
from pole_recovery import generate, period_averages, recover


DIRECTORY = Path(__file__).resolve().parent
WINDOWS = [(400,800), (800,1600), (1200,1600)]


def main():
    configure()
    with (DIRECTORY/'pole_recovery.csv').open() as stream:
        reference = list(csv.DictReader(stream))
    fig, (envelope, phase, error) = plt.subplots(
        1,3, figsize=(6.69,2.45), layout='constrained',
        gridspec_kw={'width_ratios':(1,1,.93)})
    title(envelope, 'a', 'Envelope')
    title(phase, 'b', 'Phase drift')
    title(error, 'c', 'Pole recovery')
    for index,(p,col,marker,p_label,slope) in enumerate([
            (-1+1j, BLUE, 'o', '$-1+i$', -.5),
            (-1+3j, RUST, 's', '$-1+3i$', -1.5)]):
        times,y=generate(p)
        t,inv,demod=period_averages(times,y,1.)
        if index == 0:
            envelope.plot(t/1000,inv/1000,color=col,label=p_label)
        else:
            envelope.plot(t[64::165]/1000,inv[64::165]/1000,marker,
                          mfc='white',mec=col,ms=3.8,mew=.9,label=p_label)
        start = 400
        log_time=np.log(t[start:]/t[start])
        residual=demod[start:]-demod[start]
        phase.plot(log_time, residual, color=col, ls='-' if index==0 else '--')
        phase.plot(log_time, slope*log_time, color=GRAY,ls=':',lw=1.0)
        estimates=[]
        for first,last in WINDOWS:
            _,_,estimate=recover(times,y,1.,-1.,first,last)
            relative=abs(estimate-p)/abs(p)
            expected=next(float(row['rel_complex_error']) for row in reference
                          if float(row['true_im'])==p.imag and int(row['first_cycle'])==first)
            if not np.isclose(relative,expected,atol=2e-6,rtol=1e-5):
                raise ValueError('Regenerated orbit does not reproduce pole-recovery table.')
            estimates.append(100*relative)
        error.plot(range(len(WINDOWS)),estimates,marker,color=col,
                   mfc=col if index==0 else 'white',mew=1.1)
    envelope.set(xlabel=r'$t/10^3$',ylabel=r'$\langle R^{-2}\rangle/10^3$',
                 xlim=(0,10.2),ylim=(0,5.5),xticks=[0,5,10],yticks=[0,2,4])
    envelope.legend(loc='upper left',labelspacing=.25)
    phase.set(xlabel=r'$\log(t/t_{\rm ref})$',ylabel='Residual phase change (rad)',
              xlim=(0,1.42),ylim=(-2.19,.08),yticks=[0,-1,-2],xticks=[0,.5,1])
    phase.plot([],[],ls=':',c=GRAY,label='Predicted slopes')
    phase.legend(loc='lower left',fontsize=8.2)
    error.set(xlabel='Fitting window (cycles)',ylabel='Relative pole error (%)',
              xticks=[0,1,2],xticklabels=['400–\n799','800–\n1599','1200–\n1599'],
              xlim=(-.35,2.35),ylim=(0,8),yticks=[0,2,4,6,8])
    fig.savefig(DIRECTORY/'response_check.pdf')
    plt.close(fig)


if __name__=='__main__':
    main()
