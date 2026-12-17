"""Two late-time records, site 0 only. Lines use all cycles, symbols are thinned."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from figure_style import BLUE, RUST, configure, title

ROOT = Path(__file__).resolve().parent


def main():
    configure()
    with (ROOT/'site0_curves.csv').open() as f:
        data = list(csv.DictReader(f))
    fig, (a,b) = plt.subplots(1,2,figsize=(6.69,2.52))
    fig.subplots_adjust(left=.094, right=.983, top=.864, bottom=.205, wspace=.37)
    title(a,'a','Inverse power at site 0')
    title(b,'b','Residual phase at site 0')
    for name, col, lab in [('LV5a',BLUE,'$p=-1+i$'),('LV5b',RUST,'$p=-1+3i$')]:
        rows = [r for r in data if r['case']==name]
        def vals(key):
            return np.array([float(r[key]) for r in rows])
        for ax, x, y in [(a, vals('cycle'), vals('inverse_change')),
                         (b, vals('S'), vals('phase_change'))]:
            if name=='LV5a':
                ax.plot(x,y,color=col,label=lab,lw=1.6)
            else:
                ax.plot(x,y,color=col,marker='s',ms=3.9,mfc='white',mew=1.0,
                        ls='none',label=lab,markevery=(0,40))
    a.set(xlabel='Cycle $k$',ylabel=r'$\Delta(|U_k|^{-2})/(2\Theta)$',
          xlim=(775,1625),xticks=np.arange(800,1601,200),ylim=(-13,420),yticks=np.arange(0,401,100))
    a.legend(loc='upper left',handlelength=2, borderaxespad=.4)
    b.set(xlabel=r'Accumulated power $S_k$',ylabel=r'$\Phi_k-\Phi_{800}$ (rad)',
          xlim=(-.024,.711),xticks=np.arange(4)*.2,ylim=(-1.08,.06),yticks=np.arange(-1,.1,.25))
    b.text(.414,-.132,r'Slope $-0.50$',color=BLUE,fontsize=9.4)
    b.text(.136,-.636,r'Slope $-1.50$',color=RUST,fontsize=9.4)
    fig.savefig(ROOT/'site0.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    main()
