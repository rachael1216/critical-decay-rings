"""Harmonic susceptibility at criticality and periodic LV waves. Run python3 waves.py."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np

from figure_style import BLUE, INK, RUST, configure, title
from shooting import solve_orbit


def onset(g):
    phi = (1+np.sqrt(5))/2
    c = (2-(phi-1)*g)/phi
    b = -1/(1-g+c)
    u = np.exp(2j*np.pi/5)
    # The signed Fourier index has positive physical frequency.
    j = int(np.sign((b*(1-g*u+c*u**2)).imag))
    critical = 1-g*u**j+c*u**(2*j)
    harmonic = 1-g*u**(2*j)+c*u**(4*j)
    alpha = -(b*harmonic).real
    detuning = (b*harmonic).imag - 2*(b*critical).imag
    return detuning/alpha


def draw():
    configure()
    fig = plt.figure(figsize=(6.69,3.0))
    grid = fig.add_gridspec(2, 2, left=.097, right=.903, bottom=.16, top=.91,
                            width_ratios=(1.,1.23), hspace=.51, wspace=.46)
    theory = fig.add_subplot(grid[:,0])
    title(theory,'a','Cubic damping at onset')
    detuning = np.linspace(-3,3,500)
    theory.plot(detuning, 1/(1+detuning**2), color=INK)
    theory.set(xlabel=r'$(\mathrm{Im}\,p-2\omega)/\alpha$', ylabel=r'$N\alpha\kappa/\theta^2$',
               xlim=(-3,3), ylim=(0,1.08), yticks=[0,.25,.5,.75,1], xticks=[-3,-2,-1,0,1,2,3])
    cmap = LinearSegmentedColormap.from_list('departure',
                      ['#225c80','#87b1c4','#faf9f5','#d8a27a','#943e2b'])
    norm = Normalize(-.25,.25)
    edges = np.linspace(0,1,401)
    centers = (edges[1:]+edges[:-1])/2
    heat = []
    for idx,(g, color, marker) in enumerate(((.3, BLUE, 'o'), (1., RUST, 's'))):
        d = onset(g)
        ordinate = 1/(1+d*d)
        theory.plot(d, ordinate, marker, color=color, mfc='white', mew=1.3)
        theory.annotate(f'$g={g:g}$',(d,ordinate),xytext=((-10,8) if idx==0 else (12,-2)),
                        textcoords='offset points',ha='right' if idx==0 else 'left',color=color)
        ax = fig.add_subplot(grid[idx,1])
        heat.append(ax)
        row, trajectory, peaks = solve_orbit(g,.0005)
        T = row['period']
        xi = 1/(1-g+row['onset_c']+.0005)
        rel = trajectory((peaks[0]+centers*T)%T)[:5]/xi-1
        assert np.max(abs(rel)) < norm.vmax
        mesh = ax.pcolormesh(edges,np.arange(6)-.5,rel,cmap=cmap,norm=norm,
                             shading='flat',edgecolors='face',linewidth=.045)
        phase = ((peaks-peaks[0])/T)%1
        ax.scatter(np.r_[phase,1.],np.r_[np.arange(5),0],marker='o',s=12,
                   facecolors='white',edgecolors=INK,lw=.65,clip_on=False,zorder=4)
        title(ax,'bc'[idx], f'$g={g:g}$,  $T={T:.2f}$')
        ax.set(ylabel='Site $m$', yticks=[0,1,2,3,4], xticks=np.arange(6)/5,
               xlim=(0,1),ylim=(-.5,4.5))
        if idx == 0:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel('Period fraction $t/T$')
    y = heat[-1].get_position().y0
    ht = heat[0].get_position().y1-y
    cb = fig.colorbar(mesh,cax=fig.add_axes([.93,y+.1*ht,.013,.8*ht]),ticks=[-.2,0,.2])
    cb.ax.set_title(r'$\frac{x_m-\xi}{\xi}$',pad=5)
    cb.outline.set_linewidth(.6)
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor('face')
    fig.savefig(Path(__file__).with_name('waves.pdf'))
    plt.close(fig)


if __name__=='__main__':
    draw()
