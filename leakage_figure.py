"""Clean finite-window maxima and paired noisy errors for the eight additional systems."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from figure_style import configure, title, BLUE, RUST, TEAL, GRAY

ROOT=Path(__file__).resolve().parent


def table(name):
    with (ROOT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def main():
    configure()
    data=[r for r in table('leakage') if r['kind']=='new' and r['refined']=='0']
    noise=table('leakage_noise')
    starts=sorted(set(int(r['first_cycle']) for r in data))
    cases=sorted(set(r['case'] for r in data))
    fig,(a,b)=plt.subplots(1,2,figsize=(6.47,2.9))
    fig.subplots_adjust(left=.087,right=.985,bottom=.279,top=.864,wspace=.275)
    title(a,'a','Exact samples')
    title(b,'b','Measurement noise')
    for ax in (a,b):
        ax.set_yscale('log')
        ax.grid(axis='y',lw=.5,color='#d9dcde')
        ax.set_axisbelow(True)
        ax.minorticks_off()
    a.set_ylabel('Maximum error (%)')
    a.set_xscale('log',base=2)
    a.set_xticks(starts,[str(n) for n in starts])
    a.set_xlim(20,1040)
    a.set_ylim(.073,86)
    a.set_yticks([.1,1,10,50],['0.1','1','10','50'])
    a.set_xlabel('First cycle $n$',labelpad=2)
    b.set_ylabel('Median error (%)')
    b.set_xticks(np.arange(len(cases)),cases)
    b.set_xlim(-.51,len(cases)-.49)
    b.set_ylim(.21,28)
    b.set_yticks([.3,1,3,10,20],['0.3','1','3','10','20'])
    b.set_xlabel('System in Table S7',labelpad=2)
    for i,(key,label,color,marker,ls) in enumerate([
            ('raw','Waveform',RUST,'s','-.'),
            ('corrected','Corrected waveform',TEAL,'^','--'),
            ('drift','Phase drift',BLUE,'o','-')]):
        mx=[100*max(float(r[key+'_error']) for r in data
                    if int(r['L'])==12 and int(r['first_cycle'])==n) for n in starts]
        a.plot(starts,mx,ls=ls,color=color,marker=marker,lw=1.15,
               mfc='white' if i<2 else color,ms=4,label=label)
        sub={r['case']:r for r in noise if r['method']==key and float(r['noise_sd'])==.001}
        vals=[100*float(sub[name]['median']) for name in cases]
        b.plot(np.arange(len(cases))+.2*(i-1),vals,ls='none',marker=marker,
               ms=4.25,mfc='white' if i<2 else color,color=color)
    fig.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=3,handlelength=2.1,
               columnspacing=1.75,fontsize=9.1,bbox_to_anchor=(.53,-.006))
    fig.savefig(ROOT/'leakage_test.pdf',metadata={'CreationDate':None})
    plt.close(fig)


if __name__=='__main__':
    main()
