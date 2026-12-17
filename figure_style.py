"""Typography and graphical conventions shared by the manuscript figures."""
from matplotlib import rcParams

INK = '#25272b'
BLUE = '#216388'
RUST = '#a24e28'
TEAL = '#287461'
GRAY = '#6b7075'


def configure():
    rcParams.update({'font.family':'STIXGeneral', 'mathtext.fontset':'stix',
                     'figure.constrained_layout.h_pad':.09, 'figure.constrained_layout.w_pad':.09,
                     'font.size':10, 'axes.labelsize':10, 'axes.titlesize':10.5,
                     'axes.titlelocation':'left', 'axes.titlepad':5,
                     'axes.linewidth':.7, 'axes.edgecolor':INK, 'text.color':INK,
                     'axes.labelcolor':INK, 'xtick.color':INK, 'ytick.color':INK,
                     'xtick.labelsize':9, 'ytick.labelsize':9,
                     'xtick.major.size':3, 'ytick.major.size':3,
                     'axes.spines.top':False, 'axes.spines.right':False,
                     'legend.frameon':False, 'legend.fontsize':8.6,
                     'legend.handlelength':1.5, 'legend.handletextpad':.5,
                     'lines.linewidth':1.4, 'lines.markersize':4.4,
                     'pdf.fonttype':42, 'savefig.facecolor':'white'})


def title(ax, letter, text):
    ax.set_title(r'$\mathbf{(' + letter + ')}$  ' + text, loc='left')
