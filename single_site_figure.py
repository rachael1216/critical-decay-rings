"""Plot the finite-window checks in single_site.csv. No trajectories are fitted here."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from figure_style import BLUE, RUST, TEAL, configure, title

ROOT = Path(__file__).resolve().parent
METHODS = [("drift", "Phase drift", BLUE, "o", "-"),
           ("joint", "Joint frequency–phase fit", TEAL, "^", "--"),
           ("shape", "Waveform", RUST, "s", "-.")]


def main():
    configure()
    with (ROOT/"single_site.csv").open() as stream:
        data = list(csv.DictReader(stream))
    starts = sorted({int(row["first_cycle"]) for row in data})
    fig, axes = plt.subplots(1, 3, figsize=(6.69, 2.78))
    fig.subplots_adjust(left=.096, right=.985, top=.864, bottom=.296, wspace=.36)
    for ax in axes:
        ax.set_yscale("log")
        ax.grid(axis="y", color="#dedfe0", linewidth=.5)
        ax.set_axisbelow(True)
        ax.minorticks_off()
    axes[0].set_ylabel("Relative pole error (%)", labelpad=3)
    title(axes[0], "a", "Exact records")
    title(axes[1], "b", "Measurement noise")
    title(axes[2], "c", "Reference bias")
    for ax, kind, ylim, yticks in [
            (axes[0], "clean_sites", (.107, 300), [1, 10, 100]),
            (axes[2], "frequency_bias", (.048, 20), [.1, 1, 10])]:
        ax.set_xscale("log", base=2)
        ax.set_xticks([25, 100, 400, 800], ["25", "100", "400", "800"])
        ax.set_xlim(19, 1120)
        ax.set_xlabel(r"First cycle $n$", labelpad=2)
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks, [f"{x:g}" for x in yticks])
        ax.minorticks_off()
        for method, label, color, marker, line in METHODS:
            errors = [100*max(float(r["relative_max"]) for r in data
                              if r["method"] == method and r["test"] == kind
                              and int(r["first_cycle"]) == n) for n in starts]
            ax.plot(starts, errors, marker=marker, ls=line, lw=1.15, color=color,
                    mfc="white" if method != "drift" else color, label=label, ms=4.2)
    # Short guides have arbitrary vertical scales and are independent of the data.
    ax = axes[0]
    for left, right, anchor, exponent in [(150, 820, 135., -.5), (32, 145, 1.04, -1.)]:
        x = np.array([left, right])
        ax.plot(x, anchor*(x/left)**exponent, color="#444447", lw=.9,
                dashes=(3, 1.5), zorder=1)
    ax.text(350, 136, r"$n^{-1/2}$", fontsize=9.0, ha="center")
    ax.text(167, .20, r"$n^{-1}$", fontsize=9.0, va="center")
    ax = axes[1]
    ax.set_ylim(.07, 28)
    ax.set_yticks([.1, 1, 10], ["0.1", "1", "10"])
    ax.set_xlim(-.5, 1.5)
    ax.set_xticks([0, 1], [r"$-1+i$", r"$-1+3i$"])
    ax.set_xlabel(r"True pole $p$", labelpad=2)
    for pos, case in enumerate(["LV5a", "LV5b"]):
        for i, (method, _, color, marker, _) in enumerate(METHODS):
            row, = [r for r in data if r["method"] == method and r["case"] == case
                    and r["test"] == "measurement_sd" and float(r["level"]) == .001
                    and int(r["first_cycle"]) == starts[-1]]
            low, mid, high = [100*float(row["relative_"+q]) for q in ["q10", "median", "q90"]]
            ax.errorbar(pos+.21*(i-1), mid, np.array([[mid-low], [high-mid]]),
                        fmt=marker, color=color, capsize=2.2, lw=1.1, ms=4.5,
                        mfc="white" if method != "drift" else color)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
               ncol=3, handlelength=2.45, fontsize=9.3, bbox_to_anchor=(.53, -.005))
    fig.savefig(ROOT/"single_site.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
