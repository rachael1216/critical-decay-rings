"""Supplementary sensitivity curves from robustness.csv and single_site.csv."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figure_style import BLUE, RUST, TEAL, INK, configure, title
from single_site_figure import METHODS


ROOT = Path(__file__).resolve().parent


def main():
    configure()
    with (ROOT/"robustness.csv").open() as f:
        runs = [r for r in csv.DictReader(f) if r["refinement"] == "0"]
    with (ROOT/"single_site.csv").open() as f:
        noise = [r for r in csv.DictReader(f)
                 if r["test"] == "measurement_sd" and float(r["level"]) == .001]
    ns = sorted({int(r["first_cycle"]) for r in runs})
    fig, axes = plt.subplots(2, 2, figsize=(6.49, 5.33))
    fig.subplots_adjust(left=.098, right=.98, bottom=.16, top=.94, wspace=.205, hspace=.47)
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.set_xlim(20, 1030)
        ax.minorticks_off()
        ax.grid(axis="y", color="#dfe0e1", lw=.55)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel(r"First cycle $n$", labelpad=2)
    axes[0, 0].set_ylabel("Maximum error (%)")
    axes[1, 0].set_ylabel("Median error (%)")
    title(axes[0, 0], "a", r"Distance from onset, $|\mu|$")
    title(axes[0, 1], "b", r"Broken symmetry, $\eta_s$")
    top_style = [(INK, "o", "-"), (BLUE, "^", "--"), (TEAL, "s", "-."), (RUST, "D", ":")]
    for ax, kind, key, levels, labels, limits, yticks in [
            (axes[0, 0], "growth", "mu", [0, 1e-6, 1e-5, 1e-4],
             ["0", r"$10^{-6}$", r"$10^{-5}$", r"$10^{-4}$"], (.029, 142), [.1, 1, 10, 100]),
            (axes[0, 1], "mix", "epsilon", [0, .001, .01, .03],
             ["0", ".001", ".01", ".03"], (.029, 6.3), [.1, 1])]:
        ax.set_ylim(*limits)
        ax.set_yticks(yticks, [f"{x:g}" for x in yticks])
        for v, label, (color, marker, ls) in zip(levels, labels, top_style):
            group = [r for r in runs if r["test"] == ("critical" if v == 0 else kind)
                     and abs(float(r[key])) == v]
            vals = [100*max(float(r["relative_error"]) for r in group
                            if int(r["first_cycle"]) == n) for n in ns]
            ax.plot(ns, vals, color=color, ls=ls, marker=marker, lw=1.25,
                    label=label, mfc=color if v == 0 else "white", ms=4)
        ax.legend(loc="upper center", bbox_to_anchor=(.5,-.126), handlelength=1.32,
                  ncol=4, borderaxespad=0., columnspacing=.82, handletextpad=.26, fontsize=8.8)
    for i, (case, pole) in enumerate([("LV5a","-1+i"), ("LV5b","-1+3i")]):
        ax = axes[1, i]
        title(ax, "cd"[i], "Fixed noise, $p="+pole+"$")
        ax.set_ylim(.19, 36)
        ax.set_yticks([.3, 1, 3, 10, 30], ["0.3", "1", "3", "10", "30"])
        for method, label, color, marker, ls in METHODS:
            vals = [100*float(next(r["relative_median"] for r in noise if r["case"] == case
                                   and r["method"] == method and int(r["first_cycle"]) == n))
                    for n in ns]
            ax.plot(ns, vals, color=color, ls=ls, marker=marker, lw=1.25,
                    label=label, mfc=color if method=="drift" else "white", ms=4.2)
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="lower center",
               ncol=3, handlelength=2.45, fontsize=9.5, bbox_to_anchor=(.53, .001))
    fig.savefig(ROOT/"robustness.pdf", metadata={"CreationDate":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
