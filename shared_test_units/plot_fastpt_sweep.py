"""Draw the CFASTPT versus FAST-PT distances saved by the project tests.

The FAST-PT sweep tests save, per example and term, the prediction
distances between the C implementation (CFASTPT) and the Python
FAST-PT package. This command reads one saved record and draws the
distances so a divergence and the term driving it are visible at a
glance; it computes nothing new. Run it with two arguments: the saved
record's path and the output figure path.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Figure style of the whole notebook: the shared plotting functions never change
# rcParams, so these lines set every font, tick and grid default.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'


PRINT_FLOOR = 5e-7
PROBE_NAMES = ("Cosmic shear", "3×2pt", "2×2pt")
CONTROL_NAMES = ("MCMC settings", "Raised settings")
PROJECT_NAMES = {
    "lsst_y1": "LSST Y1",
    "roman_real": "Roman real space",
    "roman_kl": "Roman KL",
    "roman_fourier": "Roman Fourier space",
    "des_y3": "DES Y3",
    "des_cluster": "DES Cluster optical DES Y3",
    "desy1xplanck": "DES Y3 × Planck PR4",
}
BLUE = "#0072B2"
ORANGE = "#E69F00"


def _scores(
    row,  # saved test result for one probe and numerical setting
    key,  # grid whose 30 distances are requested
):
    """Check the saved distances and place printed zeros at their upper bound."""
    scores = np.asarray(row[key], dtype=float)
    if (30,) != scores.shape:
        raise ValueError(f"{row['description']}: expected 30 distances in {key}")
    if not np.all(np.isfinite(scores)) or np.any(scores < 0):
        raise ValueError(f"{row['description']}: invalid distances in {key}")
    return np.maximum(scores, PRINT_FLOOR)


def draw(
    record_path,  # JSON record of the two 30-point sweeps
    output_path,  # PNG file to write
):
    """Show both FAST-PT grids for three probes under both CAMB controls."""
    with record_path.open() as stream:
        record = json.load(stream)
    if 30 != record["number_of_points_per_probe"]:
        raise ValueError("The FAST-PT record must contain 30 points per probe")
    groups = (
        record["default_camb_and_cosmolike"],
        record["raised_camb_and_cosmolike"],
    )
    if any(3 != len(group) for group in groups):
        raise ValueError("The FAST-PT record must contain three probes per setting")
    if [row["test_number"] for row in groups[0]] != [row["test_number"] for row in groups[1]]:
        raise ValueError("Default and raised settings must contain the same probes")
    probe_names = ("Cosmic shear", "6×2pt", "2×2pt") if record["project"] == "desy1xplanck" else PROBE_NAMES

    figure, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(15, 7.2),
        sharex=True,
        sharey="row",
    )
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.12, top=0.78,
                           hspace=0.28, wspace=0.07)
    figure.suptitle(
        PROJECT_NAMES[record["project"]] + ": CFASTPT vs FAST-PT",
        fontsize=21,
        y=0.97,
    )
    points = np.arange(1, 31)
    for setting_index, group in enumerate(groups):
        row_scores = []
        for probe_index, row in enumerate(group):
            axis = axes[setting_index, probe_index]
            default = _scores(row, "point_delta_chi2_default_grid")
            refined = _scores(row, "point_delta_chi2_refined_grid")
            row_scores.extend(default)
            row_scores.extend(refined)
            axis.scatter(
                points - 0.16,
                default,
                s=29,
                marker="o",
                color=BLUE,
                edgecolor="black",
                linewidth=0.35,
                label="Default FAST-PT grid",
                zorder=3,
            )
            axis.scatter(
                points + 0.16,
                refined,
                s=28,
                marker="D",
                color=ORANGE,
                edgecolor="black",
                linewidth=0.35,
                label="Refined FAST-PT grid",
                zorder=3,
            )
            axis.set_yscale("log")
            axis.set_xlim(0, 31)
            axis.set_xticks((1, 10, 20, 30))
            axis.tick_params(labelsize=15)
            if 0 == setting_index:
                axis.set_title(probe_names[probe_index], fontsize=19)
            if 0 == probe_index:
                axis.set_ylabel(
                    CONTROL_NAMES[setting_index] + "\n" + r"Prediction distance $\Delta\chi^2$",
                    fontsize=17,
                )
            if 1 == setting_index:
                axis.set_xlabel("TATT comparison point", fontsize=17)
        smallest = min(row_scores)
        largest = max(row_scores)
        lower = max(PRINT_FLOOR * 0.8, smallest / 1.8)
        upper = largest * 1.8
        show_target = 0.002 <= largest
        if show_target:
            upper = max(upper, 0.25)
        for axis in axes[setting_index]:
            axis.set_ylim(lower, upper)
            if show_target:
                axis.axhline(0.2, color="0.35", linestyle="--", linewidth=1.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        fontsize=17,
        bbox_to_anchor=(0.5, 0.90),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, format="png")
    plt.close(figure)


def main():
    """Read the saved comparison and write its figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(record_path=args.record, output_path=args.output)


if "__main__" == __name__:
    main()
