"""Draw focused and broad errors across the independent integration grids."""

import os

import matplotlib.pyplot as plt
import numpy as np


FIGURE_NAME = "accuracy_grid_scans.png"
# the delta chi2 limit of the MCMC accuracy rule, drawn as the gray line
LIMIT = 0.2

# The panels, top to bottom: (effect, right-hand panel label)
EFFECTS = (
    ("pk_z", "$P(k,z)$: $z$ nodes"),
    ("pk_k", "$P(k,z)$: $k$ nodes"),
    ("lensing_efficiency", "lensing efficiency"),
    ("fastpt", "FAST-PT"),
)
# probe -> (label, color, line width, marker)
PROBES = {
    "shear": ("cosmic shear", "#0072B2", 2.4, "o"),
    "3x2pt": ("3x2pt", "#E69F00", 1.3, "s"),
}
# sample -> (label, line style)
BANKS = {
    "focused": ("focused points", "solid"),
    "broad": ("broad points", "dashed"),
}
# README sizes (figures skill, Section 4)
SIZES = {"label": 24, "ytick": 19, "xtick": 22, "legend": 22, "panel": 20}


def read_record(path):
    """Return the rows of one record as [(setting, role, largest delta chi2)].

    The table rows start with "| "; the third column holds
    "max / median / count". Returns None when the file is missing.

    Arguments:
      path = path of a record <effect>_<probe>_<bank>.txt.
    """
    if not os.path.isfile(path):
        return None
    rows = []
    with open(path) as handle:
        for line in handle:
            if not line.startswith("| ") or line.startswith("| setting"):
                continue
            # the text between the "|" separators, without the spaces
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            rows.append((cells[0], cells[1], float(cells[2].split("/")[0])))
    return rows


def panel_points(rows):
    """Return (x labels, y values) of one record for its panel.

    The candidates keep their own delta chi2; the reference takes the
    finer-reference row, its distance to the finer reference.

    Arguments:
      rows = list of (setting, role, largest delta chi2) of read_record.
    """
    labels = []
    values = []
    finer = None
    for setting, role, largest in rows:
        if role.startswith("finer reference"):
            finer = largest
    for setting, role, largest in rows:
        if role.startswith("finer reference"):
            continue
        labels.append(setting)
        values.append(finer if "reference" == role else largest)
    return labels, values


def draw(args):
    """Read saved grid trials and write their comparison to the requested folder."""
    output = args.output if args.output is not None else args.input

    # Step 1: read every record that exists
    panels = []
    drawn = 0
    for effect, title in EFFECTS:
        lines = []
        for probe in PROBES:
            for bank in BANKS:
                rows = read_record(os.path.join(args.input,
                                                f"{args.prefix}{effect}_{probe}_{bank}.txt"))
                if rows is None:
                    print(f"no record {effect}_{probe}_{bank}: line left out", flush=True)
                    continue
                lines.append((probe, bank, *panel_points(rows)))
        panels.append((effect, title, lines))
        drawn += len(lines)
    if 0 == drawn:
        raise FileNotFoundError(f"{args.input} holds no record of accuracy_grid_scan.py")

    # Step 2: one shared y range over every panel, with the limit inside.
    # The comprehension collects every positive y value of every line of
    # every panel (a zero cannot sit on a log axis); the factor 3 leaves
    # about half a decade of margin below and above.
    values = [v for _, _, lines in panels for line in lines for v in line[3] if 0 < v]
    low = min(min(values), LIMIT) / 3.0
    high = max(max(values), LIMIT) * 3.0

    # Step 3: the stacked panels
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 3.2 * len(panels)),
                             gridspec_kw={"hspace": 0.32})
    for axis, (effect, title, lines) in zip(axes, panels, strict=True):
        axis.axhline(LIMIT, color="0.5", linewidth=1.2, zorder=1)
        ticks = []
        for probe, bank, labels, values in lines:
            name, color, width, marker = PROBES[probe]
            # the line with the most settings sets the tick labels
            ticks = labels if len(labels) > len(ticks) else ticks
            x = np.arange(len(values))
            # a zero distance cannot sit on a log axis: drawn at the bottom
            y = np.maximum(np.array(values), low)
            # filled markers for the focused points, open for the broad ones
            axis.plot(x, y, color=color, linewidth=width, linestyle=BANKS[bank][1],
                      marker=marker, markersize=9, zorder=3,
                      markerfacecolor=color if "focused" == bank else "white")
        axis.set_yscale("log")
        axis.set_ylim(low, high)
        axis.set_xticks(np.arange(len(ticks)))
        axis.set_xticklabels(ticks, fontsize=SIZES["xtick"])
        axis.set_xlim(-0.4, len(ticks) - 0.6)
        axis.tick_params(axis="y", labelsize=SIZES["ytick"])
        axis.yaxis.set_label_position("right")
        axis.set_ylabel(title, fontsize=SIZES["panel"], rotation=90)
    axes[-1].set_xlabel("refinement (the last entry: reference against finer reference)",
                        fontsize=SIZES["label"])
    fig.supylabel(r"largest $\Delta\chi^2$", fontsize=SIZES["label"])

    # Step 4: one legend above the top panel (outside every axis, so it
    # cannot touch a data line): bbox_to_anchor places the legend's lower
    # center at (0.5, 1.02) in the top panel's axis coordinates, where
    # (0, 0) is the lower left corner of the panel and (1, 1) the upper
    # right one
    handles = []
    for probe, (name, color, width, marker) in PROBES.items():
        for bank, (label, style) in BANKS.items():
            handles.append(plt.Line2D([], [], color=color, linewidth=width, linestyle=style,
                                      marker=marker, markersize=9,
                                      markerfacecolor=color if "focused" == bank else "white",
                                      label=f"{name}, {label}"))
    axes[0].legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                   fontsize=SIZES["legend"], bbox_to_anchor=(0.5, 1.02))
    os.makedirs(output, exist_ok=True)
    path = os.path.join(output, FIGURE_NAME)
    fig.savefig(path, dpi=180, format="png")
    plt.close(fig)
    print(f"figure written: {path}", flush=True)
    return 0
