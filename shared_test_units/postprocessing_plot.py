"""Draw the CosmoLike postprocessing ladders from a survey's measured records."""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


# probe -> (name, color, marker); Okabe-Ito colors as in the native
# integration figure
PROBES = {
    "shear": ("cosmic shear", "#0072B2", "o"),
    "3x2pt": (r"3$\times$2pt", "#CC79A7", "D"),
}
# row groups of a record, in drawing order: (record key, legend text,
# marker, filled); None takes the probe marker
GROUPS = (("candidates", "integration grid", None, True),
          ("rungs", "controls", None, False),
          ("combined", "all three +", "h", False),
          ("nonlimber", "non-Limber cap", "s", False),
          ("nonlimber_combined", "all three + cap +", "p", False))
# the name of each row group, written once above its first row; the
# non-Limber combined rows take one name per cap
GROUP_NAMES = {"candidates": "integration grid", "rungs": "controls",
               "combined": "all three +", "nonlimber": "non-Limber",
               "nonlimber_combined": "all three + cap {cap} +"}
# a section of the figure (a pair of panels with its own row axis) starts
# at this group when the record has it; from there the named blocks are
# packed into sections of at most SECTION_ROWS rows (or the length of the
# first section, when longer)
SECTION_START = "nonlimber"
SECTION_ROWS = 45
# short tick names of the controls a rung changes
SHORT = {"accuracyboost": "boost", "internal_accuracyboost": "internal boost",
         "lmax": "lmax"}


def tick_label(row):
    """Return the x tick text of one table row of a record.

    A grid row reads "(level,ss,gs,gg)". A rung reads its changed controls
    ("boost 2", "lmax 200000"); the rung that changes accuracyboost,
    internal_accuracyboost and lmax together reads "all three". A combined
    row keeps its label ("all three + (4,1,1,1)"). A rung part
    "grid_best=<g>" or "integration=<g>" puts its grid setting after the
    controls ("all three + grid best <g>").

    Arguments:
      row = dict, one table row of a record: a grid row holds
            "integration" (level, ss, gs, gg factors); a rung holds
            "control", its "key=value" parts joined by "+".
    """
    if "control" not in row:
        return "(" + ",".join(f"{float(value):g}" for value in row["integration"]) + ")"
    if row["control"].startswith("all three"):
        return row["control"]
    words = []
    grid = ""
    for part in row["control"].split("+"):
        key, value = part.split("=", 1)
        if "grid_best" == key:
            grid = " + grid best " + value
        elif "integration" == key:
            grid = " + " + value
        else:
            words.append(f"{SHORT.get(key, key)} {value}")
    if 3 == len(words):
        return "all three" + grid
    return ", ".join(words) + grid


def load(path):
    """Read one record and return what the figure draws.

    Arguments:
      path = Path of one cosmolike_postprocessing.json record.

    Returns:
      dict with 'largest', 'median' and 'time' (one value per row: the
      largest and the median delta chi2 and the time over the MCMC time),
      'ticks' (short tick texts: a combined row reads "+(l,ss,gs,gg)", a
      non-Limber row "cap c"), 'names' ({first row of a block: its name}),
      'groups' (one (start, stop, legend text, marker, filled) per row
      group of GROUPS the record has), 'sections' (list of (start, stop):
      the rows before SECTION_START, then the named blocks from it packed
      in order into sections of at most SECTION_ROWS rows), 'selected'
      (row index) and 'threshold'.

    Raises:
      ValueError when the MCMC integration setting is not a grid row or a
      value is not finite and positive.
    """
    record = json.loads(path.read_text())
    rows = []
    groups = []
    ticks = []
    names = {}
    sections = []
    for key, text, marker, filled in GROUPS:
        if not record.get(key):
            continue
        if SECTION_START == key:
            sections.append(len(rows))
        groups.append((len(rows), len(rows) + len(record[key]), text, marker, filled))
        for row in record[key]:
            if "nonlimber_combined" == key:
                # one name per cap, above its first row
                name = GROUP_NAMES[key].format(cap=row["cap"])
                if name not in names.values():
                    names[len(rows)] = name
            elif not ticks or len(rows) == groups[-1][0]:
                names[len(rows)] = GROUP_NAMES[key]
            if "nonlimber" == key:
                ticks.append(f"cap {row['cap']}")
            elif key in ("combined", "nonlimber_combined"):
                ticks.append("+" + tick_label({"integration": row["integration"]}))
            else:
                ticks.append(tick_label(row))
            rows.append(row)
    # the first section ends at SECTION_START; the blocks after it are
    # packed into sections, a new one when the next block would not fit
    starts = [0]
    if sections:
        limit = max(SECTION_ROWS, sections[0])
        starts.append(sections[0])
        blocks = sorted(first for first in names if first >= sections[0]) + [len(rows)]
        for index in range(1, len(blocks) - 1):
            if blocks[index + 1] - starts[-1] > limit:
                starts.append(blocks[index])
    sections = list(zip(starts, starts[1:] + [len(rows)]))
    # the MCMC integration setting, one value per key of record["keys"];
    # its grid row gives the time unit of the lower panels
    mcmc = [float(record["mcmc_controls"]["likelihood"][key]) for key in record["keys"]]
    base = None
    for row in record["candidates"]:
        if [float(value) for value in row["integration"]] == mcmc:
            base = row["cosmolike_seconds"]
    if base is None:
        raise ValueError(f"{path}: no grid row has the MCMC integration setting {mcmc}")
    largest = np.array([row["max_delta_chi2"] for row in rows])
    median = np.array([row["median_delta_chi2"] for row in rows])
    time = np.array([row["cosmolike_seconds"] for row in rows]) / base
    if not (np.isfinite(largest).all() and np.isfinite(median).all()
            and np.isfinite(time).all() and (time > 0).all()):
        raise ValueError(f"{path}: a delta chi2 or a time is not finite and positive")
    return {"ticks": ticks, "names": names, "largest": largest, "median": median,
            "time": time, "groups": groups, "sections": sections,
            "selected": record["post"], "threshold": record["threshold"]}


def log_range(values, include, margin):
    """Return a log-axis range around the values and include, times margin.

    Arguments:
      values  = float array of the plotted values.
      include = tuple of values the range must also hold (the limit line).
      margin  = factor > 1 that divides the low end and multiplies the high
                end.

    Returns:
      (low, high), both positive.
    """
    # the floor 1e-14 keeps the low end positive on the log axis when a
    # delta chi2 is exactly 0
    low = max(min(np.min(values), *include), 1.e-14)
    high = max(np.max(values), *include)
    return low / margin, high * margin


def plot_probe(entry, probe, output):
    """Draw the figure of one probe from load() and write it.

    One pair of panels (delta chi2 above, time below) per section of rows,
    with block names above the delta chi2 panel and the probe name to the
    right. The width is 18 in, or 0.4 in per row when that is wider.

    Arguments:
      entry  = load() of the probe's record.
      probe  = key of PROBES.
      output = path of the figure without its suffix; .png (180 dpi) and .pdf are
               written.

    Raises:
      ValueError when the legend touches a panel or a name, or two names
      touch.
    """
    title, color, marker = PROBES[probe]
    sections = entry["sections"]
    longest = max(stop - start for start, stop in sections)
    # rows: per section the two panels, then a spacer for the tick labels
    # before the next section
    ratios = []
    for index in range(len(sections)):
        ratios += [1.0, 1.0]
        if index < len(sections) - 1:
            ratios.append(1.0)
    figure = plt.figure(figsize=(max(18.0, 0.4 * longest), 4.0 * sum(ratios)))
    grid = figure.add_gridspec(len(ratios), 1, height_ratios=ratios, hspace=0.08)
    threshold = entry["threshold"]
    x = np.arange(len(entry["ticks"]))
    pairs = []
    names = []
    for index, (start, stop) in enumerate(sections):
        upper = figure.add_subplot(grid[3 * index])
        lower = figure.add_subplot(grid[3 * index + 1], sharex=upper)
        pairs.append((upper, lower))
        for ax, values in ((upper, entry["largest"]), (lower, entry["time"])):
            # the selected row: a light gray band behind the data
            if start <= entry["selected"] < stop:
                ax.axvspan(entry["selected"] - 0.45, entry["selected"] + 0.45,
                           color="0.9", linewidth=0, zorder=0)
            if ax is upper:
                # the median of each row joins its largest value by a thin
                # gray line, so each row reads as a range
                ax.vlines(x[start:stop], entry["median"][start:stop],
                          entry["largest"][start:stop], color="0.6", linewidth=1.0,
                          zorder=2)
            for first in entry["names"]:
                if start < first < stop:
                    # a thin divider before every named block after the first
                    ax.axvline(first - 0.5, color="0.5", linewidth=0.8, zorder=1)
            for group_start, group_stop, _, group_marker, filled in entry["groups"]:
                low = max(group_start, start)
                high = min(group_stop, stop)
                if low >= high:
                    continue
                face = color if filled else "white"
                shown = marker if group_marker is None else group_marker
                ax.scatter(x[low:high], values[low:high], s=90, marker=shown,
                           facecolors=face, edgecolors=color, linewidths=1.8, zorder=3)
                if ax is upper:
                    # the median: a small triangle, filled like its group
                    ax.scatter(x[low:high], entry["median"][low:high], s=45,
                               marker="v", facecolors=face, edgecolors=color,
                               linewidths=1.3, zorder=3)
            ax.set_yscale("log")
            ax.tick_params(axis="y", labelsize=19)
        upper.axhline(threshold, color="black", linestyle="--", linewidth=1.5, zorder=2)
        lower.axhline(1.0, color="0.5", linewidth=1.0, zorder=2)
        upper.set_ylim(*log_range(np.concatenate([entry["largest"][start:stop],
                                                  entry["median"][start:stop]]),
                                  (threshold,), 2.0))
        lower.set_ylim(*log_range(entry["time"][start:stop], (1.0,), 1.4))
        upper.set_xlim(start - 0.6, stop - 0.4)
        upper.set_ylabel(r"$\Delta\chi^2$", fontsize=24)
        lower.set_ylabel("time / MCMC", fontsize=24)
        upper.tick_params(axis="x", labelbottom=False)
        lower.set_xticks(x[start:stop])
        lower.set_xticklabels(entry["ticks"][start:stop], rotation=90, fontsize=19)
        # each block named once above its first row; a name that would
        # touch the one before goes one level up. Text sizes in pixels
        # (get_window_extent) exist only after the figure is drawn, hence
        # canvas.draw() before each overlap test.
        figure.canvas.draw()
        level = 0
        for first in sorted(entry["names"]):
            if not start <= first < stop:
                continue
            # get_xaxis_transform mixes coordinates: x in data units (the
            # row index), y in axis units (0 bottom, 1 top of the panel), so
            # 1.03 sits just above the panel
            name = upper.text(first - 0.4, 1.03, entry["names"][first], fontsize=20,
                              ha="left", va="bottom",
                              transform=upper.get_xaxis_transform())
            if names and names[-1][0] is upper:
                figure.canvas.draw()
                if name.get_window_extent().overlaps(names[-1][1].get_window_extent()):
                    level = 1 - level
                    name.set_y(1.03 + 0.13 * level)
                else:
                    level = 0
            names.append((upper, name))
    figure.canvas.draw()
    # the probe name to the right of each pair of panels, centred on it
    for upper, lower in pairs:
        top = upper.get_position()
        bottom = lower.get_position()
        figure.text(top.x1 + 0.012, (top.y1 + bottom.y0) / 2, title, rotation=270,
                    fontsize=24, ha="left", va="center")
    handles = []
    for _, _, text, group_marker, filled in entry["groups"]:
        handles.append(Line2D([], [], linestyle="none",
                              marker=marker if group_marker is None else group_marker,
                              markersize=11, markeredgewidth=1.8,
                              markerfacecolor=color if filled else "white",
                              markeredgecolor=color, label=text))
    # the two statistics, in neutral gray: they mark the statistic, not the group
    handles.append(Line2D([], [], linestyle="none", marker="o", markersize=11,
                          color="0.4", label="largest"))
    handles.append(Line2D([], [], linestyle="none", marker="v", markersize=8,
                          color="0.4", label="median"))
    texts = [name for _, name in names]
    # the top of the highest name in pixels, converted to figure units (0
    # bottom, 1 top of the figure) by the inverse of transFigure; the legend
    # sits just above it
    name_top = max(text.get_window_extent().y1 for text in texts)
    anchor = figure.transFigure.inverted().transform((0, name_top))[1] + 0.005
    legend = figure.legend(handles=handles, loc="lower center",
                           bbox_to_anchor=(0.5, anchor), ncol=4, frameon=False,
                           fontsize=22, handletextpad=0.3, columnspacing=1.2)
    # the legend sits above the names and the panels, and no two names
    # touch: stop when any of them do
    figure.canvas.draw()
    box = legend.get_window_extent()
    panels = [ax for pair in pairs for ax in pair]
    for item in panels + texts:
        if box.overlaps(item.get_window_extent()):
            raise ValueError("The legend touches a panel or a block name")
    for index in range(1, len(names)):
        before = names[index - 1]
        if before[0] is names[index][0] and before[1].get_window_extent().overlaps(
                names[index][1].get_window_extent()):
            raise ValueError("Two block names touch")
    # the names of a section stay clear of the tick labels of the section
    # above it
    for index in range(1, len(pairs)):
        labels = pairs[index - 1][1].get_xticklabels()
        for upper, name in names:
            if upper is pairs[index][0]:
                for label in labels:
                    if label.get_window_extent().overlaps(name.get_window_extent()):
                        raise ValueError("A block name touches the tick labels above it")
    for suffix in (".png", ".pdf"):
        figure.savefig(str(output) + suffix, dpi=180)
    plt.close(figure)


def plot(records, output):
    """Draw one figure per probe from <records>/<probe>/cosmolike_postprocessing.json.

    Arguments:
      records = Path of the folder of <probe>/cosmolike_postprocessing.json.
      output  = Path of the folder of the figures; it is created when
                missing.

    Raises:
      ValueError when a record fails load() or a figure fails its checks.

    Side effects:
      writes output/cosmolike_postprocessing_<probe>.png and .pdf
      (plot_probe).
    """
    output.mkdir(parents=True, exist_ok=True)
    for probe in PROBES:
        entry = load(records / probe / "cosmolike_postprocessing.json")
        plot_probe(entry, probe, output / f"cosmolike_postprocessing_{probe}")


def default_records(script):
    """Read both probes from the same run, local scan or published folder."""
    run = os.environ.get("COCOA_TEST_RUN")
    if run:
        return Path(run).resolve() / "tests/data_vector/w0wa_accuracy"
    standalone = script.parents[2] / "chains/test_w0wa_accuracy"
    if all((standalone / probe / "cosmolike_postprocessing.json").is_file()
           for probe in PROBES):
        return standalone
    return script.with_name("w0wa_accuracy")


def main(script):
    """Plot both probes into the project chains folder by default."""
    from argparse import ArgumentParser

    parser = ArgumentParser(description="Plot the CosmoLike postprocessing scan of both w0wa probes.")
    parser.add_argument("--records", type=Path, default=default_records(script),
                        help="Folder of <probe>/cosmolike_postprocessing.json")
    parser.add_argument("--output", type=Path,
                        default=script.parents[2] / "chains/plot_cosmolike_postprocessing",
                        help="Folder for the two postprocessing figures")
    args = parser.parse_args()
    plot(args.records, args.output)
    print(f"wrote {args.output}/cosmolike_postprocessing_<probe>.png and .pdf")
