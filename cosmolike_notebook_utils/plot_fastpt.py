"""Plot the matched-linear-power FAST-PT comparison of the shared test suite.

The C and Python tables in one comparison arm use the same wavenumbers and
linear input power. The plots use the signed spectra and band residuals from
that comparison, in physical FAST-PT units. No native interface or theory
calculation is needed to draw them.
"""

import numpy as np


_IA_LABELS = {
    "tt_E": r"$P_{\rm tt,E}$",
    "tt_B": r"$P_{\rm tt,B}$",
    "ta_dE1": r"$P_{\rm ta,dE1}$",
    "ta_dE2": r"$P_{\rm ta,dE2}$",
    "ta_0E0E": r"$P_{\rm ta,0E0E}$",
    "ta_0B0B": r"$P_{\rm ta,0B0B}$",
    "mix_A": r"$P_{\rm mix,A}$",
    "mix_B": r"$P_{\rm mix,B}$",
    "mix_DEE": r"$P_{\rm mix,DEE}$",
    "mix_DBB": r"$P_{\rm mix,DBB}$",
}
_BIAS_LABELS = {
    "P_d1d2": r"$P_{\delta,\delta^2}$",
    "P_d2d2": r"$P_{\delta^2,\delta^2}$",
    "P_d1s2": r"$P_{\delta,s^2}$",
    "P_d2s2": r"$P_{\delta^2,s^2}$",
    "P_s2s2": r"$P_{s^2,s^2}$",
    "P_d1p3": r"$P_{\delta,\mathrm{3nl}}$",
}
_SUBTRACTION_LABELS = {
    "P_d2d2": r"$-\,2\sigma_4$",
    "P_d2s2": r"$-\,(4/3)\sigma_4$",
    "P_s2s2": r"$-\,(8/9)\sigma_4$",
}
_BLUE = "#0072B2"
_ORANGE = "#E69F00"
_PURPLE = "#CC79A7"
_SURVEY_RANGE = (1e-3, 1.0)


def _check_range(k_range, k):
    """Check the log-axis limits before creating a figure."""
    lo, hi = k_range
    if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi):
        raise ValueError("k_range must contain ordered finite positive bounds")
    if not np.any((lo <= k) & (k <= hi)):
        raise ValueError("k_range contains no sampled wavenumbers")


def _save_figure(fig, save_path):
    """On success the notebook owns the figure. On failure release it here."""
    if save_path is not None:
        from matplotlib import pyplot as plt
        try:
            fig.savefig(save_path, dpi=180)
        except Exception:
            plt.close(fig)
            raise


def _signed_spectrum(ax, k, power, *, color, width, marker, adjusted=False):
    """Draw the absolute magnitude of each signed piece on a log axis."""
    # NaNs create a break at a zero or a change of sign, rather than joining
    # two branches of the absolute value across the zero.
    step = max(1, len(k) // 9)
    offset = 0 if color == _BLUE else step // 2
    for positive, linestyle in ((True, "-"), (False, "--")):
        keep = power > 0 if positive else power < 0
        ax.plot(
            k,
            np.where(keep, np.abs(power), np.nan),
            color=color,
            linewidth=width,
            linestyle=linestyle,
            marker="^" if adjusted else marker,
            markerfacecolor="none" if adjusted else color,
            markersize=3.0,
            markevery=(offset, step),
        )
    ax.set_xscale("log")
    ax.set_yscale("log")


def _draw_residuals(ax, k, residuals, *, adjusted=False):
    """Draw the comparison's relative and peak-normalized residuals in percent."""
    for name, color, style, marker in (
        ("relative", _PURPLE, "-", "o"),
        ("peak_normalized", "black", "--", "s"),
    ):
        ax.plot(
            k,
            100.0 * residuals[name],
            color=color,
            linestyle=style,
            linewidth=1.3,
            marker="^" if adjusted else marker,
            markerfacecolor="none" if adjusted else color,
            markersize=3.0,
            markevery=max(1, len(k) // 9),
        )
    # A signed logarithmic scale retains zero and shows small residuals even
    # when the larger-scale or sign-crossing errors are several orders higher.
    from matplotlib.ticker import SymmetricalLogLocator

    ax.set_yscale("symlog", linthresh=1e-3)
    locator = SymmetricalLogLocator(linthresh=1e-3, base=10)
    locator.set_params(numticks=5)
    ax.yaxis.set_major_locator(locator)
    ax.axhline(0, color="0.6", linewidth=0.7, zorder=0)


def _mark_scales(ax, k_cutoff, k_range):
    """Mark an illustrative survey band and the table's high-k cutoff."""
    ax.set_xscale("log")
    ax.set_xlim(k_range)
    ax.axvspan(*_SURVEY_RANGE, color="0.92", zorder=0)
    if k_range[0] <= k_cutoff <= k_range[1]:
        ax.axvline(k_cutoff, color="0.4", linestyle=":", linewidth=1.2, zorder=0)


def _draw_pair(top, bottom, table, key, k_range, *, adjusted=False):
    """Draw one stored matched comparison, with the residuals directly below."""
    k = np.asarray(table["c"]["k"])
    selected = (k >= k_range[0]) & (k <= k_range[1])
    for source, color, width, marker in (
        ("c", _BLUE, 2.2, "o"),
        ("python", _ORANGE, 1.6, "s"),
    ):
        _signed_spectrum(
            top, k[selected], np.asarray(table[source][key])[selected],
            color=color, width=width, marker=marker, adjusted=adjusted,
        )
    residual = table["residuals"][key]
    _draw_residuals(
        bottom,
        k[selected],
        {name: np.asarray(residual[name])[selected]
         for name in ("relative", "peak_normalized")},
        adjusted=adjusted,
    )


def _comparison_legend(fig, *, subtracted=False, title=None):
    """Keep the common legend outside the data panels."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([], [], color=_BLUE, linewidth=2.2, marker="o", markersize=3,
               label="C-FAST-PT"),
        Line2D([], [], color=_ORANGE, linewidth=1.6, marker="s", markersize=3,
               label="Python FAST-PT"),
        Line2D([], [], color="0.2", linestyle="-", label="Positive spectrum"),
        Line2D([], [], color="0.2", linestyle="--", label="Negative spectrum"),
        Line2D([], [], color=_PURPLE, linewidth=1.3, marker="o", markersize=3,
               label="Relative residual"),
        Line2D([], [], color="black", linewidth=1.3, linestyle="--", marker="s",
               markersize=3, label="Peak-normalized residual"),
        Patch(facecolor="0.92", label=r"Illustrative survey range"),
        Line2D([], [], color="0.4", linestyle=":", label=r"$k_{\rm cutoff}$"),
    ]
    if subtracted:
        handles.append(Line2D([], [], color="0.2", marker="^", markersize=3,
                              markerfacecolor="none", label=r"$\sigma_4$ subtracted"))
    fig.legend(handles=handles, loc="outside upper center", ncols=4, frameon=False,
               title=title, title_fontsize=13)


def _paired_grid(table, labels, *, k_range, ncols, subtract_sigma4=False,
                 legend_title=None):
    """Lay out one spectrum and one residual axis per physical kernel."""
    from matplotlib import pyplot as plt

    nrows = len(labels) // ncols
    fig = plt.figure(figsize=(4.4 * ncols + 1.2, 3.4 * nrows + 1.3),
                     layout="constrained")
    outer = fig.add_gridspec(nrows, ncols)
    axes = np.empty((nrows, ncols, 2), dtype=object)
    for index, (key, label) in enumerate(labels.items()):
        row, col = divmod(index, ncols)
        pair = outer[row, col].subgridspec(2, 1, height_ratios=(2, 1), hspace=0.02)
        top = fig.add_subplot(pair[0])
        bottom = fig.add_subplot(pair[1], sharex=top)
        axes[row, col] = (top, bottom)
        _draw_pair(top, bottom, table, key, k_range)
        if subtract_sigma4 and key in _SUBTRACTION_LABELS:
            _draw_pair(top, bottom, table, key + "_subtracted", k_range, adjusted=True)
            label += " (raw and " + _SUBTRACTION_LABELS[key] + ")"
        if key == "P_d1p3":
            label += "\nC fixed tab_d1d3, Python cosmology dependent"
        top.set_title(label)
        for ax in (top, bottom):
            _mark_scales(ax, table["c"]["k_cutoff"], k_range)
        top.tick_params(labelbottom=False)
        if col == 0:
            top.set_ylabel(r"$|P(k)|$ [$(\mathrm{Mpc}/h)^3$]")
            bottom.set_ylabel("Residual [%]")
        if row == nrows - 1:
            bottom.set_xlabel(r"$k$ [$h/\mathrm{Mpc}$]")
    _comparison_legend(fig, subtracted=subtract_sigma4, title=legend_title)
    return fig, axes


def plot_ia_comparison(comparison, *, k_range=(1e-4, 20.0), save_path=None):
    """Show all ten TATT IA spectra and matched-power residuals at z = 0.

    ``comparison`` is the dictionary returned by compare_cfastpt_vs_fastpt.
    For each kernel, the upper axis shows magnitude with a dashed line for
    a negative spectrum, and the lower axis shows percent residuals. The
    relative residual is signed and masked near zeros of the Python curve.
    The peak-normalized absolute residual uses the peak of that curve in
    each comparison band. The shaded range is illustrative of survey scales.

    ``k_range`` is the displayed wavenumber range in h/Mpc. ``save_path``
    optionally names a figure file. Returns (fig, axes) with axes shaped
    (5, 2, 2), the last axis indexing spectrum and residual panels.
    """
    import matplotlib
    from shared_test_units.plot_style import set_figure_style

    _check_range(k_range, comparison["requested"]["ia"]["c"]["k"])
    with matplotlib.rc_context():
        set_figure_style()
        fig, axes = _paired_grid(
            comparison["requested"]["ia"], _IA_LABELS, k_range=k_range, ncols=2,
        )
        _save_figure(fig, save_path)
    return fig, axes


def plot_bias_comparison(comparison, *, k_range=(1e-4, 20.0),
                         subtract_sigma4=True, save_path=None):
    """Show six galaxy-bias spectra and the constant low-k contributions.

    ``comparison`` contains the physical-unit raw and plateau-subtracted
    spectra. With ``subtract_sigma4=True``, the three affected panels show
    both forms (open triangles identify the subtracted curves). The header
    reports sigma4 in (Mpc/h)^3 and its signed relative difference. C uses
    the fixed tab_d1d3 table for the P_d1p3 shape, while Python computes its
    cosmology-dependent template.

    ``k_range`` is in h/Mpc. ``save_path`` optionally names a figure file.
    Returns (fig, axes) with axes shaped (2, 3, 2), indexing spectrum and
    residual in the last dimension.
    """
    import matplotlib
    from shared_test_units.plot_style import set_figure_style

    table = comparison["requested"]["bias"]
    _check_range(k_range, table["c"]["k"])
    with matplotlib.rc_context():
        set_figure_style()
        sigma4 = table["sigma4"]
        legend_title = (
            r"$\sigma_4$ [$(\mathrm{Mpc}/h)^3$]  "
            f"C = {sigma4['c']:.6g}, Python = {sigma4['python']:.6g}, "
            f"relative difference = {100.0 * sigma4['relative']:+.3g}%"
        )
        fig, axes = _paired_grid(
            table, _BIAS_LABELS, k_range=k_range, ncols=3,
            subtract_sigma4=subtract_sigma4, legend_title=legend_title,
        )
        _save_figure(fig, save_path)
    return fig, axes


def plot_internal_boost_and_p13_kernels(comparison, *, save_path=None):
    """Show internal-grid sensitivity and the analytic radial P13 kernels.

    ``comparison`` supplies matched-power comparisons for the requested
    internal grid and, when computed, the full internal grid. Four example
    IA and bias kernels show their signed relative residuals against Python.
    The radial kernels are the dimensionless factors entering the P13
    integrals. Their exact midpoint is r=1 and the C asymptotic expansions
    switch at |ln r|=3. The plotting method distinguishes signs using the
    same line convention as the spectra. Missing optional comparisons are
    omitted. ``save_path`` optionally names the figure file.

    Returns (fig, axes). The first two rows contain the internal-grid
    residual comparisons. The optional third row contains the P13 kernels.
    """
    import matplotlib
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from shared_test_units.plot_style import set_figure_style

    p13 = comparison["p13_kernels"]
    nrows = 3 if p13 is not None else 2
    arms = [(comparison["requested"], _BLUE, "-", "o", 2.2)]
    exact = comparison["exact_internal"]
    if exact is not None and exact is not comparison["requested"]:
        arms.append((exact, _ORANGE, "--", "s", 1.6))
    with matplotlib.rc_context():
        set_figure_style()
        fig, axes = plt.subplots(nrows, 2, figsize=(11.5, 3.0 * nrows + 1.2),
                                 layout="constrained")
        samples = (
            ("ia", "tt_E", _IA_LABELS["tt_E"]),
            ("ia", "ta_dE2", _IA_LABELS["ta_dE2"]),
            ("bias", "P_d1d2", _BIAS_LABELS["P_d1d2"]),
            ("bias", "P_d2d2_subtracted", _BIAS_LABELS["P_d2d2"] + r" $-2\sigma_4$"),
        )
        for ax, (group, key, label) in zip(axes[:2].flat, samples):
            for arm, color, style, marker, width in arms:
                k = arm[group]["c"]["k"]
                relative = arm[group]["residuals"][key]["relative"]
                selected = (k >= 1e-3) & (k <= 10.0)
                ax.plot(k[selected], 100.0 * relative[selected], color=color,
                        linestyle=style, linewidth=width, marker=marker, markersize=3,
                        markevery=max(1, np.count_nonzero(selected) // 12))
            ax.axhline(0, color="0.6", linewidth=0.7, zorder=0)
            ax.set_xscale("log")
            ax.set_xlim(1e-3, 10.0)
            ax.set_yscale("symlog", linthresh=1e-3)
            ax.set_title(label)
            ax.set_xlabel(r"$k$ [$h/\mathrm{Mpc}$]")
            ax.set_ylabel("Relative residual [%]")
        handles = [
            Line2D([], [], color=color, linestyle=style, marker=marker,
                   linewidth=width, markersize=3,
                   label=f"Internal boost {arm['internal_boost']:g} vs Python")
            for arm, color, style, marker, width in arms
        ]
        if p13 is not None:
            r = np.asarray(p13["k_ratio"])
            for ax, key, label in zip(
                axes[2], ("delta_e2", "mix_b"), (r"$\delta_{e2}$", r"${\rm mix}_b$"),
            ):
                _signed_spectrum(ax, r, np.asarray(p13["c"][key]),
                                 color=_BLUE, width=2.2, marker="o")
                _signed_spectrum(ax, r, np.asarray(p13["python"][key]),
                                 color=_PURPLE, width=1.6, marker="D")
                for switch in (np.exp(-3.0), np.exp(3.0)):
                    ax.axvline(switch, color="0.5", linestyle=":", linewidth=1.2, zorder=0)
                ax.axvline(1.0, color="0.3", linestyle="-.", linewidth=1.2, zorder=0)
                ax.set_title(label + " radial kernel")
                ax.set_xlabel(r"$r = q/k$")
                ax.set_ylabel(r"$|\mathrm{kernel}(r)|$")
            handles += [
                Line2D([], [], color=_BLUE, linewidth=2.2, marker="o", markersize=3,
                       label="C radial kernel"),
                Line2D([], [], color=_PURPLE, linewidth=1.6, marker="D", markersize=3,
                       label="Analytic radial kernel"),
                Line2D([], [], color="0.2", linestyle="-", label="Positive radial kernel"),
                Line2D([], [], color="0.2", linestyle="--", label="Negative radial kernel"),
                Line2D([], [], color="0.3", linestyle="-.", label=r"$r = 1$"),
                Line2D([], [], color="0.5", linestyle=":", label=r"$|\ln r| = 3$"),
            ]
        fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False)
        _save_figure(fig, save_path)
    return fig, axes
