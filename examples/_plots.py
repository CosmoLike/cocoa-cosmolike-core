"""Plot the six synthetic surveys using the CosmoLike notebook utilities.

Start with figures() at the bottom. Every plot reads the same arrays that
the script can save, so a redraw never needs cosmological calculations.
The notebook functions return Matplotlib figures when given show=None.
"""

from importlib import import_module
from itertools import groupby
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, LogFormatterSciNotation, NullFormatter

from cosmolike_notebook_utils import plot_covariances as pcov
from cosmolike_notebook_utils import plot_datavectors as plots
from cosmolike_notebook_utils import plot_datavectors_cluster as pdc


CURVE_COLOR = "#8994a1"
KEEP_COLOR = "#176b96"

# The probe sequence also identifies older .npz files without a survey tag.
SURVEYS = {
    "roman_real_3x2pt": ("Roman real space", "xi_plus xi_minus gamma_t w"),
    "roman_fourier_3x2pt": ("Roman Fourier space", "EE gE gg"),
    "des_y3_4x2pt_n": ("DES Y3-like 4×2pt + N", "w_gg w_cg N w_cc Y_cs"),
    "des_y3_6x2pt_n": ("DES Y3-like 6×2pt + N", "xi_plus xi_minus gamma_t_gs w_gg w_cg N w_cc Y_cs"),
    "des_y3_6x2pt_cmb": ("DES Y3-like 6×2pt with CMB lensing", "xi_plus xi_minus gamma_t w_theta gk ks kk"),
    "des_3pcf": ("Aperture mass", "Map3"),
}

LABELS = {
    "xi_plus": r"$\xi_+$", "xi_minus": r"$\xi_-$",
    "gamma_t": r"$\gamma_t$", "gamma_t_gs": r"$\gamma_t$",
    "w": r"$w$", "w_theta": r"$w$", "w_gg": r"$w_{gg}$",
    "EE": r"$EE$", "gE": r"$gE$", "gg": r"$gg$",
    "N": r"$N$", "Y_cs": r"$Y_{cs}$", "w_cg": r"$w_{cg}$", "w_cc": r"$w_{cc}$",
    "ks": r"$\kappa\gamma$", "gk": r"$g\kappa$", "kk": r"$\kappa\kappa$",
}


def matrix_figures(data, survey):
    """Build the correlation matrix in the exact order used by the fit."""
    # Select both axes before dividing by the standard deviations. In
    # particular, the outer Y bins have zero variance by construction.
    mask = data["mask"]
    pair = np.ix_(mask, mask)
    total = data["covariance"][pair]
    groups = data["probe"][mask]
    if groups[0] == "Map3":
        # Triplets are sorted, so their first source index partitions
        # the matrix without changing the order of any measurements.
        groups = [f"i = {i+1}" for i in data["bins"][mask, 0]]
    labels, sizes = [], []
    for key, rows in groupby(groups):
        labels.append(LABELS.get(key, key))
        sizes.append(len(list(rows)))

    fig, ax = pcov.plot_correlation(
        total, block_sizes=sizes, block_labels=labels, figsize=(8, 7), show=None,
    )
    ax.set_title(f"{survey}  ·  {mask.sum():,} retained measurements", pad=14)
    yield "correlation", fig

    if "ssc" in data:
        # All three terms use the same denominator sqrt(C_ii C_jj)
        # from the total matrix, so the maps add to the correlation.
        components = {label: data[key][pair] for label, key in
                      [("Gaussian", "gaussian"), ("SSC", "ssc"), ("cNG", "cng")]}
        fig, _ = pcov.plot_covariance_components(
            total, components, block_sizes=sizes, block_labels=labels, show=None,
        )
        yield "components", fig


def aperture_figure(data):
    """Match each source triplet to its retained aperture radii."""
    threepcf = import_module("cosmolike_notebook_utils.3pcf")
    keep = data["mask"]
    radius = np.unique(data["theta_arcmin"][keep])
    triplets = data["bins"][keep][::len(radius)]
    # The third moment varies fastest in radius within a triplet.
    # Check the row order before reshaping, including the error bars.
    shape = (len(triplets), len(radius))
    if (not np.array_equal(data["bins"][keep], np.repeat(triplets, len(radius), axis=0))
            or not np.array_equal(data["theta_arcmin"][keep], np.tile(radius, len(triplets)))):
        raise ValueError("Each source triplet needs the same ordered aperture radii")
    mean = data["signal"][keep].reshape(shape)
    sigma = np.sqrt(np.diag(data["covariance"])[keep]).reshape(shape)
    fig, _ = threepcf.plot_Map3(
        [(radius, mean)], triplets=triplets, data=(radius, mean), sigma=sigma,
        legend=["Third aperture moment"], marker=[""], bintextpos=None,
        colorbar=None, show=None, ncols=5, figsize=(15, 10),
    )
    # The bars are forecast uncertainties, with no observed data here.
    fig.legends[0].get_texts()[-1].set_text(r"Forecast $\pm 1\sigma$")
    return fig


def cmb_figure(data):
    """Show the two signed CMB cross-correlations and the kappa bandpowers."""
    # The CMB vector mixes angular and harmonic coordinates. A linear
    # vertical scale preserves the sign changes of the galaxy cross.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    fig.suptitle("CMB lensing  ·  synthetic DES Y3-like survey", fontsize=18)
    for ax, name, leg, title, label, factor in [
        (axes[0], "gk", 0, "Galaxy positions", r"$10^2\,\theta\,w_{g\kappa}$", 1.e2),
        (axes[1], "ks", 1, "Source shear", r"$10^3\,\theta\,w_{\kappa\gamma}$", 1.e3),
    ]:
        rows = data["probe"] == name
        bins = data["bins"][:, leg]
        ids = np.unique(bins[rows])
        for i, color in zip(ids, plt.cm.viridis(np.linspace(0.08, 0.85, len(ids)))):
            select = rows & (bins == i)
            theta = data["theta_arcmin"][select]
            kept = np.flatnonzero(data["mask"][select])
            ax.semilogx(theta, factor * theta * data["signal"][select],
                        color=color, label=str(i+1), marker="o", markersize=4,
                        markevery=kept.tolist())
        ax.set(title=title, xlabel=r"$\theta$ [arcmin]", ylabel=label)
        ax.legend(title="Redshift bin", ncol=3, frameon=False, loc="upper left",
                  handlelength=1.0, columnspacing=0.9)
    # Plot the noise-debiased signal. Reconstruction noise contributes
    # to the uncertainty in each band through its covariance diagonal.
    kk = (data["probe"] == "kk") & data["mask"]
    axes[2].errorbar(data["ell"][kk], 1.e7 * data["signal"][kk],
                     yerr=1.e7 * np.sqrt(np.diag(data["covariance"])[kk]),
                     fmt="o-", capsize=3, color=KEEP_COLOR)
    axes[2].set(xscale="log", title=r"Convergence power  $\pm 1\sigma$",
                xlabel=r"Multipole $\ell$", ylabel=r"$10^7\, C_{\ell}^{\kappa\kappa}$")
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.axhline(0, lw=0.8, color="0.55")
    return fig


def _pack(data, name, coordinate, shape, symmetric=False):
    """Pack measured pairs on a shared scale grid, independently of row order."""
    select = data['probe'] == name
    scale = data[coordinate][select]
    pair = data['bins'][select]
    if 'field_type' in data:
        # The cluster forecast numbers all fields together. The optical
        # plotters expect local redshift indices for lenses and sources.
        pair = data['field_redshift_bin'][pair]
    if symmetric:
        pair = np.sort(pair, axis=1)
    signal = data['signal'][select]
    mask = data['mask'][select]
    grid = np.unique(scale)
    # The notebook plotters use a zero curve to mark an unmeasured pair
    # as excluded. Keep the true amplitude of every measured pair,
    # including the angular scales removed later by the boolean mask.
    values = np.zeros((len(grid), *shape))
    keep = np.zeros_like(values, dtype=bool)
    present = np.zeros(shape, dtype=bool)
    for i, j in np.unique(pair, axis=0):
        match = (pair[:, 0] == i) & (pair[:, 1] == j)
        # Sort this pair by its own coordinate and check it is complete.
        indices = np.flatnonzero(match)[np.argsort(scale[match])]
        if not np.array_equal(scale[indices], grid):
            raise ValueError(f'{name} bin pair {(i, j)} has a different scale grid')
        values[:, i, j], keep[:, i, j] = signal[indices], mask[indices]
        present[i, j] = True
        if symmetric:
            values[:, j, i], keep[:, j, i] = values[:, i, j], keep[:, i, j]
            present[j, i] = True
    if not np.all(np.isfinite(values)) or not np.all(grid > 0):
        raise ValueError(f'{name} contains nonfinite predictions or invalid scales')
    return grid, values, keep, present


def _decorate(result, keep, present, layout, title, subtitle):
    """Style the shared helpers' own curves, preserving every plotted ordinate."""
    fig, axes = result
    for i, j in zip(*np.nonzero(present)):
        if layout == 'triangle' and i > j:
            continue  # the helper shows each symmetric pair once
        ax = axes[i] if layout == 'diagonal' else axes[j, i]
        if len(ax.lines) != 1:
            raise ValueError(f'Expected one plotted prediction for bin pair {(i, j)}')
        line = ax.lines[0]
        line.set(color=CURVE_COLOR, linewidth=1.2, marker='o', markersize=2.9,
                 markeredgewidth=0, markerfacecolor=KEEP_COLOR,
                 markevery=np.flatnonzero(keep[:, i, j]).tolist())
    for ax in np.ravel(axes):
        if not ax.axison:
            continue
        # Keep pair labels clear of the measurements. The plotter itself
        # positions the labels in linear cosmic shear panels.
        if ax.get_yscale() == 'log' or layout == 'rectangle':
            for annotation in ax.texts:
                if annotation.get_text().startswith('$('):
                    ax.set_title(annotation.get_text(), fontsize=10, pad=3)
                    annotation.remove()
        if ax.get_yscale() == 'log':
            low, high = ax.get_ylim()
            if np.log10(high/low) < 1:
                ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(LogFormatterSciNotation(
                    base=10, labelOnlyBase=False, minor_thresholds=(np.inf, np.inf)))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis='y', labelsize=7, pad=2)
    width, height = fig.get_size_inches()
    fig.subplots_adjust(left=max(0.085, 1.05/width), right=0.98,
                        top=1-1.18/height, bottom=max(0.07, 0.60/height))
    # Some helpers set spacing on their GridSpec, overriding subplots_adjust.
    np.ravel(axes)[0].get_gridspec().update(wspace=0.55, hspace=0.30)
    fig.suptitle(title, fontsize=16, y=1-0.13/height)
    fig.text(0.5, 1-0.41/height, subtitle, ha='center', va='top', fontsize=10)
    fig.legend(handles=[
        Line2D([], [], color=CURVE_COLOR, linewidth=1.2, label='Full prediction'),
        Line2D([], [], marker='o', markersize=4, markerfacecolor=KEEP_COLOR,
               markeredgewidth=0, linestyle='None', label='Retained after scale cuts'),
    ], loc='upper center', bbox_to_anchor=(0.5, 1-0.65/height),
        ncol=2, frameon=False, fontsize=10, borderaxespad=0)
    return fig


def optical_figures(data):
    """Yield the optical figures in shear, galaxy–shear, clustering order."""
    names = set(data['probe'])
    nlens = data['lens_nz'].shape[1]-1
    nsource = data['source_nz'].shape[1]-1
    shape = (nsource, nsource)
    common = dict(show=None, yaxislabelsize=11, xaxislabelsize=10,
                  yaxisticklabelsize=8, xaxisticklabelsize=8,
                  bintextsize=10, colorbar=None)
    shear_style = dict(**common, figsize=(max(9, 2.2*nsource), max(8, 1.9*nsource)),
                       wspace=0.43, hspace=0.16)
    if 'EE' in names:
        ell, ee, keep, present = _pack(data, 'EE', 'ell', shape, symmetric=True)
        if not present.all():
            raise ValueError('Incomplete cosmic shear triangle')
        result = plots.plot_C_ss_tomo_limber(ell, [ee], lmin=ell[0]/1.05,
                                             lmax=ell[-1]*1.05, **shear_style)
        yield 'shear', _decorate(result, keep, present, 'triangle', 'Cosmic shear power',
                                  'Each panel compares two source redshift bins')
    elif 'xi_plus' in names:
        theta, plus, keep_plus, present_plus = _pack(data, 'xi_plus', 'theta_arcmin', shape, True)
        angles, minus, keep_minus, present_minus = _pack(data, 'xi_minus', 'theta_arcmin', shape, True)
        if not np.array_equal(theta, angles) or not (present_plus.all() and present_minus.all()):
            raise ValueError('Incomplete or inconsistent cosmic shear triangles')
        for sign, name, keep, present, label in (
                (1, 'xi_plus', keep_plus, present_plus, r'$\xi_+$'),
                (-1, 'xi_minus', keep_minus, present_minus, r'$\xi_-$')):
            result = plots.plot_xi(sign, [(theta, plus, minus)],
                                   thetashow=[theta[0]/1.05, theta[-1]*1.05], **shear_style)
            yield name, _decorate(result, keep, present, 'triangle', f'Cosmic shear {label}',
                                  'Each panel compares two source redshift bins')

    shape = (nlens, nsource)
    cross_style = dict(**common, figsize=(max(9, 2.25*nlens), max(7, 1.9*nsource)))
    if 'gE' in names:
        ell, cross, keep, present = _pack(data, 'gE', 'ell', shape)
        result = plots.plot_C_gs_tomo_limber(ell, [cross], lmin=ell[0]/1.05,
                                             lmax=ell[-1]*1.05, **cross_style)
    elif 'gamma_t' in names or 'gamma_t_gs' in names:
        name = 'gamma_t' if 'gamma_t' in names else 'gamma_t_gs'
        theta, cross, keep, present = _pack(data, name, 'theta_arcmin', shape)
        result = plots.plot_gammat_tomo_limber([(theta, cross)],
                    thetashow=[theta[0]/1.05, theta[-1]*1.05], **cross_style)
    else:
        result = None
    if result is not None:
        yield 'galaxy_shear', _decorate(result, keep, present, 'rectangle',
                    'Galaxy–galaxy lensing',
                    'Lens bins across columns and source bins down rows. Log axis shows magnitude.')

    # In 4x2pt+N only the first three galaxy bins are measured for w_gg.
    name = next((name for name in ('gg', 'w', 'w_theta', 'w_gg') if name in names), None)
    if name is not None:
        nmeasured = np.max(data['bins'][data['probe'] == name, 0])+1
        shape = (nmeasured, nmeasured)
        cluster_style = dict(**common, figsize=(max(9, 2.25*nmeasured), 4.0))
        fourier = name == 'gg'
        grid, auto, keep, present = _pack(data, name, 'ell' if fourier else 'theta_arcmin', shape)
        if not np.array_equal(present, np.eye(nmeasured, dtype=bool)):
            raise ValueError('Clustering helper needs every measured auto-correlation')
        if fourier:
            result = plots.plot_C_gg_tomo(grid, [auto], lmin=grid[0]/1.05,
                                          lmax=grid[-1]*1.05, **cluster_style)
        else:
            result = plots.plot_wtheta_tomo([(grid, auto)],
                        thetashow=[grid[0]/1.05, grid[-1]*1.05], **cluster_style)
        subtitle = 'One auto-correlation per measured lens redshift bin'
        if not fourier:
            subtitle += '. Log axis shows magnitude.'
        yield 'clustering', _decorate(result, keep, present, 'diagonal', 'Galaxy clustering', subtitle)


def cluster_figures(data):
    """Yield counts, clustering and localized cluster lensing figures."""
    probe, bins = data["probe"], data["bins"]
    signal, mask = data["signal"], data["mask"]
    redshift, richness = data["field_redshift_bin"], data["field_richness_bin"]
    richness_edges = data["richness_edges"]
    nr, nz = len(richness_edges) - 1, len(data["cluster_redshift_edges"]) - 1
    nl = data["lens_nz"].shape[1] - 1
    ns = data["source_nz"].shape[1] - 1

    rows = probe == "N"
    field = bins[rows, 0]
    idx = richness[field], redshift[field]
    counts = np.zeros((nr, nz))
    counts[idx] = signal[rows]
    # These points are forecasts at the model mean, with marginal 1-sigma
    # uncertainties from the full joint covariance, including count SSC.
    error = np.zeros_like(counts)
    error[idx] = np.sqrt(np.diag(data["covariance"])[rows])
    kept = np.full_like(counts, np.nan)
    kept[idx] = np.where(mask[rows], signal[rows], np.nan)
    fig, _ = pdc.plot_N_cluster(
        [counts], richness_edges=richness_edges, data=(kept, error),
        legend=["Expected counts"], datalabel="Forecast uncertainty",
        show=None,
    )
    yield "counts", fig

    theta = np.unique(data["theta_arcmin"][probe != "N"])
    angle_index = np.searchsorted(theta, data["theta_arcmin"])
    # The notebook layout always puts theta and richness first.
    # Cluster field IDs encode both richness and redshift; galaxy and
    # source field IDs encode only their own tomographic redshift bins.
    #
    # Zero placeholders are reserved for absent tomographic pairs.
    # Plot the full mean curves and mark the retained analysis points
    # using the utilities' NaN convention for excluded points.
    def block(name, shape, cluster_pair=False):
        rows = probe == name
        i, j = bins[rows].T
        idx = (angle_index[rows], richness[i], redshift[i], redshift[j])
        if cluster_pair:
            idx = (angle_index[rows], richness[i], richness[j], redshift[i])
        values = np.zeros((len(theta),) + shape)
        kept = np.full_like(values, np.nan)
        values[idx] = signal[rows]
        kept[idx] = np.where(mask[rows], signal[rows], np.nan)
        return [(theta, values)], (theta, kept, None)

    options = dict(show=None, datalabel="Kept forecast bins", markersize=3)
    rows = probe == "w_cc"
    # Include all represented richness pairs, including cross-richness.
    pairs = np.unique(richness[bins[rows]], axis=0).tolist()
    curves, points = block("w_cc", (nr, nr, nz), cluster_pair=True)
    fig, _ = pdc.plot_wcc_tomo(curves, pairs=pairs, data=points, **options)
    yield "w_cc", fig

    curves, points = block("w_cg", (nr, nz, nl))
    fig, _ = pdc.plot_wcg_tomo(curves, data=points, **options)
    yield "w_cg", fig

    curves, points = block("Y_cs", (nr, nz, ns))
    # Sigma in the notebook plotter denotes localized shear (Y gamma_t).
    # It drops the outermost angular row, a constructed zero of Y.
    fig, axes = pdc.plot_sigma_cluster_tomo(curves, data=points, **options)
    for ax in np.ravel(axes):
        if ax.get_ylabel():
            ax.set_ylabel(r"$|Y_{cs}(\theta)|$")
    yield "Y_cs", fig


def figures(data, case):
    """Yield one figure at a time to bound memory for large survey matrices."""
    survey, _ = SURVEYS[case]
    probes = list(dict.fromkeys(data["probe"]))
    yield from matrix_figures(data, survey)
    if "Map3" in probes:
        yield "aperture", aperture_figure(data)
        return
    yield from optical_figures(data)
    if "N" in probes:
        yield from cluster_figures(data)
    if "kk" in probes:
        yield "cmb_lensing", cmb_figure(data)


def save_figures(data, case, directory, extension):
    """Render in a temporary folder, then publish the complete set together."""
    directory.mkdir(parents=True, exist_ok=True)
    style = {"font.family": "STIXGeneral", "mathtext.fontset": "stix",
             "font.size": 12, "savefig.bbox": "tight", "savefig.facecolor": "white"}
    with plt.rc_context(style), TemporaryDirectory(dir=directory) as scratch:
        for name, figure in figures(data, case):
            try:
                path = Path(scratch) / f"{case}_{name}.{extension}"
                figure.savefig(path, dpi=144, pad_inches=0.12)
            finally:
                plt.close(figure)
        for path in sorted(Path(scratch).iterdir()):
            target = directory / path.name
            with path.open("rb") as source, target.open("xb") as output:
                copyfileobj(source, output)
            print(f"Saved {target}")
