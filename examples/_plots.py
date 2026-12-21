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
from matplotlib.colors import LinearSegmentedColormap

from cosmolike_notebook_utils import plot_covariances as pcov
from cosmolike_notebook_utils import plot_datavectors as plots
from cosmolike_notebook_utils import plot_datavectors_cluster as pdc


# EXAMPLE_EVALUATE1 uses this palette for Roman Fourier. We give the
# notebook plotters one model, so they use just its first color.
FOURIER_CMAP = LinearSegmentedColormap.from_list(
    "okabe_ito_sweep", ["#0072B2", "#CC79A7", "#D55E00"],
)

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
    for ax, name, leg, title, label, factor in [
        (axes[0], "gk", 0, "Galaxy positions", r"$10^2\,\theta\,w_{g\kappa}$", 1.e2),
        (axes[1], "ks", 1, "Source shear", r"$10^3\,\theta\,w_{\kappa\gamma}$", 1.e3),
    ]:
        rows = data["probe"] == name
        bins = data["bins"][:, leg]
        ids = np.unique(bins[rows])
        for i in ids:
            select = rows & (bins == i)
            theta = data["theta_arcmin"][select]
            # The DES x Planck notebook uses one line per redshift bin.
            ax.semilogx(theta, factor * theta * data["signal"][select], label=str(i+1))
        ax.set(title=title, xlabel=r"$\theta$ [arcmin]", ylabel=label)
        ax.legend(title="Redshift bin", ncol=3, frameon=False, loc="upper left",
                  handlelength=1.0, columnspacing=0.9)
    # Plot the noise-debiased signal. Reconstruction noise contributes
    # to the uncertainty in each band through its covariance diagonal.
    kk = (data["probe"] == "kk") & data["mask"]
    axes[2].errorbar(data["ell"][kk], 1.e7 * data["signal"][kk],
                     yerr=1.e7 * np.sqrt(np.diag(data["covariance"])[kk]),
                     fmt="o-", capsize=3)
    axes[2].set(xscale="log", title=r"Convergence power  $\pm 1\sigma$",
                xlabel=r"Multipole $\ell$", ylabel=r"$10^7\, C_{\ell}^{\kappa\kappa}$")
    for ax in axes:
        ax.axhline(0, lw=0.8, color="0.55")
    return fig


def _optical_pairs(data, rows):
    """Convert a joint catalog's field IDs to the notebook's local bin numbers."""
    pair = data["bins"][rows]
    if "field_type" in data:
        return data["field_redshift_bin"][pair]
    return pair


def _pack(data, name, coordinate, shape, symmetric=False):
    """Pack measured pairs on a shared scale grid, independently of row order."""
    select = data["probe"] == name
    scale = data[coordinate][select]
    pair = _optical_pairs(data, select)
    if symmetric:
        pair = np.sort(pair, axis=1)
    signal = data['signal'][select]
    grid = np.unique(scale)
    # The notebook plotters use a zero curve to mark an unmeasured pair
    # as excluded. Keep the true amplitude of every measured pair,
    # including the angular scales removed later by the boolean mask.
    values = np.zeros((len(grid), *shape))
    present = np.zeros(shape, dtype=bool)
    for i, j in np.unique(pair, axis=0):
        match = (pair[:, 0] == i) & (pair[:, 1] == j)
        # Sort this pair by its own coordinate and check it is complete.
        indices = np.flatnonzero(match)[np.argsort(scale[match])]
        if not np.array_equal(scale[indices], grid):
            raise ValueError(f'{name} bin pair {(i, j)} has a different scale grid')
        values[:, i, j] = signal[indices]
        present[i, j] = True
        if symmetric:
            values[:, j, i] = values[:, i, j]
            present[j, i] = True
    if not np.all(np.isfinite(values)) or not np.all(grid > 0):
        raise ValueError(f'{name} contains nonfinite predictions or invalid scales')
    return grid, values, present


def optical_figures(data):
    """Reproduce the notebook panels for one cosmology, without a sweep bar."""
    names = set(data["probe"])
    nlens = data["lens_nz"].shape[1] - 1
    nsource = data["source_nz"].shape[1] - 1

    # The notebooks join adjacent power spectra on a common vertical axis.
    # Each panel prints the factor alpha applied to that pair for display.
    harmonic = dict(cmap=FOURIER_CMAP, lmin=30, lmax=4000, yaxislabelsize=17,
                    rescale=1, ydecades=4, show=None)
    angles = [0.25, 250] if "kk" in names else [2.5, 250]
    galaxy = dict(bintextpos=[0.8, 0.875], bintextsize=20, ylim=[0.75, 1.3],
                  yaxislabelsize=17, yaxisticklabelsize=14, xaxisticklabelsize=20,
                  thetashow=angles, rescale=1, ydecades=4, show=None)

    # Cosmic shear has one panel per distinct source pair. Real-space
    # xi uses separate linear y axes so it can show signed predictions.
    shape = (nsource, nsource)
    if "EE" in names:
        ell, ee, present = _pack(data, "EE", "ell", shape, symmetric=True)
        if not present.all():
            raise ValueError("Incomplete cosmic shear triangle")
        fig, _ = plots.plot_C_ss_tomo_limber(
            ell, [ee], xaxislabelsize=17, xaxisticklabelsize=15, yaxisticklabelsize=15,
            figsize=(18, 13), wspace=0.4, alphatextpos=[0.55, 0.1], **harmonic,
        )
        yield "shear", fig
    elif "xi_plus" in names:
        theta, plus, p = _pack(data, "xi_plus", "theta_arcmin", shape, symmetric=True)
        angles_minus, minus, m = _pack(data, "xi_minus", "theta_arcmin", shape, symmetric=True)
        if not np.array_equal(theta, angles_minus) or not (p.all() and m.all()):
            raise ValueError("Incomplete or inconsistent cosmic shear triangles")
        for sign, name in [(1, "xi_plus"), (-1, "xi_minus")]:
            fig, _ = plots.plot_xi(
                sign, [(theta, plus, minus)], thetashow=angles, wspace=0.3,
                figsize=(18, 14), yaxislabelsize=15, xaxisticklabelsize=15,
                yaxisticklabelsize=15, rescale=None, show=None,
            )
            yield name, fig

    # Lens redshift runs across columns, source redshift down rows.
    shape = (nlens, nsource)
    if "gE" in names:
        ell, cross, _ = _pack(data, "gE", "ell", shape)
        fig, _ = plots.plot_C_gs_tomo_limber(
            ell, [cross], bintextpos=[0.8, 0.875], bintextsize=18, figsize=(26, 15),
            yaxisticklabelsize=14, xaxisticklabelsize=16, **harmonic,
        )
        yield "galaxy_shear", fig
    elif "gamma_t" in names or "gamma_t_gs" in names:
        name = "gamma_t" if "gamma_t" in names else "gamma_t_gs"
        theta, cross, _ = _pack(data, name, "theta_arcmin", shape)
        fig, _ = plots.plot_gammat_tomo_limber([(theta, cross)], figsize=(21, 13), **galaxy)
        yield "galaxy_shear", fig

    # The 4x2pt + N forecast measures only the first three galaxy bins.
    name = next(key for key in ("gg", "w", "w_theta", "w_gg") if key in names)
    lens = _optical_pairs(data, data["probe"] == name)
    nmeasured = 1 + np.max(lens[:, 0])
    coordinate = "ell" if name == "gg" else "theta_arcmin"
    grid, auto, present = _pack(data, name, coordinate, (nmeasured, nmeasured))
    if not np.array_equal(present, np.eye(nmeasured, dtype=bool)):
        raise ValueError("Clustering helper needs every measured auto-correlation")
    if name == "gg":
        fig, _ = plots.plot_C_gg_tomo(
            grid, [auto], bintextpos=[0.8, 0.85], bintextsize=18, figsize=(26, 4.5),
            yaxisticklabelsize=14, xaxisticklabelsize=14, **harmonic,
        )
    else:
        fig, _ = plots.plot_wtheta_tomo([(grid, auto)], figsize=(21, 2.6), **galaxy)
    yield "clustering", fig


def cluster_figures(data):
    """Yield counts, clustering and localized cluster lensing figures."""
    probe, bins = data["probe"], data["bins"]
    signal, mask = data["signal"], data["mask"]
    redshift, richness = data["field_redshift_bin"], data["field_richness_bin"]
    richness_edges = data["richness_edges"]
    nr, nz = len(richness_edges) - 1, len(data["cluster_redshift_edges"]) - 1
    nl = data["lens_nz"].shape[1] - 1
    ns = data["source_nz"].shape[1] - 1

    # Use the DES cluster notebook's richness palette and panel sizes.
    common = dict(cmap="viridis", show=None, datalabel=r"Forecast $\pm 1\sigma$",
                  bintextsize=18, yaxislabelsize=18, xaxislabelsize=18,
                  yaxisticklabelsize=13)
    sigma = np.sqrt(np.diag(data["covariance"]))
    rows = probe == "N"
    field = bins[rows, 0]
    idx = richness[field], redshift[field]
    counts = np.zeros((nr, nz))
    counts[idx] = signal[rows]
    # These points are forecasts at the model mean, with marginal 1-sigma
    # uncertainties from the full joint covariance, including count SSC.
    error = np.zeros_like(counts)
    error[idx] = sigma[rows]
    kept = np.full_like(counts, np.nan)
    kept[idx] = np.where(mask[rows], signal[rows], np.nan)
    fig, _ = pdc.plot_N_cluster(
        [counts], richness_edges=richness_edges, data=(kept, error),
        legend=["Model"], linewidth=[2.0], figsize=(16, 4.5),
        xaxisticklabelsize=13, **common,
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
            if not np.array_equal(redshift[i], redshift[j]):
                raise ValueError("w_cc panels require both clusters in the same redshift bin")
            idx = (angle_index[rows], richness[i], richness[j], redshift[i])
        values = np.zeros((len(theta),) + shape)
        kept = np.full_like(values, np.nan)
        errors = np.full_like(values, np.nan)
        values[idx] = signal[rows]
        kept[idx] = np.where(mask[rows], signal[rows], np.nan)
        errors[idx] = sigma[rows]
        return [(theta, values)], (theta, kept, errors)

    options = dict(common, xaxisticklabelsize=17, linewidth=[1.5], rescale=1, ydecades=4)
    labels = [rf"$\lambda \in [{lo:g}, {hi:g})$"
              for lo, hi in zip(richness_edges[:-1], richness_edges[1:])]
    rows = probe == "w_cc"
    # Include all represented richness pairs, including cross-richness.
    pairs = np.unique(richness[bins[rows]], axis=0).tolist()
    curves, points = block("w_cc", (nr, nr, nz), cluster_pair=True)
    fig, _ = pdc.plot_wcc_tomo(curves, pairs=pairs, data=points, figsize=(18, 5.5), **options)
    yield "w_cc", fig

    curves, points = block("w_cg", (nr, nz, nl))
    fig, _ = pdc.plot_wcg_tomo(curves, data=points, richnesslabel=labels,
                              figsize=(18, 5.5), **options)
    yield "w_cg", fig

    curves, points = block("Y_cs", (nr, nz, ns))
    # Sigma in the notebook plotter denotes localized shear (Y gamma_t).
    # It drops the outermost angular row, a constructed zero of Y.
    fig, _ = pdc.plot_sigma_cluster_tomo(
        curves, data=points, richnesslabel=labels, figsize=(18, 12),
        ylabel=r"$\alpha\,|Y_{cs}(\theta)|$", **options,
    )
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
    # Match the notebooks within this context. Matplotlib's mathtext
    # keeps the standalone examples independent of a LaTeX installation.
    style = {"font.family": "STIXGeneral", "mathtext.fontset": "stix",
             "axes.linewidth": 1.0, "axes.grid": True, "grid.linewidth": 0.0,
             "grid.alpha": 0.18, "grid.color": "lightgray", "legend.labelspacing": 0.77,
             "savefig.bbox": "tight", "savefig.facecolor": "white"}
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
