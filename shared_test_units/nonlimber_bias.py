"""Compare FKEM and SVD using independently varying quadratic galaxy biases.

FKEM integrates the low-multipole radial projection directly. SVD represents
that projection using a finite-rank approximation. The comparison changes
the projection method at the same cosmology and galaxy-bias values, then
measures each theory-vector difference with one survey precision matrix.

A project binds its resolved likelihood, sampled bias coordinates and
native vector layout. The steps, fisher, points and contours stages validate
local derivatives, form the full Fisher matrix and prepare 25 broad and 25
focused draws with bounded marginal contours. Compare saves every predicted
mean and its common survey precision before checking the distances. Agreement
between the two engines is a relative numerical test.

A project that publishes the study (BiasStudy.main with published=FOLDER)
refreshes the 25 + 25 points and the comparison without a copy step:
  --bias-study points --output NEW --seed-published
      fill the new folder NEW with the published Fisher inputs (every file
      but the points, the comparison and the radial records), then draw;
  --bias-study compare --output NEW [--mpi]
      compare the engines at the new points, at the study cap and at
      every cap of BiasStudy.compare_caps (or of --compare-cap);
  --bias-study redraw-comparison --output NEW --install
      draw the figures (one per cap), then copy bias_points.npz,
      bias_comparison.{json,npz,pdf,png} and the figures of the other
      caps (bias_comparison_cap<cap>.{pdf,png}) into the published
      folder, and write its receipt (receipt.json:
      BiasStudy.receipt_parts);
  --bias-study check-receipt --output PUBLISHED
      no model: print "bias receipt: match" when every part of the
      published receipt equals today's, else "bias receipt: repeat" with
      the parts that differ (a test driver reruns the study only then).

How to read this file
---------------------
Start with BiasStudy.main to see which calculation a command requests.
step_stage compares two derivative step sizes and checks continuity at
zero quadratic bias. fisher_stage and point_stage then construct the joint
forecast and its focused and broad points. Follow prediction into
compare_stage to see FKEM and SVD evaluated at the same parameter values.
The receipt records the inputs behind each comparison so a later run can
tell whether it needs to repeat the work.
"""

import argparse
import ast
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior
from cobaya.yaml import yaml_dump

from shared_test_units.common import (
    check_focused_groups, draw_focused_rows, require_timing_threads)
from shared_test_units.plot_style import set_figure_style
from shared_test_units.fisher import compute_matter_emulator_fisher
from shared_test_units.freeze import configure_nmodels_threads
from shared_test_units.projection_suites import _check_native_threads
from shared_test_units.suites import nmodels_current_info


# Records of one set of points: written by points, compare and radial;
# everything else of a published study folder is an input of the points.
STUDY_POINT_RECORDS = (
    "bias_points.npz",
    "bias_comparison.json",
    "bias_comparison.npz",
    "bias_comparison.pdf",
    "bias_comparison.png",
    "radial_comparison.json",
    "radial_comparison.npz",
)
# The records --install publishes (the radial stage is optional and keeps
# its own published records until it is rerun).
STUDY_INSTALLED = STUDY_POINT_RECORDS[:5]
# The inputs of the points, published with them so the published folder
# always holds the inputs its points were drawn from: the Fisher of the
# point draw and its configuration (fisher), the step checks (steps), the
# configurations of the compared engines (written by every stage), the
# contours (contours) and the optional clustering windows (windows). A
# run seeded from the published folder (--seed-published) holds the
# published copies, so its install writes the same bytes back; a run that
# computed them installs its own. Each is installed when the run holds it.
STUDY_INPUTS = (
    "fisher.npz",
    "fisher_config.yaml",
    "fkem_config.yaml",
    "svd5_config.yaml",
    "svd16_config.yaml",
    "quadratic_stencils.json",
    "quadratic_stencils.npz",
    "bias_contours.json",
    "sampling_checks.txt",
    "sampling_convergence.txt",
    "sampling_definition.txt",
    "clustering_windows.npz",
    "clustering_windows.png",
)
# The figure of each compared cap other than the study cap: written by
# compare, published by --install (cap_figures lists them).
CAP_FIGURE_PREFIX = "bias_comparison_cap"
# The receipt of the published study, next to its records.
RECEIPT_NAME = "receipt.json"
# The configurations the study evaluates: the Fisher of the point draw,
# then the FKEM reference and the two SVD ranks of the comparison.
RECEIPT_MODES = ("fisher", "fkem", "svd5", "svd16")
# The published records the next run starts from (the Fisher inputs of
# the point draw) or that the receipt certifies (the points and the
# comparison).
RECEIPT_RECORDS = (
    "fisher.npz",
    "fisher_config.yaml",
    "bias_points.npz",
    "bias_comparison.npz",
)
BOUNDED_BIAS_METHOD = "prior_bounded_joint_fisher_sobol"
# The early-exit tolerances of every study configuration: 0 turns both
# early exits off, so a distance measures the engines and not the
# multipole where a spectrum switches to Limber.
STUDY_TOLERANCES = {
    "nonlimber_tolerance_gg": 0.,
    "nonlimber_tolerance_gs": 0.,
}
# The SVD configurations a study can evaluate, by name, with the rank of
# the low-rank decomposition (nonlimber_lowrank_rank); the comprehension
# builds {"svd1": 1, "svd2": 2, ..., "svd16": 16}.
SVD_RANKS = {f"svd{rank}": rank for rank in (1, 2, 3, 5, 8, 12, 16)}
# The engines the compare stage evaluates at every cap, in order: FKEM,
# then SVD at the rank of the likelihood yamls (5) and at the largest
# rank they accept (16).
COMPARE_MODES = ("fkem", "svd5", "svd16")
# CosmoLike accuracyboost of the Fisher configuration of the point draw;
# the project sets its integration_accuracy (BiasStudy.fisher_integration).
FISHER_ACCURACYBOOST = 2.
# The radial stage evaluates these engines at the example's radial boost,
# then at RADIAL_FACTOR times that boost.
RADIAL_MODES = ("fkem", "svd16")
RADIAL_FACTOR = 2


def quadratic_bias_center(linear):
    """Use the same multiplication order for the fiducial on macOS and Linux."""
    square = linear * linear
    cube = square * linear
    return .412 - 2.143 * linear + .929 * square + .008 * cube


def _bounded_bias_source_sha256():
    """Hash the complete source files used to construct bounded point banks.

    This digest is the SHA-256 fingerprint of the exact source-file bytes,
    including comments and docstrings. A saved bounded bank with another
    fingerprint must be drawn again before use.

    Returns:
      hexadecimal SHA-256 digest of this file, fisher.py and common.py.
    """
    digest = hashlib.sha256()
    for path in (
        Path(__file__),
        Path(__file__).with_name("fisher.py"),
        Path(__file__).with_name("common.py"),
    ):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _check_bounded_points(table, output, names, center):
    """Verify a new point bank using only its small metric and source records.

    The bank's provenance fields record the draw method, its Fisher input,
    the covariance used for distances and the source files that drew it.
    Legacy banks have no method field and retain their original Fisher checks.
    A partially marked bank is invalid rather than treated as a legacy bank.
    """

    # The marker fields distinguish bounded draws from older point banks.
    fields = {
        "bounded_method", "bounded_covariance", "bounded_covariance_sha256",
        "bounded_source_sha256",
    }
    present = fields.intersection(table.files)
    if not present:
        return False
    if present != fields:
        raise ValueError(
            f"Incomplete bounded-bias provenance: {sorted(present)}; redraw points.",
        )

    # Match the draw method and Fisher archive before trusting stored points.
    if table["bounded_method"].item() != BOUNDED_BIAS_METHOD:
        raise ValueError("The bounded-bias method changed; redraw points.")
    fisher_digest = hashlib.sha256((output / "fisher.npz").read_bytes()).hexdigest()
    if table["fisher_sha256"].item() != fisher_digest:
        raise ValueError(
            "The Fisher archive differs from the bounded point bank; redraw points.",
        )

    # The source digest detects changed draw logic with unchanged file names.
    if table["bounded_source_sha256"].item() != _bounded_bias_source_sha256():
        raise ValueError("The bounded point-draw source changed; redraw points.")

    # Validate the covariance bytes and geometry before measuring point distances.
    covariance = table["bounded_covariance"]
    if (covariance.shape != (len(names), len(names))
            or covariance.dtype != np.float64 or not np.isfinite(covariance).all()):
        raise ValueError("The bounded covariance has invalid shape or values; redraw points.")
    digest = hashlib.sha256(covariance.tobytes()).hexdigest()
    if table["bounded_covariance_sha256"].item() != digest:
        raise ValueError("The bounded covariance hash differs; redraw points.")
    np.testing.assert_allclose(covariance, covariance.T, rtol=1.e-10, atol=1.e-12)
    np.linalg.cholesky(covariance)

    # Point names fix the coordinate order used by the covariance matrix.
    if table["names"].tolist() != names:
        raise ValueError("The point bank names differ from the Fisher names; redraw points.")

    # Recompute Mahalanobis distances from stored points to verify their provenance.
    difference = table["values"] - center
    solved = np.linalg.solve(covariance, difference.T).T
    distances = np.einsum("ij,ij->i", solved, difference)
    np.testing.assert_allclose(table["mahalanobis2"], distances, rtol=1.e-9, atol=1.e-8)
    return True


def _bounded_sample_covariance(record, names, lower, upper):
    """Reconstruct the weighted covariance only when contours use the cloud."""
    # Bounds and convergence flags are checked before weights define the covariance used
    # for contour sampling.
    if record["names"].tolist() != names:
        raise ValueError("Bounded sample names differ from the Fisher names; resample.")
    np.testing.assert_array_equal(record["lower"], lower)
    np.testing.assert_array_equal(record["upper"], upper)
    if not bool(record["sampling_valid"]) or not bool(record["coarse_sampling_valid"]):
        raise ValueError("Bounded sampling did not converge; resample before contours.")
    values = record["values"]
    weights = record["weights"]
    if (values.ndim != 2 or values.shape[1] != len(names)
            or weights.shape != (len(values),) or not np.isfinite(values).all()
            or not np.isfinite(weights).all() or weights.sum() <= 0):
        raise ValueError("Bounded sample rows or weights are invalid; resample.")
    normalized = weights / weights.sum()
    mean = normalized @ values
    delta = values - mean
    return delta.T @ (normalized[:, None] * delta)


def _receipt_differences(saved, today):
    """Require the current bounded method even for a newly made legacy receipt."""
    differing = []
    for name in sorted(set(saved) | set(today)):
        if saved.get(name) != today.get(name):
            differing.append(name)
    if (today["point_metric"] != BOUNDED_BIAS_METHOD
            and "point_metric" not in differing):
        differing.append("point_metric")
    return differing


def cap_figures(folder):
    """Return the names of the per-cap comparison figures in a folder.

    Arguments:
      folder = a study folder (a run or the published one).

    Returns:
      sorted list of the file names bias_comparison_cap<cap>.pdf and
      .png that exist in folder.
    """
    names = []
    for path in sorted(folder.iterdir()):
        if (path.is_file() and path.name.startswith(CAP_FIGURE_PREFIX)
                and path.suffix in (".pdf", ".png")):
            names.append(path.name)
    return names


def _check_seed_settings(
    saved,  # Fisher configuration saved by the published study
    current,  # resolved settings of this run, in the same YAML layout
):
    """Compare before writing anything to the run's study directory."""
    previous = saved.read_text()
    if current == previous:
        return

    # The old LSST Y1 and Roman Real likelihoods always supplied P_cb.
    # Recognize that exact configuration only with the switch set to
    # false. Every other line, including the Fisher resolution, must match.
    from cobaya.yaml import yaml_load

    resolved = yaml_load(current)
    settings, = resolved["model"]["likelihood"].values()
    if settings.get("skip_unused_cb_power") is False:
        del settings["skip_unused_cb_power"]
        if yaml_dump(resolved) == previous:
            return
    raise ValueError(
        f"{saved} uses different Fisher settings. Start a new run with --with-fisher."
    )


def seed_study(
    output,  # new folder of the run
    published,  # published study folder
    fisher_settings=None,  # resolved Fisher YAML, including current defaults
):
    """Fill a new run folder with the published inputs of the points stage.

    Raises:
      FileExistsError when output exists and is not empty.
    """
    if fisher_settings is not None:
        _check_seed_settings(
            saved=published / "fisher_config.yaml",
            current=fisher_settings,
        )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"{output} is not empty. To repeat this step of a run, delete the folder. "
            "To keep it, choose a new --output folder.")
    output.mkdir(parents=True, exist_ok=True)
    # the per-cap figures are records of the points, like STUDY_POINT_RECORDS
    skipped = set(STUDY_POINT_RECORDS) | set(cap_figures(published))
    skipped.add("bounded_samples.npz")
    for path in sorted(published.iterdir()):
        # The Fisher belongs to the saved draw. Each projection engine
        # writes its own configuration from the current run's settings.
        if path.name.endswith("_config.yaml"):
            if "fisher_config.yaml" != path.name:
                continue
            if fisher_settings is not None:
                (output / path.name).write_text(fisher_settings)
                continue
        if path.is_file() and path.name not in skipped:
            shutil.copyfile(path, output / path.name)
    print(f"Seeded {output} from {published}", flush=True)


def install_study(
    output,  # completed run folder
    published,  # published study folder
):
    """Copy the new points, their inputs and the comparison into the published folder.

    The inputs (STUDY_INPUTS) the run holds are copied too, so the
    published points never sit next to the inputs of another draw.

    Raises:
      FileNotFoundError when a record is missing (the compare stage did
      not finish).
    """
    for name in STUDY_INSTALLED:
        if not (output / name).is_file():
            raise FileNotFoundError(f"{output} lacks {name}; finish compare first.")
    # a figure of a cap that the comparison does not include leaves the
    # published folder, so every published figure belongs to the archive
    for name in cap_figures(published):
        if not (output / name).is_file():
            (published / name).unlink()
            print(f"Removed {published / name} (cap not compared)", flush=True)
    inputs = [name for name in STUDY_INPUTS if (output / name).is_file()]
    for name in inputs + list(STUDY_INSTALLED) + cap_figures(output):
        shutil.copyfile(output / name, published / name)
        print(f"Installed {published / name}", flush=True)


def describe(
    info,  # resolved Cobaya model with the study controls
    center,  # named fiducial cosmology and nuisance coordinates
):
    """Serialize the resolved physics and numerical controls for each stage.

    Return YAML with the expanded model and ordered fiducial coordinates.
    """
    from cobaya.input import update_info

    # Cobaya resolves the sampled coordinates here without constructing CAMB.
    prior = Prior(Parameterization(info["params"]), info_prior=info["prior"])
    values = np.array([center[n] for n in prior.params])
    if set(center) != set(prior.params) or not np.isfinite(prior.logps(x=values)).all():
        raise ValueError("The complete fiducial is outside the run's prior.")
    update_info(info)
    return yaml_dump({"center": center, "model": info})


def check_focused_agreement(
    distances,  # full-vector squared distances for one pair of projections
    groups,  # prior or focused label of each saved row
    limit,  # strict upper bound for focused squared distances
):
    """Require every focused prediction to pass, retaining broad-tail diagnostics."""
    focused = distances["focused" == np.asarray(groups)]
    if 25 != focused.size or not np.all(focused < limit):
        raise ValueError(
            "Expected 25 focused FKEM–SVD distances strictly below the limit.",
        )


def _print_bias_comparison(
    pairs,  # two engine names and the start of the affected block
    scores,  # one array of 25 broad and 25 focused distances per pair
    limit,  # only the focused draws decide whether the check passes
):
    """Summarize the measured distances without printing the JSON record."""
    # Focused points carry the pass limit; broad points expose outliers without
    # selecting the projection method.
    values = np.asarray(scores)
    focused = values[:, 25:]
    failures = np.argwhere(focused >= limit)
    print(f"      Focused comparisons (Δχ² < {limit:g}): {focused.size} checked, "
          f"{focused.size - len(failures)} passed, {len(failures)} failed")
    for row, column in failures:
        left, right, _ = pairs[row]
        print(f"      FAIL  {left} vs {right}, focused point {column + 25}: "
              f"Δχ² = {focused[row, column]:.4g}")
    for sample, group in (("Focused", focused), ("Broad", values[:, :25])):
        row, column = np.unravel_index(group.argmax(), group.shape)
        left, right, _ = pairs[row]
        comparison = f"{left} vs {right}".replace("_cap", " ℓ_max=")
        print(f"      {sample} maximum Δχ² = {group[row, column]:.3g} "
              f"({comparison}, point {column + (25 if sample == 'Focused' else 0)})")
    print("      Broad points are diagnostic only.", flush=True)


def _print_radial_comparison(
    indices,  # original point indices, broad first and focused second
    scores,  # pairs of squared distances in the same point order
    base,  # original radial boost
    high,  # doubled radial boost
):
    """Report the two worst FKEM versus SVD draws at both resolutions."""
    broad = f"Broad {indices[0]}"
    focused = f"Focused {indices[1]}"
    print(f"      {'Comparison (Δχ²)':<31}{broad:>13}{focused:>13}")
    for boost in (base, high):
        label = f"FKEM vs SVD16 at ×{boost:g}"
        values = scores[f"fkem_radial{boost}__svd16_radial{boost}"]
        print(f"      {label:<31}{values[0]:>13.3g}{values[1]:>13.3g}")
    for mode in ("fkem", "svd16"):
        label = f"{mode.upper()} at ×{base:g} vs ×{high:g}"
        values = scores[f"{mode}_radial{base}__{mode}_radial{high}"]
        print(f"      {label:<31}{values[0]:>13.3g}{values[1]:>13.3g}")


def projection_distances(
    full,  # 50 complete survey means per engine and cap
    sizes,  # shear, galaxy-shear, clustering and optional CMB-lensing block lengths
    precision,  # shared masked inverse covariance of the full survey
    compare_caps=(),  # the other compared caps, each a suffix _cap<cap>
):
    """Score matched engine and cap pairs; verify every unaffected survey bin.

    Each distance uses the full survey precision. Changing the clustering engine
    leaves both shear and galaxy-shear fixed. Raising the shared non-Limber cap
    can change galaxy-shear as well as clustering. For each cap of
    compare_caps the pairs are the three engine pairs at that cap, then
    each engine at that cap against the same engine at the study cap.
    """
    if len(sizes) not in (3, 6) or sum(sizes) != full["fkem"].shape[1]:
        raise ValueError(f"Unexpected two-point layout: {sizes}")
    for mode, values in full.items():
        if values.shape[0] != 50:
            raise ValueError(
                f"{mode} has {values.shape[0]} joint points. Regenerate the 25 focused "
                "and 25 broad points before comparing projections."
            )
    clustering_offset = sum(sizes[:2])
    clustering_end = clustering_offset + sizes[2]
    records = {}
    scores = []
    engine_pairs = [("fkem", "svd16"), ("fkem", "svd5"), ("svd5", "svd16")]
    pairs = [(a, b, clustering_offset) for a, b in engine_pairs]
    for compare_cap in compare_caps:
        suffix = f"_cap{compare_cap}"
        pairs.extend((a+suffix, b+suffix, clustering_offset) for a, b in engine_pairs)
        # The FKEM cap also controls galaxy-shear. Shear itself is invariant.
        pairs.extend((mode, mode+suffix, sizes[0]) for mode in ("fkem", "svd5", "svd16"))
    for a, b, unchanged in pairs:
        delta = full[a] - full[b]
        np.testing.assert_array_equal(delta[:, :unchanged], 0.)
        if len(sizes) == 6:
            np.testing.assert_array_equal(delta[:, clustering_end:], 0.)
        distance = np.einsum(
            "ij,ij->i",
            delta @ precision,
            delta,
        )
        if not np.isfinite(distance).all() or 0 > min(distance):
            raise ValueError("The survey prediction distance is invalid.")
        scores.append(distance)
        records[a+"_"+b] = {
            "broad_max": float(max(distance[:25])),
            "focused_max": float(max(distance[25:])),
            "broad_below_0p2": int(sum(.2 > distance[:25])),
            "focused_below_0p2": int(sum(.2 > distance[25:])),
        }
    return pairs, scores, records


def paired_bias_distances(
    free_residual,  # FKEM minus SVD at the full input coordinates
    zero_residual,  # FKEM minus SVD after setting only b_2 to zero
    precision,  # common masked inverse covariance
):
    """Separate the change of the engine residual and its covariance cross term."""
    change = free_residual - zero_residual
    zero_weighted = zero_residual @ precision
    free = np.einsum("ij,ij->i", free_residual @ precision, free_residual)
    zero = np.einsum("ij,ij->i", zero_weighted, zero_residual)
    increment = np.einsum("ij,ij->i", change @ precision, change)
    cross = 2. * np.einsum("ij,ij->i", zero_weighted, change)
    # Scale the roundoff tolerance by all terms, including cancellation.
    remainder = abs(free - zero - increment - cross)
    scale = abs(free) + abs(zero) + abs(increment) + abs(cross)
    if not np.all(remainder <= 1.e-12 * scale + 1.e-15):
        raise ValueError("The paired covariance decomposition did not close.")
    return np.array([free, zero, increment, cross])


def plot_ranks(output):
    """Draw maximum differences at fixed cap from the saved fifty-point scan."""

    # The style context below restores figure settings after this plot is drawn.
    import matplotlib
    import matplotlib.pyplot as plt

    # Load rank arrays before opening the plotting context.
    with np.load(output / "bias_ranks.npz") as saved:
        ranks = saved["ranks"]
        groups = saved["groups"]
        cap = int(saved["cap"])
        scores = [saved["against_rank16"], saved["against_fkem"]]

    # Figure settings belong only to this rank plot.
    with matplotlib.rc_context():
        set_figure_style()
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6), layout="constrained")
        for ax, values, reference in zip(axes, scores, ("SVD rank 16", "FKEM"), strict=True):
            for group, marker, name in (("prior","o","Broad prior"), ("focused","D","Fisher-focused")):
                ax.plot(ranks, values[:, groups == group].max(axis=1), marker=marker, label=name)
            ax.axhline(.2, color=".35", linestyle="--")
            ax.set_yscale("symlog", linthresh=1.e-6)
            ax.set_ylim(bottom=0.)
            ax.set_xticks(ranks)
            ax.set_xlabel("SVD rank")
            ax.set_ylabel(r"Maximum $\Delta\chi^2$ among 25 points")
            ax.set_title(f"Relative to {reference}")

        # Save both raster and vector formats from the same completed figure.
        axes[0].legend()
        fig.suptitle(rf"Clustering projection at $\ell_{{\max}}={cap}$")
        fig.savefig(output / "bias_ranks.png", dpi=180)
        fig.savefig(output / "bias_ranks.pdf")
        plt.close(fig)


def native_projection_controls(ci):
    """Read the actual FKEM cap, SVD cap, SVD switch and rank from the library."""
    # All four controls have integer readers in structs.c. This keeps the
    # check independent of the positions of the fields inside Ntab.
    import ctypes

    library = ctypes.CDLL(ci.__file__)
    return (
        library.get_lmax_nonlimber(),
        library.get_lowrank_DD_GG_lmax(),
        library.get_use_lowrank_DD_GG(),
        library.get_lowrank_DD_GG_nrank(),
    )


def plot_windows(output):
    """Show the middle-bin UV fraction of FKEM (top) and rank-16 SVD (bottom).

    The displayed lens bin is display_lens_bin_index of the saved arrays;
    arrays saved without it show the middle lens bin.
    """
    import matplotlib
    import matplotlib.pyplot as plt

    with matplotlib.rc_context(), np.load(output / "clustering_windows.npz") as tables:
        set_figure_style()
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(12., 8.),
            sharex=True,
            layout="constrained",
        )
        theta = tables["theta_arcmin"]
        angles = [int(np.argmin(abs(np.log(theta/t)))) for t in (
            5.,
            30.,
            100.,
        )]
        for row in range(2):
            for col, observable in enumerate(("Cl", "w")):
                ax = axes[row, col]
                fractions = []
                for mode in ("fkem", "svd16"):
                    # the middle lens bin when the arrays do not name one
                    lens_bin = tables[mode+"_"+observable+"_ir"].shape[1] // 2
                    if "display_lens_bin_index" in tables.files:
                        lens_bin = int(tables["display_lens_bin_index"])
                    ir = abs(tables[mode+"_"+observable+"_ir"][:, lens_bin, :])
                    uv = abs(tables[mode+"_"+observable+"_uv"][:, lens_bin, :])
                    fractions.append(np.divide(
                        uv, ir+uv, out=np.full_like(uv, np.nan), where=0 < ir+uv,
                    ))
                # row 0: FKEM; row 1: rank-16 SVD
                values = fractions[row]
                indices = [
                    0,
                    1,
                    2,
                ] if 0 == col else angles
                for (
                    index,
                    color,
                    line,
                ) in zip(
                    indices,
                    (
                        "#0072B2",
                        "#E69F00",
                        "#CC79A7",
                    ),
                    (
                        "-",
                        "--",
                        ":",
                    ),
                    strict=True,
                ):
                    label = (rf"$\ell={tables['ells'][index]:.0f}$" if 0 == col
                             else rf"$\theta={theta[index]:.1f}^\prime$")
                    ax.semilogx(
                        tables["kcut_h_Mpc"],
                        values[:, index],
                        color=color,
                        linestyle=line,
                        linewidth=2.5,
                        label=label,
                    )
                ax.tick_params(labelsize=19)
                if 0 == row:
                    ax.set_title(
                        ("Clustering power", "Angular correlation")[col],
                        fontsize=22,
                    )
                    ax.legend(
                        loc="upper center",
                        bbox_to_anchor=(.5,1.30),
                        ncol=3,
                        frameon=False,
                        fontsize=18,
                    )
                ax.set_ylim(-.03, 1.03)
                if 0 == col:
                    ax.set_ylabel(
                        "FKEM UV fraction" if row == 0 else
                        "SVD UV fraction", fontsize=22,
                    )
                if 1 == row:
                    ax.set_xlabel(r"$k_{\rm cut}(z=0)\ [h\,{\rm Mpc}^{-1}]$", fontsize=24)
        fig.savefig(output / "clustering_windows.png", dpi=180)
        fig.savefig(output / "clustering_windows.pdf")
        plt.close(fig)


@dataclass(frozen=True)
class BiasStudy:
    """Hold the survey choices for a matched-cap, free-bias comparison.

    ``cap`` is the maximum multipole treated by the non-Limber projection;
    FKEM and SVD use the same cap. ``bias_names`` lists the quadratic galaxy
    biases varied independently in each saved point, and ``dimension`` counts
    every sampled coordinate, including cosmology and other nuisances.
    """

    likelihood: str
    linear_names: tuple
    bias_names: tuple
    dimension: int
    amplitude: float
    cap: int
    radial: int
    fisher_integration: int
    sizes_getter: str
    fisher_camb: dict | None = None
    survey_name: str = ""
    sampled_cpl: bool = False
    ia_model: int = 0
    center_adjustments: dict | None = None
    benchmark_subdir: str = "3x2pt"
    bias_model: tuple = (0, 0, 0, 1, 0, 0)
    # The caps compare and preflight evaluate in addition to cap when no
    # --compare-cap is given: each is a matched FKEM/SVD cap at the same
    # points. They enter the receipt (grid), so a changed tuple reruns the
    # study.
    compare_caps: tuple = ()

    def receipt_parts(
        self,
        u,  # project test configuration
        published,  # folder of the published study
    ):
        """Return the digest of every part the published study is computed from.

        No model is built. The parts:
          store_identity     = the source files of the computation and the
                               model physics of the FKEM configuration
                               (params, prior, theory options);
          numerical_settings = the resolved configuration (describe()) of
                               every mode of RECEIPT_MODES;
          published_records  = the bytes of each file of RECEIPT_RECORDS
                               in the published folder;
          grid               = the study definition (this dataclass) and
                               RECEIPT_MODES.
          point_metric       = the bounded method or legacy raw Fisher label.

        Arguments:
          u         = the project's cocoa_test_utils module.
          published = the published study folder.

        Returns:
          dict {part name: SHA-256 digest}, with point_metric as a method label.

        Raises:
          FileNotFoundError when a file of RECEIPT_RECORDS is missing.
        """
        # The receipt fingerprints physics inputs, published records, and the point
        # metric together.
        from dataclasses import asdict
        from shared_test_units import reference_store
        from shared_test_units.common import computation_sources_digest

        tests = Path(u.TESTS_DIR).resolve()
        cocoa_root = tests.parents[2]
        configurations = {}
        physics = None
        for mode in RECEIPT_MODES:
            info, center, _ = self.configuration(u, mode)
            text = describe(info, center)
            configurations[mode] = hashlib.sha256(text.encode()).hexdigest()
            if "fkem" == mode:
                physics = reference_store.physics_digest(info=info, cocoa_root=cocoa_root)
        records = {}
        for name in RECEIPT_RECORDS:
            records[name] = hashlib.sha256((Path(published) / name).read_bytes()).hexdigest()
        # The installed Fisher and point archives contribute their actual saved metadata
        # to the receipt.
        with np.load(Path(published) / "fisher.npz") as fisher_record:
            fisher_names = fisher_record["names"].tolist()
            fisher_center = fisher_record["center"]
        with np.load(Path(published) / "bias_points.npz") as points:
            bounded = _check_bounded_points(
                table=points,
                output=Path(published),
                names=fisher_names,
                center=fisher_center,
            )
        identity = {
            "computation_sources_sha256": computation_sources_digest(
                cocoa_root=cocoa_root,
                project=tests.parent.name,
            ),
            "physics_sha256": physics,
        }
        grid = {"study": asdict(self), "modes": list(RECEIPT_MODES)}
        return {
            "store_identity": reference_store.canonical_digest(value=identity),
            "numerical_settings": reference_store.canonical_digest(value=configurations),
            "published_records": reference_store.canonical_digest(value=records),
            "grid": reference_store.canonical_digest(value=grid),
            "point_metric": BOUNDED_BIAS_METHOD if bounded else "legacy_raw_fisher",
        }

    def windows_stage(
        self,
        u,  # project test configuration and model constructor
        ci,  # loaded project native interface for this process
        output,  # directory holding this study's models, predictions and plots
        samples,  # number of logarithmically spaced wavenumber cuts
        comm=None,  # MPI communicator, or None for one process
    ):
        """Split both clustering observables at k_cut/D(z); save every lens bin.

        A negative cut gives the full result. Each positive cut splits that same
        observable into infrared and ultraviolet contributions. The output axes
        are cutoff, lens bin and either angular bin or multipole.
        """
        from shared_test_units.projection_suites import (
            W_GG_SCALE_CUT_NONLIMBER_RTOL,
            W_GG_SCALE_CUT_PARTITION_RTOL,
        )

        rank = 0 if comm is None else comm.rank
        size = 1 if comm is None else comm.size
        cut = np.geomspace(
            .015,
            4.,
            samples,
        )
        ells = np.array([
            10.,
            100.,
            float(self.cap - 1),
            float(self.cap),
            500.,
        ])
        tables = {
            "kcut_h_Mpc": cut,
            "ells": ells,
            "display_lens_bin_index": len(self.bias_names) // 2,
        }
        for mode in ("fkem", "svd16"):
            (
                info,
                center,
                _,
            ) = self.configuration(u, mode)
            if mode == "fkem":
                tables["point_names"] = np.array(tuple(center))
                tables["point_values"] = np.array(tuple(center.values()), dtype=float)
            else:
                np.testing.assert_array_equal(tables["point_names"], tuple(center))
                np.testing.assert_array_equal(tables["point_values"], tuple(center.values()))
            digest = hashlib.sha256(describe(info, center).encode()).hexdigest()
            tables[mode + "_config_sha256"] = digest
            tables[mode + "_likelihood_settings_json"] = json.dumps(
                {key: info["likelihood"][self.likelihood][key] for key in (
                    "accuracyboost", "integration_accuracy", "lmax_nonlimber",
                    "nonlimber_lowrank_gg", "nonlimber_lowrank_lmax",
                    "nonlimber_lowrank_rank", "nonlimber_accuracyboost",
                    "nonlimber_tolerance_gg", "nonlimber_tolerance_gs",
                    "IA_model", "bias_model",
                )}, sort_keys=True,
            )
            tables[mode + "_camb_settings_json"] = json.dumps(
                info["theory"]["camb"]["extra_args"], sort_keys=True,
            )
            (
                model,
                original,
                _,
            ) = self.model_at_center(
                u=u,
                ci=ci,
                info=info,
                center=center,
            )
            try:
                like = model.likelihood[self.likelihood]
                tables["theta_arcmin"] = np.asarray(ci.get_binning_real_space()).ravel()
                if tables["theta_arcmin"].shape != (like.ntheta,):
                    raise ValueError("Native angular-bin centers have the wrong shape.")
                direct = np.array(ci.w_gg_tomo()).diagonal(axis1=1, axis2=2).T
                for observable in ("w", "Cl"):
                    def window(
                        kcut,  # present-day wavenumber cut in h/Mpc, negative to disable
                        ir,  # 1 for the infrared part, 0 for the ultraviolet part
                    ):
                        """Read all lens-bin autos for one side of the physical wavenumber cut."""
                        if "w" == observable:
                            return np.array(ci.w_gg_kwindow_tomo(kmax=kcut, keep_ir=ir))
                        autos, _ = ci.C_gg_kwindow_tomo_ells(
                            kmax=kcut,
                            keep_ir=ir,
                            ells=ells,
                        )
                        autos = np.array(autos)
                        if autos.shape != (len(self.bias_names), len(ells)):
                            raise ValueError(
                                "Clustering spectra must have one row per lens auto.",
                            )
                        return autos
                    prefix = mode+"_"+observable
                    full = window(-1., 1)
                    if comm is not None:
                        for other in comm.allgather(full):
                            np.testing.assert_array_equal(other, full)
                    if "w" == observable:
                        relative = np.max(abs(direct-full), axis=1) / np.max(abs(direct), axis=1)
                        if not np.all(relative <= W_GG_SCALE_CUT_NONLIMBER_RTOL):
                            raise ValueError(
                                f"The {mode} window-off correlation differs: {relative}",
                            )
                    # A C-library error terminates the interpreter. Preserve completed
                    # nodes for long comparisons and verify their physics before reuse.
                    snapshot = output / (prefix + "_partial.npz")
                    ir, uv = [], []
                    problem = None
                    try:
                        if rank == 0 and snapshot.exists():
                            with np.load(snapshot) as saved:
                                np.testing.assert_array_equal(saved["cut"], cut)
                                np.testing.assert_array_equal(saved["full"], full)
                                if saved["config_sha256"].item() != digest:
                                    raise ValueError(f"Window inputs changed since {snapshot} was saved.")
                                ir = list(saved["ir"])
                                uv = list(saved["uv"])
                            if len(ir) != len(uv) or len(ir) > len(cut):
                                raise ValueError(f"Incomplete window snapshot in {snapshot}.")
                    except Exception as failure:
                        if comm is None:
                            raise
                        problem = f"{snapshot}: {failure}"
                    first = len(ir)
                    if comm is not None:
                        first, problem = comm.bcast((first, problem), root=0)
                    if problem is not None:
                        raise ValueError(problem)
                    for start in range(first, len(cut), size):
                        index = start + rank
                        result = None
                        if index < len(cut):
                            try:
                                result = (index, window(cut[index], 1),
                                          window(cut[index], 0), None)
                            except Exception as failure:
                                result = (index, None, None, str(failure))
                        gathered = [result] if comm is None else comm.gather(result, root=0)
                        problem = None
                        if rank == 0:
                            try:
                                for item in gathered:
                                    if item is None:
                                        continue
                                    index, infrared, ultraviolet, error = item
                                    if error is not None:
                                        raise RuntimeError(f"{prefix} cut {index}: {error}")
                                    if index != len(ir):
                                        raise ValueError(f"Incomplete window batch for {prefix}.")
                                    progress = (
                                        f"{prefix}: {index+1}/{len(cut)}, "
                                        f"kcut={cut[index]:.17g}"
                                    )
                                    print(progress + " IR", flush=True)
                                    ir.append(infrared)
                                    print(progress + " UV", flush=True)
                                    uv.append(ultraviolet)
                                # Save the complete batch once while the other ranks wait.
                                temporary = snapshot.with_suffix(".tmp.npz")
                                np.savez(
                                    temporary,
                                    cut=cut,
                                    full=full,
                                    ir=ir,
                                    uv=uv,
                                    config_sha256=digest,
                                )
                                temporary.replace(snapshot)
                            except Exception as failure:
                                problem = str(failure)
                        if comm is not None:
                            problem = comm.bcast(problem, root=0)
                        if problem is not None:
                            raise RuntimeError(problem)
                    # Every process must leave this observable together,
                    # even when the partition test on rank zero fails.
                    problem = None
                    if 0 == rank:
                        try:
                            ir = np.array(ir)
                            uv = np.array(uv)
                            scale = np.abs(ir) + np.abs(uv)
                            limit = W_GG_SCALE_CUT_PARTITION_RTOL * scale
                            if not np.all(np.abs(ir + uv - full) <= limit):
                                raise ValueError(f"Window partition failed for {prefix}.")
                            tables[prefix+"_full"] = full
                            tables[prefix+"_ir"] = ir
                            tables[prefix+"_uv"] = uv
                        except Exception as failure:
                            problem = str(failure)
                    if comm is not None:
                        problem = comm.bcast(problem, root=0)
                    if problem is not None:
                        raise ValueError(problem)
                np.testing.assert_array_equal(
                    original,
                    self.prediction(
                        model=model,
                        ci=ci,
                        point=center,
                    ),
                )
            finally:
                model.close()
        if rank == 0:
            np.savez_compressed(output / "clustering_windows.npz", **tables)
            plot_windows(output)


    def configuration(
        self,
        u,  # project test configuration and model constructor
        mode,  # FKEM, a declared SVD rank or the refined Fisher configuration
        gs_cap=None,  # optional independent FKEM galaxy-shear cap for an SVD run
    ):
        """Expand the live 3x2pt model, then change only declared study controls.

        Return Cobaya settings, the named fiducial and the per-bin amplitude cuts.
        """
        info, center = nmodels_current_info(u=u, example="example2")
        if self.center_adjustments:
            for name, (source_value, interior_value) in self.center_adjustments.items():
                if center[name] != source_value:
                    raise ValueError(f"Review the source fiducial for {name}.")
                center[name] = interior_value
        likelihood = info["likelihood"][self.likelihood]
        if (
            tuple(likelihood["bias_model"]) != self.bias_model
            or self.ia_model != likelihood["IA_model"]
        ):
            raise ValueError("The source IA or bias model has changed.")
        # The study varies exactly what the source yaml samples: the names
        # with a prior must be the names of its evaluate override, so a
        # dark-energy model (CPL or another w(z)) enters through the yaml
        # alone. sampled_cpl describes the source and is not compared by
        # name; the dimension check below counts the sampled names.
        # Cobaya's own sampled names of the resolved input (the names a
        # model built from info would vary)
        sampled = set(Parameterization(info["params"]).sampled_params())
        if sampled != set(center):
            raise ValueError(
                "The evaluate override of the source must list exactly its "
                f"sampled parameters: missing {sorted(sampled - set(center))}, "
                f"not sampled {sorted(set(center) - sampled)}.",
            )
        svd_ranks = SVD_RANKS
        if mode not in ("fisher", "fkem") and mode not in svd_ranks:
            raise ValueError(f"Unknown projection configuration {mode}.")
        likelihood.update(
            lmax_nonlimber=self.cap if gs_cap is None else gs_cap,
            nonlimber_lowrank_lmax=self.cap,
            nonlimber_tolerance_gg=STUDY_TOLERANCES["nonlimber_tolerance_gg"],
            nonlimber_tolerance_gs=STUDY_TOLERANCES["nonlimber_tolerance_gs"],
            nonlimber_lowrank_gg=int(mode in svd_ranks),
            nonlimber_lowrank_rank=svd_ranks.get(mode, 5),
        )
        if "fisher" == mode:
            likelihood.update(accuracyboost=FISHER_ACCURACYBOOST,
                              integration_accuracy=self.fisher_integration)
            if self.fisher_camb:
                info["theory"]["camb"]["extra_args"].update(self.fisher_camb)
        # Rewrite the one max-over-bins amplitude prior as independent equivalent
        # inequalities. The shared Fisher accepts each declared hard cut in
        # the form (amplitude / A) * (bias / B)**2 <= limit.
        prior = info["prior"]
        if set(prior) != {"emulator_omegabh2_cap", "amplitude_cut"}:
            raise ValueError("Review the live extra priors before using this study.")
        from cobaya.yaml import yaml_load_file

        benchmark = Path(u.TESTS_DIR) / "fisher_reference" / self.benchmark_subdir / "benchmark.yaml"
        split = yaml_load_file(str(benchmark))["prior"]
        cuts = {"emulator_omegabh2_cap": (
            "omegab",
            "H0",
            1.,
            100.,
            .035,
        )}
        ratios = []
        for linear, quadratic in zip(self.linear_names, self.bias_names, strict=True):
            b = center[linear]
            ratio = f"({linear}/{b})**2"
            ratios.append(ratio)
            label = "amplitude_cut_" + linear
            expected = (f"lambda As_1e9, {linear}: "
                        f"0.0 if (As_1e9/{self.amplitude})*{ratio} <= 8 else -np.inf")
            if ast.dump(ast.parse(split[label])) != ast.dump(ast.parse(expected)):
                raise ValueError(f"Review the per-bin amplitude cut for {linear}.")
            cuts[label] = (
                "As_1e9",
                linear,
                self.amplitude,
                b,
                8.,
            )
            # Lazeyras et al. Eq. 5.2 (https://arxiv.org/abs/1511.01096) gives
            # nonzero centers only. Each quadratic bias is sampled independently.
            center[quadratic] = quadratic_bias_center(linear=b)
            spec = info["params"][quadratic]
            if 0. != spec.pop("value"):
                raise ValueError(f"Changed production fiducial for {quadratic}.")
            spec["prior"] = {"min": -3., "max": 3.}
        if split["emulator_omegabh2_cap"] != prior["emulator_omegabh2_cap"]:
            raise ValueError("The physical baryon-density support changed.")
        linear_names = ", ".join(self.linear_names)
        expected = (f"lambda As_1e9, {linear_names}: 0.0 if "
                    f"(As_1e9/{self.amplitude})*max({', '.join(ratios)}) <= 8 else -np.inf")
        if ast.dump(ast.parse(prior["amplitude_cut"])) != ast.dump(ast.parse(expected)):
            raise ValueError("The source max-over-bins amplitude prior changed.")
        info["prior"] = {name: split[name] for name in cuts}
        if self.dimension != len(center):
            raise ValueError(f"Expected {self.dimension} jointly sampled parameters.")
        if not all(0 < abs(center[n]) < 3 for n in self.bias_names):
            raise ValueError("Quadratic-bias fiducials must be nonzero and inside (-3, 3).")
        return (
            info,
            center,
            cuts,
        )

    def prediction(
        self,
        model,  # active Cobaya model owning the native project state
        ci,  # loaded project native interface for this process
        point,  # one complete named cosmology and nuisance vector
    ):
        """Read the native full-precision mean and confirm its evaluated likelihood.

        Return one survey mean including zero entries for discarded survey entries.
        """
        result = model.logposterior(params_values=point, cached=True)
        vector = np.array(ci.compute_data_vector_masked())
        native = model.likelihood[self.likelihood].compute_logp(datavector=vector)
        if not np.isfinite(result.logpost) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid survey prediction at {point}")
        np.testing.assert_allclose(
            result.loglike,
            native,
            rtol=1.e-12,
            atol=1.e-8,
        )
        return vector

    def model_at_center(
        self,
        u,  # project test configuration and model constructor
        ci,  # loaded project native interface for this process
        info,  # resolved Cobaya model with the study controls
        center,  # named fiducial cosmology and nuisance coordinates
    ):
        """Initialize one native model per process and verify its actual thread maximum.

        Return the open model, native mean and masked survey precision.
        """

        # Construct one uncached model so the native vector reflects current controls.
        model = u.make_model(info)
        model.likelihood[self.likelihood].set_cache_size(0)
        vector = self.prediction(
            model=model,
            ci=ci,
            point=center,
        )

        # Verify thread count and disabled exits before accepting the center prediction.
        _check_native_threads(ci=ci, expected=int(os.environ["OMP_NUM_THREADS"]))
        np.testing.assert_array_equal(ci.get_nonlimber_tolerance(), [0., 0.])

        # Compare native FKEM and SVD controls with the resolved likelihood settings.
        controls = native_projection_controls(ci)
        like = info["likelihood"][self.likelihood]
        expected = (
            like["lmax_nonlimber"],
            like["nonlimber_lowrank_lmax"],
            like["nonlimber_lowrank_gg"],
            like["nonlimber_lowrank_rank"],
        )
        if controls != expected:
            raise ValueError(f"Compiled FKEM/SVD controls {controls} differ from {expected}.")

        # Print the verified controls alongside the vector and precision returned below.
        print(
            f"Native FKEM/SVD caps, SVD switch and rank: {controls}; "
            f"OpenMP maximum {os.environ['OMP_NUM_THREADS']}; BLAS 1",
            flush=True,
        )
        return (
            model,
            vector,
            np.array(ci.get_inv_cov_masked()),
        )

    def fisher_stage(
        self,
        u,  # project test configuration and model constructor
        ci,  # loaded project native interface for this process
        output,  # directory holding this study's models, predictions and plots
        comm,  # MPI communicator, or None for a single process
    ):
        """Verify the saved bias step checks, then build the local full-dimensional Fisher.

        The step record must match the resolved high-accuracy configuration.
        The shared five-point derivative code adds the stated Gaussian prior precision.
        """

        # The Fisher model must use the resolved high-accuracy configuration.
        (
            info,
            center,
            cuts,
        ) = self.configuration(u, "fisher")

        # The saved stencil check must describe that exact configuration.
        checks = json.loads((output / "quadratic_stencils.json").read_text())
        model_hash = hashlib.sha256(describe(info, center).encode()).hexdigest()
        if checks.get("config_sha256") != model_hash:
            raise ValueError("The quadratic-bias step check used a different configuration.")

        # Reject unstable quadratic-bias derivatives before computing the full Fisher
        # matrix.
        if not all(.01 > checks[n]["relative_derivative_difference"] for n in self.bias_names):
            raise ValueError(
                "A quadratic-bias derivative changed by at least 1% from h to 2h.",
            )

        # The center prediction supplies the precision matrix for all derivatives.
        (
            model,
            _,
            metric,
        ) = self.model_at_center(
            u=u,
            ci=ci,
            info=info,
            center=center,
        )

        # Keep the model open while the shared derivative routine evaluates its points.
        with model:
            compute_matter_emulator_fisher(
                model=model,
                likelihood=model.likelihood[self.likelihood],
                center=center,
                precision=metric,
                params=info["params"],
                output=output,
                amplitude_bias_cuts=cuts,
                single_step=True,
                sample=False,
                mpi_comm=comm,
            )

    def _step_measure_jobs(
        self,
        u,  # project test configuration and model constructor
        ci,  # loaded project native interface
        rank,  # this process's MPI index
        size,  # number of processes sharing jobs
        jobs,  # one derivative job per bias plus the zero-crossing job
        multipliers,  # offsets reused by the h and 2h derivatives
        zero_multipliers,  # offsets on both sides of zero
    ):
        """Measure this process's stencils at one shared Fisher center.

        The model stays open through all assigned offsets. The final center
        evaluation checks that changing a bias did not leave native state behind.

        Arguments:
          u, ci = survey inputs and its loaded native interface.
          rank, size = this process's index and the number of processes.
          jobs = bias names followed by the zero-crossing job.
          multipliers, zero_multipliers = offsets for the derivative and
                                           zero-crossing predictions.

        Returns:
          dict with the local vectors, precision matrix and SHA-256
          fingerprint of the resolved model configuration.
        """
        local = {}
        info, center, _ = self.configuration(u, "fisher")
        model_hash = hashlib.sha256(describe(info, center).encode()).hexdigest()
        model, vector, metric = self.model_at_center(
            u=u,
            ci=ci,
            info=info,
            center=center,
        )
        local["fiducial"] = vector
        local["precision"] = metric
        local["config_sha256"] = model_hash
        with model:
            for job_index in range(rank, len(jobs), size):
                name = jobs[job_index]
                if name is None:
                    # The zero-crossing samples use a fixed small absolute
                    # offset because the continuity stencil is centered at zero.
                    zero = []
                    epsilon = 1.e-5
                    for sign in zero_multipliers:
                        trial = dict(center)
                        trial[self.bias_names[0]] = sign*epsilon
                        zero.append(self.prediction(
                            model=model,
                            ci=ci,
                            point=trial,
                        ))
                    local["zero"] = zero
                else:
                    # The 2.5% relative step follows the nonzero fiducial bias
                    # scale in each lens bin.
                    h = .025 * abs(center[name])
                    shifted = {}
                    for j in multipliers:
                        trial = dict(center)
                        trial[name] += j*h
                        shifted[j] = self.prediction(
                            model=model,
                            ci=ci,
                            point=trial,
                        ) - vector
                    local[name] = (center[name], h, shifted)
            np.testing.assert_array_equal(
                vector,
                self.prediction(model=model, ci=ci, point=center),
            )
        return local

    def _step_summarize(
        self,
        gathered,  # worker errors and measured stencils in rank order
        multipliers,  # six offsets used for both derivative step sizes
    ):
        """Check worker agreement and score derivative and zero responses.

        Every derivative uses the same retained-vector precision matrix.

        Arguments:
          gathered = one (error, measured stencils) pair per process.
          multipliers = the six derivative offsets, in saved array order.

        Returns:
          common vector and precision, summary scores, raw stencil arrays,
          zero-crossing vectors and their absolute offset.

        Raises:
          ValueError for a worker failure, mismatched configurations or a
          derivative unresolved by the survey precision.
        """
        for worker_error, _ in gathered:
            if worker_error is not None:
                raise ValueError(f"Bias step worker failed: {worker_error}")

        # Root checks matching fiducial vectors, precision matrices and
        # configuration fingerprints across workers.
        fiducials = [part["fiducial"] for _, part in gathered if part]
        precisions = [part["precision"] for _, part in gathered if part]
        hashes = [part["config_sha256"] for _, part in gathered if part]
        vector = fiducials[0]
        metric = precisions[0]
        model_hash = hashes[0]
        for other_vector, other_metric, other_hash in zip(
            fiducials, precisions, hashes, strict=True,
        ):
            np.testing.assert_array_equal(vector, other_vector)
            np.testing.assert_array_equal(metric, other_metric)
            if model_hash != other_hash:
                raise ValueError(
                    "Bias step workers used different Fisher configurations."
                )
        checked = {"config_sha256": model_hash}
        raw = {}
        for name in self.bias_names:
            center_value, h, shifted = next(
                part[name] for _, part in gathered if name in part
            )
            derivatives = []

            # The five-point centered formula is evaluated at h and 2h from the
            # same six offsets.
            for j in (1, 2):
                slope = (shifted[-2*j] - 8*shifted[-j] + 8*shifted[j] - shifted[2*j])
                derivatives.append(slope/(12*j*h))
            base, double = derivatives
            change = double-base

            # Normalize the derivative change in the common survey precision
            # metric, so weak and strong responses compare fairly.
            norm = base @ metric @ base
            if not np.isfinite(norm) or 0. >= norm:
                raise ValueError(f"The local {name} response is unresolved.")
            change_fraction = float(np.sqrt((change @ metric @ change) / norm))
            checked[name] = {
                "center": center_value,
                "h": h,
                "relative_derivative_difference": change_fraction,
            }
            raw[name] = np.array([shifted[j] for j in multipliers])
        zero = next(part["zero"] for _, part in gathered if "zero" in part)
        epsilon = 1.e-5

        # The even residual isolates a discontinuity at b2 = 0 from the ordinary
        # odd response.
        jump = .5*(zero[1]+zero[3]) - zero[2]
        checked["zero_switch"] = {
            "name": self.bias_names[0],
            "epsilon": epsilon,
            "even_jump_delta_chi2_at_zero": float(jump @ metric @ jump),
        }
        return vector, metric, checked, raw, zero, epsilon

    def step_stage(
        self,
        u,  # project test configuration and model constructor
        ci,  # loaded project native interface for this process
        output,  # directory holding this study's models, predictions and plots
        comm=None,  # MPI communicator, or None for a single process
    ):
        """Test five-point derivatives at h and 2h; check the zero crossing.

        Save the six centered offsets needed for each pair of five-point derivatives.
        Lens bin 1 crosses b_2 = 0 while the other bins keep nonzero b_2.
        Save the symmetric residual to detect an unphysical switch.

        Arguments:
          u = project test configuration and model constructor.
          ci = loaded project native interface for this process.
          output = folder for the stencil arrays and summary JSON.
          comm = MPI communicator, or None for a single process.

        Returns:
          None; rank zero writes quadratic_stencils.npz and .json.

        Raises:
          The original worker or scoring exception in a serial run;
          ValueError naming a failed process in an MPI run.
        """
        rank = 0 if comm is None else comm.rank
        size = 1 if comm is None else comm.size

        # An extra None job assigns one rank the b2 = 0 continuity check; all named jobs
        # measure derivatives.
        jobs = (*self.bias_names, None)

        # Offsets at h and 2h share six predictions, while the zero test samples both
        # sides and the center.
        multipliers = (-4, -2, -1, 1, 2, 4)
        zero_multipliers = (-2, -1, 0, 1, 2)
        local = {}
        error = None
        local_exception = None

        # An idle rank still joins the collective calls with an empty result.
        if rank < len(jobs):
            try:
                local = self._step_measure_jobs(
                    u=u,
                    ci=ci,
                    rank=rank,
                    size=size,
                    jobs=jobs,
                    multipliers=multipliers,
                    zero_multipliers=zero_multipliers,
                )
            except Exception as exc:
                local_exception = exc
                error = f"rank {rank}: {type(exc).__name__}: {exc}"

        # In a serial run, retain the original exception; under MPI the root reports
        # worker failures to every rank.
        if comm is None and local_exception is not None:
            raise local_exception
        gathered = (
            [(error, local)] if comm is None
            else comm.gather((error, local), root=0)
        )
        root_error = None
        root_exception = None
        if 0 == rank:
            try:
                vector, metric, checked, raw, zero, epsilon = self._step_summarize(
                    gathered=gathered,
                    multipliers=multipliers,
                )
                # Store raw vectors and their offsets alongside summary scores so the
                # stencil can be inspected later.
                np.savez_compressed(
                    output / "quadratic_stencils.npz",
                    shifted_multipliers=multipliers,
                    fiducial=vector,
                    precision=metric,
                    zero_multipliers=zero_multipliers,
                    zero_vectors=zero,
                    **raw,
                )
                (output / "quadratic_stencils.json").write_text(
                    json.dumps(checked, indent=2)+"\n",
                )

                # Report the largest relative derivative change and the squared
                # precision-weighted zero-crossing residual.
                largest = max(checked[name]["relative_derivative_difference"]
                              for name in self.bias_names)
                zero = checked["zero_switch"]
                print(f"      Doubling the step for {len(self.bias_names)} bias derivatives "
                      f"changes them by at most {largest:.3g} in relative norm.")
                print(f"      Δχ² at {zero['name']} = 0 vs the average at "
                      f"±{epsilon:g}: {zero['even_jump_delta_chi2_at_zero']:.3g}", flush=True)
            except Exception as exc:
                root_exception = exc
                root_error = f"rank 0: {type(exc).__name__}: {exc}"

        # Broadcast the root failure before returning so no MPI rank proceeds with an
        # uncertified stencil.
        if comm is not None:
            root_error = comm.bcast(root_error, root=0)
            if root_error is not None:
                raise ValueError(f"Bias step comparison failed: {root_error}")
        elif root_exception is not None:
            raise root_exception

    def point_stage(
        self,
        u,  # project test configuration and model constructor
        output,  # directory holding this study's models, predictions and plots
        comm=None,  # distribute the CAMB sigma8 cuts over these ranks
    ):
        """Keep exactly 25 joint prior draws and 25 full-dimensional Fisher draws.

        Rank zero integrates the full Fisher over the prior support, then shares
        its bounded covariance. The focused proposal uses that covariance at
        the original center. Thirteen rows lie inside its joint 68% region and
        twelve between its joint 68% and 95% regions (shared draw_focused_rows).
        Both groups obey the Cobaya priors, including the amplitude-bias cuts.
        """
        (
            info,
            center,
            _,
        ) = self.configuration(u, "fisher")
        definition = describe(info, center)
        if definition != (output / "fisher_config.yaml").read_text():
            raise ValueError(
                "Fisher configuration changed before selecting the model points.",
            )
        prior = Prior(Parameterization(info["params"]), info_prior=info["prior"])
        with np.load(output / "fisher.npz") as saved:
            names = saved["names"].tolist()
            fisher = saved["fisher"]
            mu = saved["center"]
            np.testing.assert_array_equal(mu, [center[n] for n in names])
        if set(names) != set(prior.params) or len(names) != len(prior.params):
            raise ValueError("The Fisher must include every sampled parameter; recompute it.")
        from shared_test_units.fisher import sample_matter_emulator_fisher

        rank = 0 if comm is None else comm.Get_rank()
        bounded = None
        failure = None
        if rank == 0:
            try:
                bounded = sample_matter_emulator_fisher(output=output)
            except Exception as error:
                failure = f"{type(error).__name__}: {error}"
        if comm is not None:
            failure = comm.bcast(failure, root=0)
            bounded_covariance = comm.bcast(
                None if rank != 0 or failure else bounded["covariance"], root=0,
            )
        elif failure is None:
            bounded_covariance = bounded["covariance"]
        if failure is not None:
            raise ValueError(f"Rank 0 bounded-Fisher sampling failed: {failure}")
        if bounded_covariance.shape != fisher.shape or not np.isfinite(bounded_covariance).all():
            raise ValueError("Bounded covariance has invalid shape or values; resample.")
        factor = np.linalg.cholesky(bounded_covariance)
        bias_names = self.bias_names

        def check_row(row):
            """Return the first reason a proposed parameter row fails.

            Arguments:
              row = sampled values in ``names`` order, one per name.

            Returns:
              "prior" for a failed Cobaya prior, "bias_range" for a bias
              outside (-3, 3), or an empty string for an accepted row.
            """
            # the Cobaya prior (amplitude-bias cuts included), then the
            # quadratic-bias range of the study
            values = dict(zip(names, row, strict=True))
            parameters = np.array([values[n] for n in prior.params])
            if not np.isfinite(prior.logps(x=parameters)).all():
                return "prior"
            for name in bias_names:
                if not -3. < values[name] < 3.:
                    return "bias_range"
            return ""

        # Broad group: 25 prior draws, one seeded walk.
        rng = np.random.default_rng(25025)
        rows = []
        ids = []
        for i in range(1000000):
            proposal = prior.sample(ignore_external=True, random_state=rng)[0]
            values = dict(zip(
                prior.params,
                proposal,
                strict=True,
            ))
            row = np.array([values[n] for n in names])
            if "" != check_row(row):
                continue
            ids.append(i)
            rows.append(row)
            if 25 == len(rows):
                break
        if 25 != len(rows) or not np.all(0 < np.ptp(rows, axis=0)):
            raise ValueError(f"Insufficient joint prior draws: {len(rows)}")
        # The sigma8 window (projects with BIAS_STUDY_SIGMA8_EXAMPLE): the
        # 25 slots are filled as above; then, in slot order, each slot with
        # CAMB sigma8 outside u.SIGMA8_WINDOW takes the next proposal of the
        # same walk that passes check_row and the window.
        sigma8_example = getattr(u, "BIAS_STUDY_SIGMA8_EXAMPLE", None)
        size = 1 if comm is None else comm.Get_size()
        sigma8_record = {}
        model = None
        if sigma8_example is not None:
            from shared_test_units.common import (
                camb_sigma8,
                inside_sigma8_window,
                sigma8_window_model,
            )

            window = tuple(float(value) for value in u.SIGMA8_WINDOW)
            relative = u.EXAMPLES[sigma8_example]["provenance"]
            model = sigma8_window_model(
                Path(u.TESTS_DIR).parent / relative,
                u.SIGMA8_NUISANCE_PREFIX,
            )

            def evaluate_sigma8(batch):
                """Return one CAMB result per row in proposal order on every rank."""
                local = []
                for row in batch[rank::size]:
                    local.append(camb_sigma8(model, dict(zip(names, row))))
                if comm is None:
                    return local
                result = [None] * len(batch)
                for owner, values in enumerate(comm.allgather(local)):
                    result[owner::size] = values
                return result

            sigma8 = evaluate_sigma8(rows)
            replaced = []
            skipped = []
            remaining = []
            for slot, value in enumerate(sigma8):
                if not inside_sigma8_window(value, window):
                    remaining.append(slot)

            # Draw at most one proposal per empty slot. Each accepted
            # point fills the next slot, in exactly the serial RNG order.
            while remaining:
                proposals = []
                indices = []
                while len(proposals) < len(remaining):
                    i += 1
                    proposal = prior.sample(ignore_external=True, random_state=rng)[0]
                    values = dict(zip(prior.params, proposal, strict=True))
                    row = np.array([values[n] for n in names])
                    if "" == check_row(row):
                        proposals.append(row)
                        indices.append(i)
                measured = evaluate_sigma8(proposals)
                for index, row, value in zip(indices, proposals, measured, strict=True):
                    if not inside_sigma8_window(value, window):
                        skipped.append({"index": index, "sigma8": value})
                        continue
                    slot = remaining.pop(0)
                    replaced.append({
                        "slot": slot, "old_index": ids[slot], "new_index": index,
                        "old_sigma8": sigma8[slot], "new_sigma8": value,
                    })
                    if 0 == rank:
                        print(f"  broad slot {slot}: proposal {ids[slot]} (sigma8 "
                              f"{sigma8[slot]:.4f}) -> {index} (sigma8 {value:.4f})",
                              flush=True)
                    ids[slot] = index
                    rows[slot] = row
                    sigma8[slot] = value
            sigma8_record = {
                "sigma8_window": np.array(window),
                "sigma8_yaml": relative,
                "broad_replacement_json": json.dumps(replaced),
                "broad_rejected_json": json.dumps(skipped),
            }
        # Focused group: the shared draw_focused_rows, 13 rows inside the
        # joint 68% bounded-covariance region and 12 between 68% and 95%.
        drawn = draw_focused_rows(
            proposal={
                "kind": "gaussian",
                "center": mu,
                "root": factor,
                "root_of": "covariance",
            },
            check_row=check_row,
            seed=25026,
        )
        if not np.all(0 < np.ptp(drawn["rows"], axis=0)):
            raise ValueError("A focused coordinate does not vary across the 25 draws.")
        if model is not None:
            # the focused rows are not redrawn: each must lie inside the
            # window, so a future draw outside it fails here
            sigma8.extend(evaluate_sigma8(drawn["rows"]))
            model.close()
            outside = []
            for slot in range(25, 50):
                if not inside_sigma8_window(sigma8[slot], window):
                    outside.append(slot)
            if outside:
                raise ValueError(f"Focused rows {outside} lie outside sigma8 {window}.")
            sigma8_record["sigma8"] = np.array(sigma8)
        if 0 != rank:
            return
        selected = rows + drawn["rows"]
        trials = ids + drawn["proposal_indices"]
        deviations = np.array(selected) - mu
        solved = np.linalg.solve(bounded_covariance, deviations.T).T
        distances = np.einsum("ij,ij->i", solved, deviations)
        focused_inner = check_focused_groups(
            radius2=distances[25:],
            dimension=len(names),
            label="bias_points focused draws",
            inner=np.array(drawn["inner"], dtype=bool),
        )
        np.savez_compressed(
            output / "bias_points.npz",
            names=names,
            values=selected,
            group=["prior"]*25+["focused"]*25,
            proposal_indices=trials,
            group_seeds=[25025, 25026],
            mahalanobis2=distances,
            cutoff=drawn["joint_95_limit"],
            inner_limit=drawn["inner_limit"],
            focused_inner=focused_inner,
            focused_rejected_json=json.dumps(drawn["rejected"], sort_keys=True),
            fisher_sha256=hashlib.sha256((output / "fisher.npz").read_bytes()).hexdigest(),
            bounded_method=BOUNDED_BIAS_METHOD,
            bounded_covariance=bounded_covariance,
            bounded_covariance_sha256=hashlib.sha256(
                bounded_covariance.tobytes(),
            ).hexdigest(),
            bounded_source_sha256=_bounded_bias_source_sha256(),
            **sigma8_record,
        )

    def contour_stage(self, output):
        """Marginalize the prior-bounded Fisher over each bias-matter-density plane."""
        # Existing bounded points are validated before contours are derived from their
        # weighted covariance.
        from shared_test_units.fisher import (
            _matter_emulator_contours,
            sample_matter_emulator_fisher,
        )

        points_path = output / "bias_points.npz"
        bounded_covariance = None
        if points_path.is_file():
            with np.load(output / "fisher.npz") as fisher_record:
                fisher_names = fisher_record["names"].tolist()
                fisher_center = fisher_record["center"]
                fisher_lower = fisher_record["lower"]
                fisher_upper = fisher_record["upper"]
            with np.load(points_path) as points:
                if _check_bounded_points(
                    table=points,
                    output=output,
                    names=fisher_names,
                    center=fisher_center,
                ):
                    bounded_covariance = points["bounded_covariance"]
        # Without valid bounded points, contour sampling must rebuild its covariance
        # first.
        if bounded_covariance is None or not (output / "bounded_samples.npz").is_file():
            sample_matter_emulator_fisher(output=output)
        panels = {}
        with np.load(output / "bounded_samples.npz") as record:
            if bounded_covariance is not None:
                sampled_covariance = _bounded_sample_covariance(
                    record=record,
                    names=fisher_names,
                    lower=fisher_lower,
                    upper=fisher_upper,
                )
                scale = np.sqrt(np.outer(
                    np.diag(bounded_covariance), np.diag(bounded_covariance),
                ))
                relative_shift = np.max(np.abs(
                    (sampled_covariance - bounded_covariance) / scale,
                ))
                if not np.isfinite(relative_shift) or relative_shift > 1.e-6:
                    raise ValueError(
                        "Bounded contour covariance differs from the point metric; "
                        "resample and redraw the points.",
                    )
            for bias in self.bias_names:
                contours = _matter_emulator_contours(record=record, names=[bias, "omegam"])
                panels[bias] = contours["panels"]["omegam"]
        saved = {"panels": panels, "levels": [.95, .68]}
        (output / "bias_contours.json").write_text(json.dumps(saved) + "\n")

    def compare_stage(
        self,
        u,  # project test configuration and model constructor
        ci,  # loaded project native interface for this process
        output,  # directory holding this study's models, predictions and plots
        comm,  # MPI communicator, or None for a single process
        compare_caps=(),  # other matched FKEM/SVD caps at the same 50 points
        task="compare",  # all engines, paired-zero, missing ranks or mixed caps
        gs_cap=None,  # separate galaxy-shear cap for the mixed SVD prediction
    ):
        """Compare common cosmologies with FKEM, SVD rank 5, and SVD rank 16.

        Evaluate the requested engines and ranks, then restore the initial projection
        at the fiducial. Save vectors and precision before checking focused distances.
        The paired-zero control retains each row's other sampled parameters. All
        raw b_2 values zero also disable the derived tidal and nonlinear-bias terms;
        the residual change includes that model switch.

        Arguments:
          u            = project test harness and model constructor.
          ci           = loaded project native interface.
          output       = folder holding saved points and output records.
          comm         = MPI communicator, or None for one process.
          compare_caps = additional matched caps at the same saved points.
          task         = comparison mode: compare, paired-zero, ranks or mixed.
          gs_cap       = separate galaxy-shear cap of the mixed SVD mode.

        Returns:
          nothing; rank 0 writes vectors, scores and figures into ``output``.
        """
        paired_zero = task == "paired-zero"
        rank_scan = task == "ranks"
        mixed_caps = task == "mixed"
        rank = 0 if comm is None else comm.rank
        size = 1 if comm is None else comm.size
        with np.load(output / "bias_points.npz") as table:
            names = table["names"].tolist()
            values = table["values"]
            groups = table["group"]
            with np.load(output / "fisher.npz") as fisher_record:
                fisher_names = fisher_record["names"].tolist()
                fisher_center = fisher_record["center"]
            _check_bounded_points(
                table=table,
                output=output,
                names=fisher_names,
                center=fisher_center,
            )
            if values.shape != (50, self.dimension):
                raise ValueError("The bank must contain all 50 full-dimensional points.")
            np.testing.assert_array_equal(groups, ["prior"]*25 + ["focused"]*25)
            # 13 focused rows inside the joint 68% Fisher region and 12
            # between 68% and 95%
            check_focused_groups(
                radius2=table["mahalanobis2"][25:],
                dimension=len(table["names"]),
                label=str(output / "bias_points.npz"),
                inner=table["focused_inner"],
            )
            fisher_hash = hashlib.sha256((output / "fisher.npz").read_bytes()).hexdigest()
            if table["fisher_sha256"].item() != fisher_hash:
                raise ValueError("The saved points and Fisher calculation do not match.")
        # With size MPI ranks, rank r evaluates rows r, r + size, ...;
        # the gathered point indices restore the archive order below.
        indices = list(range(
            rank,
            len(values),
            size,
        ))
        point_hash = hashlib.sha256((output / "bias_points.npz").read_bytes()).hexdigest()
        free_file = output / "bias_comparison.npz"
        if paired_zero or rank_scan or mixed_caps:
            free_hash = hashlib.sha256(free_file.read_bytes()).hexdigest()
            with np.load(free_file) as original:
                if original["point_table_sha256"].item() != point_hash:
                    raise ValueError("The free-bias comparison used a different point bank.")
                if original["fisher_sha256"].item() != fisher_hash:
                    raise ValueError("The free-bias comparison used a different Fisher.")
                expected_metric = original["precision"]
        if paired_zero:
            zero_columns = [names.index(name) for name in self.bias_names]
            values = values.copy()
            values[:, zero_columns] = 0.
        predictions = {}
        precision = None
        modes = ("fkem", "svd16") if paired_zero else COMPARE_MODES
        if rank_scan:
            modes = ("svd1", "svd2", "svd3", "svd8", "svd12")
        if mixed_caps:
            modes = ("svd16",)
        runs = [(self, mode, mode) for mode in modes]
        for compare_cap in compare_caps:
            second = replace(self, cap=compare_cap)
            for mode in modes:
                runs.append((second, mode, f"{mode}_cap{compare_cap}"))
        if len(runs) > 1:
            runs.append((self, modes[0], "restore"))
        if paired_zero:
            prefix = "paired_zero_"
        elif mixed_caps:
            prefix = "mixed_"
        else:
            prefix = ""
        for study, mode, label in runs:
            (
                info,
                center,
                _,
            ) = study.configuration(u, mode, gs_cap=gs_cap)
            if paired_zero:
                for bias in self.bias_names:
                    center[bias] = 0.
            (
                model,
                fiducial,
                metric,
            ) = self.model_at_center(
                u=u,
                ci=ci,
                info=info,
                center=center,
            )
            with model:
                if "restore" == label:
                    np.testing.assert_array_equal(fiducial, first_center)
                    break
                if precision is None:
                    first_center = fiducial
                    precision = metric
                np.testing.assert_array_equal(metric, precision)
                if paired_zero or rank_scan or mixed_caps:
                    np.testing.assert_array_equal(metric, expected_metric)
                rows = []
                for i in indices:
                    group = "broad" if 25 > i else "focused"
                    if 0 == rank:
                        print(f"{label} point {i} ({group})", flush=True)
                    point = dict(zip(
                        names,
                        values[i],
                        strict=True,
                    ))
                    rows.append(self.prediction(
                        model=model,
                        ci=ci,
                        point=point,
                    ))
                np.savez_compressed(
                    output / f"{prefix}{label}_rank{rank}.npz",
                    point_indices=indices,
                    predictions=rows,
                    fiducial=fiducial,
                    source_sha256=point_hash,
                )
                np.testing.assert_array_equal(
                    fiducial,
                    self.prediction(
                        model=model,
                        ci=ci,
                        point=center,
                    ),
                )
                sizes = getattr(ci, self.sizes_getter)()
                predictions[label] = np.array(rows)
        metric_hash = hashlib.sha256(precision.tobytes()).hexdigest()
        batch = (indices, predictions, metric_hash, point_hash)
        if comm is None:
            gathered = [batch]
        else:
            # gather returns the complete list only on rank 0; other ranks
            # return before reading it or writing the shared output files.
            gathered = comm.gather(batch, root=0)
        if rank:
            return
        if any(batch[2:] != (metric_hash, point_hash) for batch in gathered):
            raise ValueError("MPI ranks used different survey precision or point banks.")
        ids = np.concatenate([batch[0] for batch in gathered])
        order = np.argsort(ids)
        np.testing.assert_array_equal(ids[order], np.arange(50))
        full = {}
        for mode in predictions:
            full[mode] = np.concatenate([batch[1][mode] for batch in gathered])[order]
        if mixed_caps:
            if hashlib.sha256(free_file.read_bytes()).hexdigest() != free_hash:
                raise ValueError("The matched-cap reference changed during this run.")
            boundary = sum(sizes[:2])
            mixed = full["svd16"]
            with np.load(free_file) as original:
                primary, higher = original["caps"].tolist()
                references = ["svd16", f"svd16_cap{higher}", f"fkem_cap{higher}"]
                audit = []
                for label in references:
                    difference = mixed - original[label]
                    np.testing.assert_array_equal(difference[:, :sizes[0]], 0.)
                    lens = difference[:, sizes[0]:boundary]
                    cluster = difference[:, boundary:]
                    cgs = precision[sizes[0]:boundary, sizes[0]:boundary]
                    cross = precision[sizes[0]:boundary, boundary:]
                    cgg = precision[boundary:, boundary:]
                    total = np.sum((difference @ precision) * difference, axis=1)
                    gs = np.sum((lens @ cgs) * lens, axis=1)
                    gg = np.sum((cluster @ cgg) * cluster, axis=1)
                    gs_gg = 2. * np.sum((lens @ cross) * cluster, axis=1)
                    audit.append([total, gs, gg, gs_gg])
                same_gg = np.array_equal(mixed[:, boundary:], original["svd16"][:, boundary:])
            np.savez_compressed(
                output / "mixed_caps.npz",
                gs_cap=gs_cap,
                gg_cap=primary,
                higher_reference_cap=higher,
                references=references,
                terms=["full", "galaxy_shear", "clustering", "gs_gg_cross"],
                against_references=audit,
                same_primary_gg=same_gg,
                point_table_sha256=point_hash,
                free_comparison_sha256=free_hash,
                precision=precision,
                predictions=mixed,
            )
            if not same_gg:
                raise ValueError("Changing only the global cap altered SVD clustering.")
            summary = {}
            for label, (total, gs, gg, gs_gg) in zip(references, audit, strict=True):
                np.testing.assert_allclose(total, gs+gg+gs_gg, rtol=1.e-12, atol=1.e-15)
                summary[label] = {
                    "broad_max": float(max(total[:25])),
                    "focused_max": float(max(total[25:])),
                    "broad_below_0p2": int(sum(total[:25] < .2)),
                    "focused_below_0p2": int(sum(total[25:] < .2)),
                }
            (output / "mixed_caps.json").write_text(json.dumps(summary, indent=2)+"\n")
            print(json.dumps(summary, indent=2), flush=True)
            return
        if rank_scan:
            if hashlib.sha256(free_file.read_bytes()).hexdigest() != free_hash:
                raise ValueError("The free-bias reference changed during the rank scan.")
            rank_values = [1, 2, 3, 5, 8, 12, 16]
            with np.load(free_file) as original:
                fkem = original["fkem"]
                full["svd5"] = original["svd5"]
                full["svd16"] = original["svd16"]
            against_rank16 = []
            against_fkem = []
            for svd_rank in rank_values:
                vector = full[f"svd{svd_rank}"]
                delta = vector - full["svd16"]
                np.testing.assert_array_equal(delta[:, :sum(sizes[:2])], 0.)
                against_rank16.append(np.einsum("ij,ij->i", delta @ precision, delta))
                delta = vector - fkem
                against_fkem.append(np.einsum("ij,ij->i", delta @ precision, delta))
            if not np.isfinite([against_rank16, against_fkem]).all():
                raise ValueError("The rank scan produced a nonfinite projection distance.")
            np.savez_compressed(
                output / "bias_ranks.npz",
                cap=self.cap,
                ranks=rank_values,
                groups=groups,
                against_rank16=against_rank16,
                against_fkem=against_fkem,
                point_table_sha256=point_hash,
                free_comparison_sha256=free_hash,
                precision=precision,
                **full,
            )
            plot_ranks(output)
            return
        if paired_zero:
            caps = [self.cap, *compare_caps]
            audit = []
            if hashlib.sha256(free_file.read_bytes()).hexdigest() != free_hash:
                raise ValueError("The free-bias reference changed during this run.")
            with np.load(free_file) as original:
                for i, cap in enumerate(caps):
                    suffix = "" if i == 0 else f"_cap{cap}"
                    fkem = "fkem"+suffix
                    svd = "svd16"+suffix
                    free = original[fkem] - original[svd]
                    zero = full[fkem] - full[svd]
                    np.testing.assert_array_equal(zero[:, :sum(sizes[:2])], 0.)
                    audit.append(paired_bias_distances(
                        free_residual=free,
                        zero_residual=zero,
                        precision=precision,
                    ))
            np.savez_compressed(
                output / "paired_zero.npz",
                caps=caps,
                names=names,
                values=values,
                audit=audit,
                terms=["free_distance", "zero_distance", "residual_change", "cross_term"],
                point_table_sha256=point_hash,
                fisher_sha256=fisher_hash,
                free_comparison_sha256=free_hash,
                precision=precision,
                **full,
            )
            self.plot_paired_zero(output)
            return
        pairs, scores, records = projection_distances(
            full=full,
            sizes=sizes,
            precision=precision,
            compare_caps=compare_caps,
        )
        np.savez_compressed(
            output / "bias_comparison.npz",
            precision=precision,
            scores=scores,
            pair_names=[a+"_"+b for a, b, _ in pairs],
            point_table_sha256=point_hash,
            fisher_sha256=fisher_hash,
            caps=[self.cap, *compare_caps],
            **full,
        )
        (output / "bias_comparison.json").write_text(json.dumps(records, indent=2)+"\n")
        _print_bias_comparison(pairs=pairs, scores=scores, limit=u.CHI2_TOLERANCE)
        self.plot_comparison(output)
        # This compares two numerical models. The broad prior is diagnostic;
        # every focused pair must meet the stated survey-distance tolerance.
        for (a, b, _), distance in zip(pairs, scores, strict=True):
            try:
                check_focused_agreement(
                    distances=distance,
                    groups=groups,
                    limit=u.CHI2_TOLERANCE,
                )
            except ValueError as error:
                raise ValueError(f"{a} versus {b}: {error}") from error

    def radial_baseline(self, u):
        """Read the same radial boost that produced the FKEM and SVD vectors.

        Arguments:
          u = project harness resolving the evaluation YAML for this run.
        Returns:
          The positive multiplier, with integral values kept as integers
          so existing comparison files retain their key names.
        """
        info, _, _ = self.configuration(u=u, mode="fkem")
        block = info["likelihood"][self.likelihood]
        value = block.get("nonlimber_accuracyboost", self.radial)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not np.isfinite(value) or value <= 0):
            raise ValueError(f"Expected a positive finite radial boost, got {value!r}")
        if value == int(value):
            return int(value)
        return value

    def radial_stage(
        self,
        u,  # project test configuration and model constructor
        ci,  # loaded project native interface for this process
        output,  # directory holding this study's models, predictions and plots
        comm=None,  # MPI communicator, or None for a single process
    ):
        """Double radial resolution at the largest discrepancy in each group."""
        rank = 0 if comm is None else comm.rank
        size = 1 if comm is None else comm.size
        base = self.radial_baseline(u)
        high = RADIAL_FACTOR * base
        # (boost, engine) pairs: every engine at the base boost, then at
        # the higher one
        jobs = []
        for boost in (base, high):
            for mode in RADIAL_MODES:
                jobs.append((boost, mode))
        jobs = tuple(jobs)
        local = {}
        error = None
        local_exception = None
        if rank < len(jobs):
            try:
                with np.load(output / "bias_comparison.npz") as previous:
                    distance = previous["scores"][0]
                    precision = previous["precision"]
                    old = {name: previous[name] for name in ("fkem", "svd16")}
                indices = [int(np.argmax(distance[:25])), 25+int(np.argmax(distance[25:]))]
                with np.load(output / "bias_points.npz") as points:
                    names = points["names"].tolist()
                    coords = points["values"][indices]
                local["inputs"] = (indices, names, coords, precision)
                for job_index in range(rank, len(jobs), size):
                    boost, mode = jobs[job_index]
                    label = mode+f"_radial{boost}"
                    print(f"BEGIN {label} fiducial", flush=True)
                    info, center, _ = self.configuration(u, mode)
                    info["likelihood"][self.likelihood]["nonlimber_accuracyboost"] = float(boost)
                    model, fiducial, metric = self.model_at_center(
                        u=u,
                        ci=ci,
                        info=info,
                        center=center,
                    )
                    with model:
                        np.testing.assert_array_equal(precision, metric)
                        rows = []
                        for index, values in zip(indices, coords, strict=True):
                            print(f"BEGIN {label} point {index}", flush=True)
                            point = dict(zip(names, values, strict=True))
                            rows.append(self.prediction(
                                model=model,
                                ci=ci,
                                point=point,
                            ))
                            print(f"END {label} point {index}", flush=True)
                        print(f"BEGIN {label} fiducial restoration", flush=True)
                        np.testing.assert_array_equal(
                            self.prediction(model=model, ci=ci, point=center),
                            fiducial,
                        )
                    prediction = np.asarray(rows)
                    if base == boost:
                        # Replaying with a different OpenMP team may change rounding.
                        difference = prediction - old[mode][indices]
                        distances = np.einsum(
                            "ij,ij->i",
                            difference @ metric,
                            difference,
                        )
                        if not np.isfinite(distances).all() or 1.e-12 < np.max(distances):
                            raise ValueError(f"{label} does not reproduce the saved predictions.")
                    local[label] = prediction
            except Exception as exc:
                local_exception = exc
                error = f"rank {rank}: {type(exc).__name__}: {exc}"
        if comm is None and local_exception is not None:
            raise local_exception
        gathered = [(error, local)] if comm is None else comm.gather((error, local), root=0)
        root_error = None
        root_exception = None
        if 0 == rank:
            try:
                for worker_error, _ in gathered:
                    if worker_error is not None:
                        raise ValueError(f"Bias radial worker failed: {worker_error}")
                inputs = [part["inputs"] for _, part in gathered if part]
                indices, names, coords, precision = inputs[0]
                for other_indices, other_names, other_coords, other_precision in inputs:
                    if indices != other_indices or names != other_names:
                        raise ValueError("Bias radial workers selected different points.")
                    np.testing.assert_array_equal(coords, other_coords)
                    np.testing.assert_array_equal(precision, other_precision)
                predictions = {}
                for boost, mode in jobs:
                    label = mode+f"_radial{boost}"
                    predictions[label] = next(
                        part[label] for _, part in gathered if label in part
                    )
                scores = {}
                for a,b in (
                    (f"fkem_radial{base}",f"svd16_radial{base}"),
                    (f"fkem_radial{high}",f"svd16_radial{high}"),
                    (f"fkem_radial{base}",f"fkem_radial{high}"),
                    (f"svd16_radial{base}",f"svd16_radial{high}"),
                ):
                    diff = predictions[a]-predictions[b]
                    scores[a+"__"+b] = np.einsum(
                        "ij,ij->i",
                        diff @ precision,
                        diff,
                    ).tolist()
                np.savez_compressed(
                    output / "radial_comparison.npz",
                    point_indices=indices,
                    names=names,
                    coordinates=coords,
                    precision=precision,
                    **predictions,
                )
                (output / "radial_comparison.json").write_text(
                    json.dumps(
                        {"point_indices":indices, "delta_chi2":scores},
                        indent=2,
                    )+"\n",
                )
                _print_radial_comparison(indices=indices, scores=scores, base=base, high=high)
            except Exception as exc:
                root_exception = exc
                root_error = f"rank 0: {type(exc).__name__}: {exc}"
        if comm is not None:
            root_error = comm.bcast(root_error, root=0)
            if root_error is not None:
                raise ValueError(f"Bias radial comparison failed: {root_error}")
        elif root_exception is not None:
            raise root_exception

    def plot_comparison(self, output):
        """Redraw the FKEM-rank-16 comparison at each saved cap without new models."""
        from cobaya.yaml import yaml_load_file

        with np.load(output / "bias_comparison.npz") as table:
            scores = table["scores"]
            if "caps" not in table or len(table["caps"]) == 1:
                primary = int(table["caps"][0]) if "caps" in table else None
                panels = [(primary, scores[0], "bias_comparison")]
            else:
                # the study cap first, then one figure per other cap
                caps = [int(cap) for cap in table["caps"]]
                names = table["pair_names"].tolist()
                panels = [(caps[0], scores[names.index("fkem_svd16")], "bias_comparison")]
                for cap in caps[1:]:
                    pair = names.index(f"fkem_cap{cap}_svd16_cap{cap}")
                    panels.append((cap, scores[pair], f"{CAP_FIGURE_PREFIX}{cap}"))
        # Use the same color limits so every cap can be compared directly with the others.
        positive = np.concatenate([score[score > 0.] for _, score, _ in panels])
        lower = min(.1, 10. ** np.floor(np.log10(positive.min()))) if positive.size else .1
        for cap, score, stem in panels:
            # Older archives keep their numerical controls in the paired model files.
            suffix = stem.removeprefix("bias_comparison")
            radial = None
            fkem_config = output / f"fkem{suffix}_config.yaml"
            if fkem_config.exists():
                fkem = yaml_load_file(str(fkem_config))["model"]["likelihood"][self.likelihood]
                svd_config = output / f"svd16{suffix}_config.yaml"
                svd = yaml_load_file(str(svd_config))["model"]["likelihood"][self.likelihood]
                if cap is not None and cap != fkem["lmax_nonlimber"]:
                    raise ValueError("The score archive and saved model use different caps.")
                radial = fkem["nonlimber_accuracyboost"]
                cap = fkem["lmax_nonlimber"]
                if (
                    0 != fkem["nonlimber_lowrank_gg"]
                    or 1 != svd["nonlimber_lowrank_gg"]
                    or radial != svd["nonlimber_accuracyboost"]
                    or cap != svd["lmax_nonlimber"]
                    or cap != svd["nonlimber_lowrank_lmax"]
                    or 16 != svd["nonlimber_lowrank_rank"]
                ):
                    raise ValueError("The saved FKEM and rank-16 SVD settings disagree.")
            self.draw_bias_planes(
                output=output,
                cap=cap,
                score=score,
                stem=stem,
                lower=lower,
                radial=radial,
            )

    def draw_bias_planes(
        self,
        output,  # directory containing the point bank and stored bounded contours
        cap,  # shared FKEM and SVD limit, labeled when comparing two caps
        score,  # full-survey distance for each named point
        stem,  # basename of the PNG and PDF to write
        lower,  # common positive lower limit of the log color scale
        svd_rank=16,  # rank of the matched clustering projection
        radial=None,  # non-Limber radial boost common to both projections
        gs_cap=None,  # galaxy-shear limit when distinct from the clustering limit
    ):
        """Draw each bias against matter density on its bounded Fisher marginal."""
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm

        # The saved point bank fixes the x coordinate, bias coordinates and focused
        # versus broad grouping.
        with np.load(output / "bias_points.npz") as table:
            labels = table["names"].tolist()
            x = table["values"][:, labels.index("omegam")]
            biases = table["values"][:, [labels.index(name) for name in self.bias_names]]
            groups = table["group"]

        # Contours must appear as outer 95% then inner 68% levels; their order controls
        # line styles.
        curves = json.loads((output / "bias_contours.json").read_text())
        if curves["levels"] != [.95, .68]:
            raise ValueError("Expected the 95% and 68% bounded Fisher contours in order.")

        # A local style context prevents figure settings from leaking into later plots.
        with matplotlib.rc_context():
            set_figure_style()
            columns = 3 if len(self.bias_names) <= 5 else 4
            rows = (len(self.bias_names) + columns) // columns
            fig, axes = plt.subplots(
                rows,
                columns,
                figsize=(4.5*columns, 3.9*rows),
                layout="constrained",
            )
            survey = self.survey_name or self.likelihood.split(".")[0]
            heading = f"{survey}: FKEM versus SVD ({svd_rank} basis functions)"

            # The title lists only controls supplied for this comparison, including a
            # separate galaxy-shear cap.
            settings = []
            if radial is not None:
                settings.append(f"Both at non-Limber radial boost {radial:g}")
            if cap is not None:
                settings.append(rf"clustering limit $\ell_{{\max}}={cap}$")
            if gs_cap is not None and gs_cap != cap:
                settings.append(rf"galaxy–shear limit $\ell_{{\max}}={gs_cap}$")
            fig.suptitle(heading + "\n" + ", ".join(settings))

            # Use one logarithmic color scale for every panel so equal colors mean equal
            # distance.
            norm = LogNorm(
                vmin=lower,
                vmax=1.,
                clip=True,
            )

            # Each panel uses the same bounded Fisher contour and measured point colors
            # for one bias coordinate.
            for index, bias in enumerate(self.bias_names):
                ax = axes.flat[index]
                for level, segments in zip(
                    curves["levels"],
                    curves["panels"][bias],
                    strict=True,
                ):
                    for number, segment in enumerate(segments):
                        vertices = np.asarray(segment)
                        ax.plot(
                            vertices[:, 0],
                            vertices[:, 1],
                            color="0.25",
                            linestyle="--" if .95 == level else "-",
                            linewidth=1.4 if .95 == level else 1.8,
                            zorder=1,
                            label=f"{level:.0%} Fisher contour" if 0 == number else None,
                        )

                # Broad and Fisher-focused draws have different markers but share the
                # color normalization.
                for (
                    kind,
                    marker,
                    label,
                ) in (
                    (
                        "prior",
                        "o",
                        "Broad prior",
                    ),
                    (
                        "focused",
                        "D",
                        "Fisher-focused",
                    ),
                ):
                    keep = groups == kind
                    dots = ax.scatter(
                        x[keep],
                        biases[keep, index],
                        c=np.maximum(score[keep], lower),
                        marker=marker,
                        edgecolors="black",
                        s=48,
                        linewidths=.65,
                        cmap="viridis",
                        norm=norm,
                        label=label,
                    )
                ax.set_xlabel(r"$\Omega_{\rm m}$", fontsize=18)
                ax.set_ylabel(rf"$b_2^{{({index+1})}}$", fontsize=18)
                ax.set_ylim(-3.15, 3.15)
                ax.tick_params(labelsize=14)

            # Use a spare panel to magnify the first focused bias plane when the grid
            # has room.
            spare = list(axes.flat)[len(self.bias_names):-1]
            if spare:
                zoom = spare[0]
                focused = groups == "focused"
                zoom.scatter(
                    x[focused],
                    biases[focused, 0],
                    c=np.maximum(score[focused], lower),
                    s=15,
                    marker="D",
                    cmap="viridis",
                    norm=norm,
                )
                for level, segments in zip(
                    curves["levels"],
                    curves["panels"][self.bias_names[0]],
                    strict=True,
                ):
                    for segment in segments:
                        vertices = np.asarray(segment)
                        zoom.plot(
                            vertices[:, 0],
                            vertices[:, 1],
                            color=".2",
                            linestyle="--" if level == .95 else "-",
                            linewidth=1.3,
                            zorder=3,
                        )
                zoom.set_xlabel(r"$\Omega_{\rm m}$", fontsize=18)
                zoom.set_ylabel(r"$b_2^{(1)}$", fontsize=18)
                zoom.set_title("Focused points, bin 1")
                zoom.tick_params(labelsize=13)
                for empty in spare[1:]:
                    empty.set_axis_off()

            # Reserve the final panel for a shared legend and colorbar instead of
            # repeating them on every axis.
            legend_ax = axes.flat[-1]
            legend_ax.set_axis_off()
            handles, names = ax.get_legend_handles_labels()
            legend_ax.legend(
                handles,
                names,
                loc="upper left",
                frameon=False,
                fontsize=16,
                title="Marginalized parameter planes",
                title_fontsize=16,
            )
            color_ax = legend_ax.inset_axes([
                .07,
                .15,
                .86,
                .08,
            ])
            bar = fig.colorbar(
                dots,
                cax=color_ax,
                orientation="horizontal",
                extend="max" if 1. < score.max() else "neither",
            )
            bar.set_label(rf"FKEM–SVD rank {svd_rank} $\Delta\chi^2$", fontsize=16)

            # Write both raster and vector versions of the same figure, then close its
            # resources.
            fig.savefig(output / f"{stem}.png", dpi=180)
            fig.savefig(output / f"{stem}.pdf")
            plt.close(fig)

    def plot_paired_zero(self, output):
        """Show the two engine distances for each paired row and a Fisher marginal."""
        import matplotlib
        import matplotlib.pyplot as plt

        with np.load(output / "paired_zero.npz") as saved:
            caps = saved["caps"]
            scores = saved["audit"]
            point_hash = saved["point_table_sha256"].item()
        point_file = output / "bias_points.npz"
        if hashlib.sha256(point_file.read_bytes()).hexdigest() != point_hash:
            raise ValueError("The plot coordinates differ from the paired comparison.")
        with np.load(point_file) as points:
            groups = points["group"]
            names = points["names"].tolist()
            matter = points["values"][:, names.index("omegam")]
            bias = points["values"][:, names.index(self.bias_names[0])]
        contours = json.loads((output / "bias_contours.json").read_text())
        with matplotlib.rc_context():
            set_figure_style()
            fig, axes = plt.subplots(
                1,
                len(caps)+1,
                figsize=(5.1*(len(caps)+1), 4.8),
                layout="constrained",
            )
            # A linear interval near zero retains exact matches in both coordinates.
            upper = max(.2, float(np.max(scores[:, :2]))) * 1.10
            for ax, cap, row in zip(axes[:-1], caps, scores, strict=True):
                ax.plot([0., upper], [0., upper], color=".65", lw=1.)
                ax.axhline(.2, color=".35", ls="--", lw=1.)
                ax.axvline(.2, color=".35", ls="--", lw=1.)
                ax.set_xscale("symlog", linthresh=1.e-4)
                ax.set_yscale("symlog", linthresh=1.e-4)
                ax.set_xlim(0., upper)
                ax.set_ylim(0., upper)
                ax.set_title(rf"Matched limit $\ell_{{\max}}={cap}$")
                ax.set_xlabel(r"FKEM–SVD $\Delta\chi^2$, all $b_2=0$")
                ax.set_ylabel(r"FKEM–SVD $\Delta\chi^2$, free $b_2$")
            params = axes[-1]
            for level, polygons in zip(
                contours["levels"], contours["panels"][self.bias_names[0]], strict=True,
            ):
                for poly in polygons:
                    xx, yy = np.asarray(poly).T
                    params.plot(xx, yy, color=".35", ls="--" if level == .95 else "-")
            for group, label, marker, color in (
                ("prior", "Broad prior", "o", "#2878B5"),
                ("focused", "Fisher-focused", "D", "#CD6327"),
            ):
                subset = groups == group
                for ax, row in zip(axes[:-1], scores, strict=True):
                    ax.scatter(row[1,subset], row[0,subset], marker=marker, color=color)
                params.scatter(matter[subset], bias[subset], marker=marker, color=color, label=label)
            params.set_xlabel(r"$\Omega_{\rm m}$")
            params.set_ylabel(r"Sampled $b_2^{(1)}$")
            params.set_title("Free-bias Fisher marginal")
            params.legend()
            fig.savefig(output / "paired_zero.png", dpi=180)
            fig.savefig(output / "paired_zero.pdf")
            plt.close(fig)

    def measure_ranks(self, u, ci, output, gs_cap):
        """Time the lowest qualified rank, the standard rank five and rank sixteen.

        One untimed focused point warms each fresh model. Both timers use the
        same ten following points. Relative times use the matching rank-16 mean
        separately for the CAMB + CosmoLike and CosmoLike columns.
        """
        from shared_test_units.accuracy_and_grid import _measure
        from threadpoolctl import threadpool_info

        # a timing run: the timing thread count (common.TIMING_OMP_THREADS)
        threads = int(os.environ["OMP_NUM_THREADS"])
        require_timing_threads(threads=threads)
        points_file = output / "bias_points.npz"
        point_hash = hashlib.sha256(points_file.read_bytes()).hexdigest()
        with np.load(output / "bias_ranks.npz") as saved:
            if saved["point_table_sha256"].item() != point_hash or saved["cap"] != self.cap:
                raise ValueError("The rank scan used different points or a different gg cap.")
            qualified = [
                int(rank)
                for rank, scores in zip(saved["ranks"], saved["against_rank16"], strict=True)
                if rank < 16 and np.all(scores[25:] < u.CHI2_TOLERANCE)
            ]
            if 5 not in qualified:
                raise ValueError("Rank five did not pass the focused accuracy check.")
            ranks = sorted({min(qualified), 5, 16})
            metric = saved["precision"]
        with np.load(points_file) as points:
            values = points["values"]
            names = points["names"].tolist()
            focused = np.flatnonzero(points["group"] == "focused")
        indices = focused[:11]
        if len(indices) != 11 or len(np.unique(values[indices], axis=0)) != 11:
            raise ValueError("The warm-up and ten timing points must all be distinct.")
        rows = [dict(zip(names, values[i], strict=True)) for i in indices]
        results = {}
        for rank in ranks:
            info, _, _ = self.configuration(u, f"svd{rank}", gs_cap=gs_cap)
            info["timing"] = True
            # The readback records numerical controls the initialized model
            # actually adopted, which may differ from the requested inputs.
            vector, _, readback, wall, native = _measure(
                u=u,
                info=info,
                like_name=self.likelihood,
                target=rows[0],
                timing=rows[1:],
                precision=metric,
                threads=threads,
            )
            blas = sorted({pool["num_threads"] for pool in threadpool_info()
                           if pool["user_api"] == "blas"})
            if blas != [1]:
                raise ValueError(f"Expected all BLAS runtimes at one thread, got {blas}.")
            controls = native_projection_controls(ci)
            if controls != (gs_cap, self.cap, 1, rank):
                raise ValueError(f"Unexpected native controls after timing: {controls}.")
            with np.load(output / "bias_ranks.npz") as saved:
                original = saved[f"svd{rank}"][indices[0]]
            shear, ggl, _ = getattr(ci, self.sizes_getter)()
            np.testing.assert_array_equal(vector[:shear], original[:shear])
            np.testing.assert_array_equal(vector[shear+ggl:], original[shear+ggl:])
            results[rank] = dict(
                wall_seconds=wall,
                cosmolike_seconds=native,
                controls=controls,
                resolved_controls=readback,
                blas_threads=blas,
            )
        baseline = results[16]
        lines = ["svd_rank\tCAMB_plus_CosmoLike_percent\tCosmoLike_percent"]
        for rank, record in results.items():
            wall = 100.*(np.mean(record["wall_seconds"])/np.mean(baseline["wall_seconds"])-1.)
            native = 100.*(np.mean(record["cosmolike_seconds"])/np.mean(baseline["cosmolike_seconds"])-1.)
            lines.append(f"{rank}\t{wall:.6g}\t{native:.6g}")
        report = dict(
            reference_rank=16,
            gg_cap=self.cap,
            gs_cap=gs_cap,
            openmp=threads,
            blas=1,
            point_table_sha256=point_hash,
            warmup_index=int(indices[0]),
            timed_indices=indices[1:].tolist(),
            results=results,
        )
        (output / "bias_timing.json").write_text(json.dumps(report, indent=2)+"\n")
        (output / "bias_timing.tsv").write_text("\n".join(lines)+"\n")
        print("\n".join(lines), flush=True)

    def main(
        self,
        u,  # project test configuration and model constructor
        ci,  # loaded project native interface for this process
        argv,  # arguments following the data-vector test module name
        windows_stage=None,  # optional real-space window evaluation
        plot_windows=None,  # matching saved-window redraw
        published=None,  # folder of the published study, for --seed-published and --install
    ):
        """Run one stage of the free-quadratic-bias projection study.

        A fresh run checks the resolved FKEM and SVD configurations before
        building a model. The points stage writes the full 50-row bank;
        comparison stages read that bank and distribute rows by MPI rank.
        Only rank 0 writes combined records and figures.

        Arguments:
          u             = project test harness and model constructor.
          ci            = loaded project native interface.
          argv          = command-line words after the wrapper name.
          windows_stage = optional real-space window calculation.
          plot_windows  = matching window redraw function.
          published     = published study folder used by seeding and install.

        Returns:
          nothing; the selected stage may write records under ``--output``.
        """
        parser = argparse.ArgumentParser(
            description=__doc__,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        stages = [
            "preflight",
            "steps",
            "fisher",
            "points",
            "contours",
            "compare",
            "paired-zero",
            "redraw-paired-zero",
            "ranks",
            "mixed",
            "timing",
            "redraw-ranks",
            "radial",
        ]
        if windows_stage:
            stages.append("windows")
            stages.append("redraw-windows")
        stages.append("redraw-comparison")
        stages.append("check-receipt")
        parser.add_argument(
            "--bias-study",
            choices=stages,
            required=True,
        )
        parser.add_argument(
            "--output",
            type=Path,
            required=True,
        )
        parser.add_argument(
            "--samples",
            type=int,
            default=513,
            help="Logarithmic cutoff nodes for windows (default 513, minimum 129).",
        )
        parser.add_argument(
            "--cap",
            type=int,
            default=self.cap,
            help="Matched FKEM/SVD limit, including the FKEM Fisher stage.",
        )
        parser.add_argument(
            "--compare-cap",
            type=int,
            action="append",
            help="Also compare this cap on exactly the same saved points "
                 "(repeat the option for several caps; default for compare "
                 "and preflight: the study's compare_caps).",
        )
        parser.add_argument(
            "--gs-cap",
            type=int,
            help="Galaxy–shear FKEM limit for mixed or timing; --cap is the SVD gg limit.",
        )
        parser.add_argument("--mpi", action="store_true")
        parser.add_argument(
            "--seed-published",
            action="store_true",
            help="points: first fill the new --output folder with the published "
                 "Fisher inputs (not the points, comparison or radial records)",
        )
        parser.add_argument(
            "--install",
            action="store_true",
            help="redraw-comparison: then copy the points and the comparison "
                 "records into the published folder",
        )
        args = parser.parse_args(argv)
        if (args.seed_published or args.install) and published is None:
            parser.error("This project publishes no bias study folder.")
        if args.seed_published and "points" != args.bias_study:
            parser.error("--seed-published belongs to --bias-study points.")
        if args.install and "redraw-comparison" != args.bias_study:
            parser.error("--install belongs to --bias-study redraw-comparison.")
        if args.gs_cap is not None and (
            args.bias_study not in ("mixed", "timing", "preflight")
            or not 0 < args.gs_cap < args.cap
        ):
            parser.error("--gs-cap requires mixed or preflight and 0 < gs-cap < cap.")
        if args.bias_study in ("mixed", "timing") and args.gs_cap is None:
            parser.error("Supply the galaxy–shear FKEM limit using --gs-cap.")
        # the caps compared with the study cap: --compare-cap, else the
        # study's own list for compare and preflight
        explicit = args.compare_cap is not None
        compare_caps = list(args.compare_cap or ())
        if not explicit and args.bias_study in ("preflight", "compare"):
            compare_caps = list(self.compare_caps)
        if args.cap <= 0 or any(cap <= 0 for cap in compare_caps):
            parser.error("Caps must be positive.")
        if compare_caps and (
            args.cap in compare_caps or len(set(compare_caps)) != len(compare_caps)
        ):
            parser.error("Every --compare-cap must differ from --cap and from the others.")
        if explicit and args.bias_study not in ("preflight", "compare"):
            parser.error("--compare-cap requires preflight or compare.")
        if args.bias_study in ("windows", "redraw-windows") and args.cap != self.cap:
            parser.error("The real-space window study uses its original multipole cap.")
        self = replace(self, cap=args.cap)
        if "check-receipt" == args.bias_study:
            # no model, no file written: compare the receipt of the
            # published folder (--output) with today's parts
            receipt = args.output.resolve() / RECEIPT_NAME
            if not receipt.is_file():
                print(f"bias receipt: repeat: {receipt} does not exist", flush=True)
                return
            saved = json.loads(receipt.read_text())["parts"]
            try:
                today = self.receipt_parts(u=u, published=args.output.resolve())
            except (ValueError, AssertionError, np.linalg.LinAlgError) as error:
                print(f"bias receipt: repeat: point validation failed: {error}", flush=True)
                return
            differing = _receipt_differences(saved=saved, today=today)
            if differing:
                print(f"bias receipt: repeat: these parts differ from {receipt}: "
                      f"{', '.join(differing)}", flush=True)
            else:
                print("bias receipt: match", flush=True)
            return
        comm = None
        if args.mpi:
            from mpi4py import MPI
            comm = MPI.COMM_WORLD
        output = args.output.resolve()
        if args.bias_study.startswith("redraw-"):
            if comm is not None:
                raise ValueError("Redraw the saved figures in one process.")
            if "redraw-windows" == args.bias_study:
                plot_windows(output)
            elif "redraw-ranks" == args.bias_study:
                plot_ranks(output)
            elif "redraw-paired-zero" == args.bias_study:
                self.plot_paired_zero(output)
            else:
                self.plot_comparison(output)
                if args.install:
                    install_study(output=output, published=Path(published))
                    # the receipt of the installed records: run drivers
                    # repeat the study only when a part differs from it
                    parts = self.receipt_parts(u=u, published=Path(published))
                    receipt = Path(published) / RECEIPT_NAME
                    temporary = Path(published) / (RECEIPT_NAME + ".tmp")
                    temporary.write_text(json.dumps({"parts": parts}, indent=2,
                                                    sort_keys=True) + "\n")
                    temporary.replace(receipt)
                    print(f"Installed {receipt}", flush=True)
            return
        if comm is not None and args.bias_study == "timing":
            raise ValueError("Use one process for the rank timing comparison.")
        if args.bias_study in ("points", "windows") and comm is None:
            launched = 1
            for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
                launched = max(launched, int(os.environ.get(key, "1")))
            if launched > 1:
                parser.error("Use --mpi for multi-rank point and window studies.")
        if "windows" == args.bias_study and 129 > args.samples:
            raise ValueError("The cutoff scan requires at least 129 logarithmic samples.")
        rank = 0 if comm is None else comm.rank
        setup_exception = None
        if 0 == rank:
            try:
                if args.seed_published:
                    # Check before copying so a refused seed leaves a fresh
                    # directory empty and the next attempt can use it.
                    info, center, _ = self.configuration(u, "fisher")
                    seed_study(
                        output=output,
                        published=Path(published),
                        fisher_settings=describe(info, center),
                    )
                output.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                setup_exception = exc
        if comm is not None:
            setup_error = None
            if setup_exception is not None:
                setup_error = f"{type(setup_exception).__name__}: {setup_exception}"
            setup_error = comm.bcast(setup_error, root=0)
            if setup_error is not None:
                raise ValueError(f"Bias study output setup failed: {setup_error}")
        elif setup_exception is not None:
            raise setup_exception
        if comm is not None:
            comm.Barrier()
        if args.bias_study in ("paired-zero", "ranks", "mixed"):
            with np.load(output / "bias_comparison.npz") as original:
                caps = original["caps"].tolist()
                if 1 > len(caps) or self.cap != caps[0]:
                    raise ValueError("Use the primary cap saved in the free-bias comparison.")
                if args.bias_study == "mixed" and len(caps) != 2:
                    raise ValueError(
                        f"The mixed run needs a free-bias comparison of exactly two "
                        f"matched caps (the study cap and one higher cap); "
                        f"{output / 'bias_comparison.npz'} holds the caps {caps}. "
                        "Run compare with one --compare-cap into a new folder first.")
                if args.bias_study == "paired-zero":
                    compare_caps = caps[1:]
        preflight_exception = None
        try:
            caps = [self.cap, *compare_caps]
            fisher_details = None
            for cap in caps:
                study = replace(self, cap=cap)
                modes = COMPARE_MODES
                if cap == self.cap:
                    modes = ("fisher", *modes)
                if args.bias_study == "ranks":
                    modes = ("svd1", "svd2", "svd3", "svd8", "svd12")
                for mode in modes:
                    info, center, _ = study.configuration(u, mode)
                    digest = describe(info, center)
                    if mode == "fisher" and cap == self.cap:
                        fisher_details = (info, hashlib.sha256(digest.encode()).hexdigest())
                    tag = mode if cap == self.cap else f"{mode}_cap{cap}"
                    path = output / (tag + "_config.yaml")
                    if not rank:
                        if path.exists() and path.read_text() != digest:
                            raise ValueError(f"The supplied model definition has changed: {path}")
                        path.write_text(digest)
            if rank == 0 and fisher_details is not None:
                fisher_info, fisher_hash = fisher_details
                like = fisher_info["likelihood"][self.likelihood]
                settings = {
                    "study": "local Fisher matrix for selecting free-bias comparison points",
                    "fisher_config_sha256": fisher_hash,
                    "likelihood": {key: like[key] for key in (
                        "accuracyboost", "integration_accuracy", "lmax_nonlimber",
                        "nonlimber_accuracyboost", "nonlimber_lowrank_gg",
                        "nonlimber_lowrank_lmax", "nonlimber_lowrank_rank",
                        "nonlimber_tolerance_gg", "nonlimber_tolerance_gs",
                        "IA_model", "bias_model",
                    )},
                    "camb": fisher_info["theory"]["camb"]["extra_args"],
                    "purpose": "Point selection only; the separate forecast Fisher uses its own documented ladder.",
                }
                (output / "numerical_settings.txt").write_text(
                    json.dumps(settings, indent=2, sort_keys=True) + "\n",
                )
            if args.gs_cap is not None:
                info, center, _ = self.configuration(u, "svd16", gs_cap=args.gs_cap)
                digest = describe(info, center)
                path = output / "mixed_svd16_config.yaml"
                if not rank:
                    if path.exists() and path.read_text() != digest:
                        raise ValueError(f"The mixed model definition has changed: {path}")
                    path.write_text(digest)
        except Exception as exc:
            preflight_exception = exc
        if comm is not None:
            failure = None
            if preflight_exception is not None:
                failure = f"rank {rank}: {type(preflight_exception).__name__}: {preflight_exception}"
            for failure in comm.allgather(failure):
                if failure is not None:
                    raise ValueError(f"Bias study configuration preflight failed: {failure}")
        elif preflight_exception is not None:
            raise preflight_exception
        if "preflight" == args.bias_study:
            if not rank:
                print(f"      Verified FKEM and SVD at ℓ_max = {', '.join(map(str, caps))}"
                      f" with {len(center)} parameters.")
            return
        if "points" == args.bias_study:
            self.point_stage(u=u, output=output, comm=comm)
            return
        if "contours" == args.bias_study:
            if 0 == rank:
                self.contour_stage(output)
            return
        thread_exception = None
        try:
            configure_nmodels_threads(u=u)
        except Exception as exc:
            thread_exception = exc
        if comm is not None:
            failure = None
            if thread_exception is not None:
                failure = f"rank {rank}: {type(thread_exception).__name__}: {thread_exception}"
            for failure in comm.allgather(failure):
                if failure is not None:
                    raise ValueError(f"Bias study thread setup failed: {failure}")
        elif thread_exception is not None:
            raise thread_exception
        if args.bias_study == "timing":
            self.measure_ranks(u, ci, output, args.gs_cap)
            return
        if "steps" == args.bias_study:
            self.step_stage(
                u=u,
                ci=ci,
                output=output,
                comm=comm,
            )
        elif "radial" == args.bias_study:
            self.radial_stage(
                u=u,
                ci=ci,
                output=output,
                comm=comm,
            )
        elif "windows" == args.bias_study:
            windows_stage(
                u=u,
                ci=ci,
                output=output,
                samples=args.samples,
                comm=comm,
            )
        elif "fisher" == args.bias_study:
            self.fisher_stage(
                u=u,
                ci=ci,
                output=output,
                comm=comm,
            )
        else:
            self.compare_stage(
                u=u,
                ci=ci,
                output=output,
                comm=comm,
                compare_caps=tuple(compare_caps),
                task=args.bias_study,
                gs_cap=args.gs_cap,
            )
