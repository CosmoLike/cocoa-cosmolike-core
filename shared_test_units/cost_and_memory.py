r"""Estimate peak projection allocations per MPI rank before a survey test.

The estimator combines the native array sizes with the settings of the
test. Run cost_and_memory.py PROJECT --ranks 1 4 10 from Cocoa/ to inspect
several possible layouts before launching MPI.

The second half of the module refines the cost diagnostic of
accuracy_and_grid.py (test_accuracy.py diagnose). refine verifies a saved
diagnosis and rescores it against finer native quadrature, promoting the
reference grid when the finer check does not stabilize, and
measure_accuracy_only saves one high-controls target vector without
timings.

How to read this file
---------------------
Start with project_trials for the settings a survey will try, then
estimate for the arrays one process needs. Read report last to see
how many MPI ranks can hold those arrays at once. The estimate counts
bytes reserved by the projection code. Other libraries also need memory.
The refinement half has its own reading guide in the comment block
right after main.
"""

import sys
from pathlib import Path
from math import (
    ceil,
    isfinite,
    log2,
)
import re
import runpy
import argparse
from contextlib import redirect_stdout, chdir
import io
import math
import os
from copy import deepcopy
from hashlib import sha256
import json

# A direct command has no package context. Import its entry point with
# the same package name used by the survey tests, before loading any model.
if "__main__" == __name__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from shared_test_units.cost_and_memory import main

    raise SystemExit(main())

from .baseline_yamls import chains_root
from .common import CAMB_ANGULAR_ULTRA
from .native_integration import (
    NATIVE_CLUSTERING_NODES,
    NATIVE_GGL_NODES,
    NATIVE_SHEAR_NODES,
)
# Estimate dominant CosmoLike C projection allocations from resolved controls.
#
# The result separates arrays retained between model evaluations from scratch
# arrays used by one projection call. Values are allocated bytes, including the
# 64-byte row padding and pointer tables of the core's malloc*d functions.
# Several projections run in sequence, so callers add retained arrays to the
# largest scratch entry. This is an allocation guide, not a process RSS bound:
# CAMB, Python, FFTW, power tables, and allocator behavior are outside it.

def _aligned(size):
    """Round a byte count to the C allocator's 64-byte boundary.

    Arguments:
      size = unpadded byte count, nonnegative integer.

    Returns:
      Integer byte count, aligned to 64 bytes.
    """
    return max(64, 64 * ceil(size / 64))


def _data_row_bytes(size):
    """Match the C double-row stride, including page-conflict padding."""
    padded = _aligned(size)
    if padded >= 4096 and padded % 4096 == 0:
        padded += 128
    return padded


def _array_bytes(*shape):
    """Count a malloc2d/3d/4d double block, including its pointer tables.

    Arguments:
      shape = the two to four logical extents, outermost first.

    Returns:
      Integer allocated bytes for one C block.
    """
    pointer_tables = 0
    rows = 1
    for extent in shape[:-1]:
        rows *= extent
        pointer_tables += _aligned(rows * 8)
    data = rows * _data_row_bytes(shape[-1] * 8)
    return pointer_tables + data


def _pointer_view_bytes(outer, middle, cap):
    """Count the pointer view that maps absolute multipoles onto one block.

    The C allocator malloc3d_ptr aligns its first two pointer tables.
    Its last dimension stores addresses, so it has no double-row padding.
    """
    return (_aligned(outer * 8) + _aligned(outer * middle * 8)
            + outer * middle * cap * 8)


def _fkem_block_pools(cap, radial, rows):
    """Count the wavenumber grid and transform storage of one FKEM engine.

    Every radial row uses the same 16 wavenumber rows y, addressed
    through an absolute-multipole pointer view. The transform Fy also
    holds a 16-multipole block behind its own views. The input fx has
    no multipole dimension.
    """
    return (_aligned(cap * 8) + _array_bytes(16, radial)
            + _array_bytes(rows, 3, 16, radial)
            + _array_bytes(rows, 3, radial)
            + _pointer_view_bytes(rows, 3, cap))


def _positive(
    native,  # resolved likelihood settings
    key,  # numerical control name
):
    """Read a required positive numerical control without substituting a default.

    Arguments:
      native = fully resolved CosmoLike control dictionary.
      key    = required numerical control name.

    Returns:
      Finite positive float.

    Raises:
      ValueError when the control is missing or outside its valid range.
    """
    if key not in native:
        raise ValueError(f"Missing resolved {key}; resolve the likelihood options first")
    value = native[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} = {value!r}; provide a positive finite number")
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{key} = {value!r}; provide a positive finite number")
    return float(value)


def _quadrature_nodes(
    native,  # resolved likelihood settings
    block,  # spectrum key
    panels,  # number of radial intervals for a lens bin
):
    """Count the per-bin nodes of one Limber integral, including lens panels.

    Arguments:
      native = fully resolved CosmoLike control dictionary.
      block  = one probe name: ss, gs, gg, gk, or ks.
      panels = maximum lens panels, one or two.

    Returns:
      Integer node count of the largest bin.
    """
    level = abs(int(native["integration_accuracy"]))
    if "gg" == block:
        base = NATIVE_CLUSTERING_NODES
    elif "ss" == block:
        base = NATIVE_SHEAR_NODES
    else:
        base = NATIVE_GGL_NODES
    rule = base[min(level, len(base) - 1)]
    factor = _positive(native=native, key="integration_accuracy_" + block)
    nodes = ceil(rule * factor)
    if block in ("gs", "gg", "gk"):
        nodes *= panels
    return nodes


def _lens_width(
    count,   # requested multipoles
    planes,  # largest number of spectral tables in this kernel
    bins,    # lens bins
    nodes,   # nodes in the longest integration, including all panels
):
    """Use the same independent column groups as lens_batch_size in cosmo2D.c.

    The width depends on the active planes. At least one column is
    reserved when the nominal budget is smaller than one column.
    """
    columns = GIB // 8 // planes // bins // nodes
    return min(count, max(1, columns))


def _limber_batch_bytes(count, bins, nodes, *blocks):
    """Count separate spectral blocks at the width of their active planes."""
    width = _lens_width(count, sum(blocks), bins, nodes)
    return sum(_array_bytes(planes, bins, width, nodes)
               for planes in blocks if planes)


def _batch_size(
    cap,  # first multipole outside the non-Limber run
    centers,  # Fourier band centers, or None for real space
):
    """Count the integer multipoles sent to the batched Limber calculation.

    In real space the call covers the entire range. C_gs_tomo_ells and
    C_gg_tomo_ells need only the integers on either side of each eligible
    Fourier band center. Only the absolute-multipole pointer views
    span the full cap.
    """
    if centers is None:
        return cap
    needed = set()
    for ell in centers:
        if 2 <= ell < cap - 1:
            needed.add(int(ell))
            needed.add(int(ell) + 1)
    return len(needed)


def estimate(
    native,           # fully resolved numerical controls of one trial
    active,           # tuple of probe keys, such as ("ss", "gs", "gg")
    nlens,            # number of lens tomographic bins
    nsource,          # number of source tomographic bins
    nonlinear_bias,   # whether nonzero lens b2 is possible
    panels=2,         # maximum lens quadrature panels: one or two
    centers=None,     # log-spaced Fourier band centers, None for real space
):
    """Estimate the largest named C arrays of one native projection trial.

    Each non-Limber engine keeps 16 shared wavenumber rows and the
    three-component FFTLog transform for 16 multipoles at once.
    The companion Limber call visits every requested multipole in groups
    sized for the largest lens bin. The gg scratch estimate covers auto
    spectra. Pairs of distinct lens bins use a separate kernel. The
    interpolation grids have 512 dense and 192 coarse multipoles, scaled
    by accuracyboost. Lens quadrature may split into two panels when
    magnification extends past a lens bin's density support; the default is
    the conservative maximum. Each scratch entry is a separate call peak.

    Arguments:
      native         = resolved CosmoLike controls, including per-probe levels.
      active         = tuple of probe keys in the data vector.
      nlens          = lens-bin count, positive when a lens probe is active.
      nsource        = source-bin count, positive for a source probe.
      nonlinear_bias = true if nonzero b2 is possible.
      panels         = maximum lens panels, either 1 or 2.
      centers        = Fourier band centers for direct calls, if applicable.

    Returns:
      Dictionary with persistent and scratch byte dictionaries and notes.

    Raises:
      ValueError when a required control or dimension is invalid.
    """
    if not isinstance(native, dict):
        raise ValueError("native must be a resolved control dictionary")
    if not isinstance(active, tuple) or not all(isinstance(key, str) for key in active):
        raise ValueError("active must be a tuple of probe names")
    for name, count in (("nlens", nlens), ("nsource", nsource)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError(f"{name} = {count!r}; provide a nonnegative integer")
    if isinstance(panels, bool) or panels not in (1, 2):
        raise ValueError(f"panels = {panels!r}; use 1 or 2")
    if not isinstance(nonlinear_bias, bool):
        raise ValueError("nonlinear_bias must be a bool from the resolved model")

    lens_blocks = ("gs", "gg", "gk")
    source_blocks = ("ss", "gs", "ks")
    if 0 == nlens and any(key in lens_blocks for key in active):
        raise ValueError("A lens probe is active with nlens = 0; resolve the bin count")
    if 0 == nsource and any(key in source_blocks for key in active):
        raise ValueError(
            "A source probe is active with nsource = 0; resolve the bin count"
        )
    for block in ("gg", "gs"):
        if block in active:
            key = "adopt_limber_" + block
            if native.get(key) not in (0, 1):
                raise ValueError(f"{key} = {native.get(key)!r}; resolve a 0 or 1 flag")

    boost = _positive(native=native, key="accuracyboost")
    level = native.get("integration_accuracy")
    if isinstance(level, bool) or not isinstance(level, int) or level < 0:
        raise ValueError(
            f"integration_accuracy = {level!r}; provide a nonnegative integer"
        )
    dense_ell = ceil(512 * boost)
    coarse_ell = ceil(192 * boost)
    if centers is not None:
        if not len(centers):
            raise ValueError("The Fourier calculation requires at least one band")
        dense_ell = len(centers)
        coarse_ell = len(centers)
    persistent = {}
    scratch = {}
    notes = []
    if centers is not None:
        notes.append(
            "Fourier batches the integers bracketing the bands. "
            "The FFTLog pointer views span the cap."
        )

    # g_tomo and g_lens retain their fine trapezoid samples across calls.
    # The global boost refines the 255 baseline intervals by a power of two.
    refinement = _positive(native=native, key="lensing_efficiency_refinement")
    if int(refinement) != refinement:
        raise ValueError("lensing_efficiency_refinement must be an integer")
    if boost > 1:
        table_multiplier = min(2 ** ceil(log2(boost)), 16)
        table_intervals = 255 * table_multiplier * int(refinement)
    else:
        table_intervals = (ceil(256 * boost) - 1) * int(refinement)
    fine_intervals = 60 * (1 + level) * table_intervals
    fine_nodes = fine_intervals + 1
    if any(key in source_blocks for key in active):
        persistent["source_lensing_trapezoids"] = 2 * _array_bytes(
            nsource, fine_nodes,
        )
    if any(key in lens_blocks for key in active):
        persistent["lens_lensing_trapezoids"] = 2 * _array_bytes(
            nlens, fine_nodes,
        )

    if any(key in ("gg", "gs") for key in active):
        nl_boost = _positive(native=native, key="nonlimber_accuracyboost")
        factor = boost * nl_boost
        if factor > 1:
            multiplier = 2 ** ceil(log2(factor))
            nchi = 511 * multiplier + 1
        else:
            nchi = ceil(512 * factor)
        cap = native.get("lmax_nonlimber")
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 32:
            raise ValueError(f"lmax_nonlimber = {cap!r}; provide an integer >= 32")
    else:
        nchi = 0
        cap = 0

    # A bin's b2 may vanish at an evaluated point. An extra plane can
    # shrink the width by rounding, so retain the larger allocation
    # over the possible active sets.
    hod = native.get("include_HOD_GX", 0) == 1
    halo_ia = native.get("include_halo_IA", 0) == 1
    bias_choices = (0, 1) if nonlinear_bias and not hod else (0,)
    ia_model = native.get("IA_model")
    if hod or halo_ia or ia_model == 0:
        tatt_choices = (0,)
    elif ia_model == 1:
        tatt_choices = (1,)
    else:
        tatt_choices = (0, 1)
    # The standard survey likelihoods have no alpha2 or nonlinear Kaiser.
    # Include these extras when the resolved model explicitly enables them.
    alpha_choices = (0, 1) if native.get("higher_order_bias") == 1 else (0,)
    nlk = 2 if native.get("nonlinear_kaiser") == 1 else 0

    if "gg" in active:
        nodes = _quadrature_nodes(native=native, block="gg", panels=panels)
        scratch["gg_limber_table"] = max(
            _limber_batch_bytes(dense_ell, nlens, nodes,
                                (1 if hod else 3 + alpha), 6 * bias, 2 * hod)
            for bias in bias_choices for alpha in alpha_choices
        )
        notes.append(
            "Cross-bin GG pair kernels, if present, use their own capped "
            "multipole groups and pair grids; pair-specific buffers are excluded."
        )
        if 0 == native.get("adopt_limber_gg"):
            lowrank = native.get("nonlimber_lowrank_gg")
            if lowrank not in (0, 1):
                raise ValueError("Resolve nonlimber_lowrank_gg to 0 or 1")
            gg_cap = cap
            if 1 == lowrank:
                gg_cap = native.get("nonlimber_lowrank_lmax")
                rank = native.get("nonlimber_lowrank_rank")
                if isinstance(gg_cap, bool) or not isinstance(gg_cap, int) or gg_cap < 32:
                    raise ValueError("Resolve nonlimber_lowrank_lmax to an integer >= 32")
                if (isinstance(rank, bool) or not isinstance(rank, int)
                        or not 1 <= rank <= 16):
                    raise ValueError("Resolve nonlimber_lowrank_rank to an integer 1..16")
            batch = _batch_size(cap=gg_cap, centers=centers)
            if batch and lowrank:
                # Include the optional two nonlinear-Kaiser rows per bin.
                # Both y and Fy hold a 16-ell block. The cross-pair
                # arrays use the largest possible pair count.
                rows = nlens * (rank + 3)
                pair_upper = nlens * (nlens - 1) // 2
                nk = ceil(nchi / nl_boost)
                # The k factors follow the global boost, independently
                # of the radial refinement. The redshift basis has 128 rows.
                if nk < 128:
                    raise ValueError("The low-rank decomposition needs at least 128 k nodes")
                lowrank_bytes = (
                    _fkem_block_pools(cap=gg_cap, radial=nchi, rows=rows)
                    + _array_bytes(nlens, rank, nk)
                    + _array_bytes(nlens, rank, 128)
                )
                if pair_upper:
                    lowrank_bytes += (
                        _array_bytes(nlens, 16, nchi)
                        + _array_bytes(pair_upper, 16, nchi)
                        + _array_bytes(4, pair_upper, gg_cap)
                    )
                persistent["gg_lowrank_pools_upper"] = lowrank_bytes
                scratch["gg_lowrank_limber_batch"] = max(
                    _limber_batch_bytes(batch, nlens, nodes,
                                        4 + alpha, 7 * bias, nlk)
                    for bias in bias_choices for alpha in alpha_choices
                )
                notes.append(
                    "The low-rank pool is an upper count for optional "
                    "velocity rows and all lens cross pairs. SVD work and "
                    "FFTW buffers are excluded."
                )
            elif batch:
                # Nonlinear Kaiser can add two radial rows per lens bin.
                # This upper count sizes one FKEM engine; the auto and
                # cross-pair engines can retain separate pools.
                persistent["gg_fkem_full_cap"] = _fkem_block_pools(
                    cap=cap, radial=nchi, rows=3 * nlens)
                notes.append(
                    "GG includes optional velocity rows. A separate FKEM "
                    "cross-pair engine can retain additional arrays."
                )
                scratch["gg_nonlimber_limber_batch"] = max(
                    _limber_batch_bytes(batch, nlens, nodes,
                                        4 + alpha, 6 * bias, nlk)
                    for bias in bias_choices for alpha in alpha_choices
                )

    if "gs" in active:
        nodes = _quadrature_nodes(native=native, block="gs", panels=panels)
        # RSD is disabled for gs in the core. HOD and halo IA carry
        # their own spectra, and the nonlinear term has four TATT slots.
        extra = int(hod) + 2 * int(halo_ia)
        scratch["gs_limber_table"] = max(
            _limber_batch_bytes(coarse_ell, nlens, nodes,
                                1 + 4 * tatt + 3 * bias, extra)
            for tatt in tatt_choices for bias in bias_choices
        )
        batch = _batch_size(cap=cap, centers=centers)
        if 0 == native.get("adopt_limber_gs") and batch:
            persistent["gs_fkem_full_cap"] = _fkem_block_pools(
                cap=cap, radial=nchi, rows=nlens + nsource)
            scratch["gs_nonlimber_limber_batch"] = max(
                _limber_batch_bytes(batch, nlens, nodes,
                                    2 + 4 * tatt + 3 * bias)
                for tatt in tatt_choices for bias in bias_choices
            )

    if "ss" in active:
        nodes = _quadrature_nodes(native=native, block="ss", panels=1)
        # TATT uses ten loop spectra alongside P_delta. Keep the larger
        # allocation when the caller did not specify the IA prescription.
        spectra = 1 if native.get("IA_model") == 0 else 11
        scratch["ss_limber_table"] = _array_bytes(spectra, coarse_ell, nodes)
    if "gk" in active:
        nodes = _quadrature_nodes(native=native, block="gk", panels=panels)
        # The fixed RSD-off CMB kernel has one P_delta plane and three
        # optional one-loop spectra in their separate KB allocation.
        scratch["gk_limber_table"] = max(
            _limber_batch_bytes(coarse_ell, nlens, nodes, 1, 3 * bias)
            for bias in bias_choices
        )
    if "ks" in active:
        nodes = _quadrature_nodes(native=native, block="ks", panels=1)
        scratch["ks_limber_table"] = _array_bytes(nsource, coarse_ell, nodes)

    unknown = sorted(set(active) - {"ss", "gs", "gg", "gk", "ks"})
    if unknown:
        notes.append("Probe blocks not modeled: " + ", ".join(unknown))
    if set(active) & {"cs", "cc", "cg"}:
        notes.append(
            "Cluster Limber spectra use capped multipole groups. Cluster "
            "and richness bins, node supports and other cluster buffers "
            "are excluded."
        )
    notes.append(
        "Per-node weights, worker scratch, FFTW, covariance and other "
        "buffers are outside the projection allocation estimate."
    )
    return {"persistent": persistent, "scratch": scratch, "notes": notes}


# Read native integration and w0wa settings from the project test drivers.
#
# The memory advisor uses these resolved likelihood options to size arrays before
# MPI starts. This module imports the project's test driver and builds its
# settings; it never constructs a Cobaya model or evaluates a data vector.

def possible_lens_term(
    parameters,  # Cobaya bin parameters of the actual trial
    term,  # B2 (one-loop galaxy bias) or BMAG (magnification)
):
    """Only exclude a kernel if every corresponding parameter is fixed at zero.

    A sampled parameter, a computed value or a missing declaration leaves
    the expensive path possible. Both as-supplied numbers and Cobaya's
    resolved value dictionaries can specify a constant.
    """
    found = False
    for name, definition in parameters.items():
        if not re.fullmatch(r".+_" + term + r"_[0-9]+", name):
            continue
        found = True
        if isinstance(definition, dict):
            if "prior" in definition:
                return True
            definition = definition.get("value")
        if definition != 0:
            return True
    return not found


def _active_blocks(
    name,  # resolved likelihood name
):
    """Map an optical likelihood to the probe blocks it evaluates.

    Arguments:
      name = resolved likelihood name ending in its probe combination.

    Returns:
      tuple of lower-case active probe blocks.
    Raises:
      ValueError for a combination this adapter cannot size.
    """
    from shared_test_units.survey_driver import BLOCKS

    probe = name.rsplit(".", 1)[-1]
    if probe not in BLOCKS:
        raise ValueError(f"likelihood {name!r} needs an active-probe mapping")
    return BLOCKS[probe]


def _lcdm_trials(
    project: Path,  # absolute Cocoa project path
):
    """Yield the LCDM native integration scan from its project test driver.

    The shared trial-input builder applies the same frozen example, TATT
    choice, current non-Limber controls, and native quadrature tuple as the
    actual scan. This reads YAMLs and frozen Python data only.

    Arguments:
      project = absolute Cocoa project path.

    Returns:
      iterator of (label, likelihood, active, parameters) scan rows.
    """
    from shared_test_units.baseline_yamls import _class_options
    from shared_test_units.freeze import _read_freeze_source
    from shared_test_units.native_integration import (
        NATIVE_EXTENDED_CANDIDATES,
        NATIVE_EXTENDED_FINER,
        NATIVE_EXTENDED_REFERENCE,
        NATIVE_KEYS,
        _native_trial_info,
    )

    driver = project / "tests/data_vector/test_accuracy.py"
    namespace = runpy.run_path(str(driver))
    test_inputs = namespace["u"]
    reference = namespace.get("NATIVE_REFERENCE", NATIVE_EXTENDED_REFERENCE)
    finer = namespace.get("NATIVE_FINER", NATIVE_EXTENDED_FINER)
    settings = list(NATIVE_EXTENDED_CANDIDATES)
    settings.extend((reference, finer))
    for family, config in namespace["NATIVE_FAMILIES"].items():
        example = config["example"]
        case = test_inputs.EXAMPLES[example]
        # The provenance path names the saved example YAML whose CAMB controls
        # defined this point bank; read it before sizing the same trial.
        source = _read_freeze_source(
            project_dir=str(project),
            source=case["provenance"],
        )
        expected_camb = source["theory"]["camb"]["extra_args"]
        # Cobaya fills omitted options in the frozen examples from the
        # likelihood class, including the lensing-efficiency grid.
        info, name, _ = _native_trial_info(
            u=test_inputs,
            config=config,
            expected_camb=expected_camb,
            setting=reference,
        )
        active = _active_blocks(name=name)
        defaults = _class_options(project_dir=project, likelihood_name=name)
        defaults.update(info["likelihood"][name])
        # As in _native_point_settings, only these quadrature keys change.
        for index, setting in enumerate(settings):
            native = defaults.copy()
            native.update(zip(NATIVE_KEYS, setting, strict=True))
            kind = "candidate"
            if index == len(settings) - 2:
                kind = "reference"
            elif index == len(settings) - 1:
                kind = "finer"
            label = f"lcdm native {family} {kind} {setting}"
            yield label, native, active, info["params"]


def trials(
    project: Path,  # absolute Cocoa project with test_w0wa_accuracy.py
):
    """Yield w0wa and LCDM projection settings from the project tests.

    The project drivers resolve their own baseline YAMLs and construct the
    candidate ladders. This adapter reads those results without copying any
    numerical rungs. Its labels name the driver stage, probe, and candidate.
    Dataset paths remain as the resolved likelihood declares them.

    Arguments:
      project = absolute Path to a Cocoa project directory.

    Returns:
      an iterator of (label, likelihood, active, parameters), where
      likelihood is the full merged likelihood options dictionary, active
      is the tuple of probe names and parameters holds the lens terms.

    Raises:
      ValueError when the project path or a resolved likelihood is incomplete;
      FileNotFoundError when the project has no w0wa accuracy driver.
    Side effects: imports the project's Python test helpers; no files are
      written and no numerical model is built.
    """
    driver = project / "tests/data_vector/test_w0wa_accuracy.py"
    # run_path returns the names defined in this project's script without
    # invoking its command line. The driver holds the same settings as a run.
    accuracy = runpy.run_path(str(driver))["accuracy_driver"]
    for probe in accuracy.PROBES:
        info, name = accuracy.configuration(probe=probe)
        likelihood = info["likelihood"][name]
        active = _active_blocks(name=name)
        for key in ("data_file", "path"):
            if key not in likelihood or likelihood[key] is None:
                raise ValueError(
                    f"resolved likelihood {name!r} has {key} = "
                    f"{likelihood.get(key)!r}; set it in the example YAML"
                )

        # Each yield returns one trial and pauses the loop. The caller can estimate
        # the next allocation without building a list of every trial.
        parameters = info["params"]
        ladder, finer = accuracy.candidates(
            info=info,
            like=name,
            probe=probe,
        )
        for setting_name, setting in ladder:
            label = f"w0wa {probe} candidate {setting_name}"
            yield label, setting["likelihood"], active, parameters
        yield f"w0wa {probe} candidate finer", finer["likelihood"], active, parameters

        # The postprocessing ladder also contains combined settings that can allocate
        # larger tables than any single grid change.
        post = accuracy.cosmolike_post_settings(
            info=info,
            like=name,
            probe=probe,
            finer=finer,
        )
        yield (
            f"w0wa {probe} post mcmc",
            post["mcmc"]["likelihood"],
            active,
            parameters,
        )
        for row, setting in zip(post["grid"], post["candidates"], strict=True):
            label = f"w0wa {probe} post grid {row}"
            yield label, setting["likelihood"], active, parameters

        # The grid rows above pair one change with each candidate. These groups also
        # include changes made together.
        for group in ("rungs", "combined", "nonlimber", "nonlimber_combined"):
            for setting_name, setting in post[group]:
                label = f"w0wa {probe} post {group} {setting_name}"
                yield label, setting["likelihood"], active, parameters
        for target in ("reference", "finer_reference"):
            label = f"w0wa {probe} post {target}"
            yield label, post[target]["likelihood"], active, parameters
    yield from _lcdm_trials(project=project)


# Estimate the largest optical projection arrays before running data-vector tests.
#
# From an activated Cocoa/ folder, run this once, outside mpirun. For example,
#
#     python external_modules/code/cosmolike_core/shared_test_units/cost_and_memory.py \
#         projects/desy1xplanck --ranks 1 4 10 --memory-gib 450
#
# The rank counts are alternative numbers of simultaneous workers on one host.
# Each worker owns its tables. OpenMP threads within a worker share them.
# We read the project's test settings without constructing a model or starting
# an MPI job. A budget overrun is a warning. Spare memory must also cover the
# rest of each process, the OS, other applications and other test stages.

GIB = 1024 ** 3


def memory_budget(
    requested,  # explicit GiB for the selected machine, or None
    environment,  # process environment including any Slurm allocation
):
    """Return a memory budget in bytes and its source, with explicit limits first."""
    if requested is not None:
        if not math.isfinite(requested) or requested <= 0:
            raise ValueError("--memory-gib must be finite and positive")
        return int(requested * GIB), "supplied budget"

    source = "available on this host at startup"
    if "SLURM_MEM_PER_NODE" in environment:
        per_node = int(environment["SLURM_MEM_PER_NODE"])
        if per_node > 0:
            return per_node * 1024 ** 2, "Slurm memory per node"
        if per_node < 0:
            raise ValueError(f"Invalid SLURM_MEM_PER_NODE={per_node}. Supply --memory-gib.")
        # --mem=0 requests all allocatable RAM. Zero gives no numeric limit.
        source = "available on this host at startup (Slurm --mem=0, limit unknown)"
    else:
        per_cpu = int(environment.get("SLURM_MEM_PER_CPU", 0))
        cpus = int(environment.get("SLURM_CPUS_ON_NODE", 0))
        if per_cpu > 0 and cpus > 0:
            return per_cpu * cpus * 1024 ** 2, "Slurm memory per CPU × CPUs on node"
        if environment.get("SLURM_JOB_ID"):
            raise ValueError("No per-node Slurm memory limit found. Supply --memory-gib.")
    try:
        import psutil
    except ImportError:
        raise ValueError("Cannot read available RAM without psutil. Supply --memory-gib.")

    return psutil.virtual_memory().available, source


def survey_trials(
    project,  # absolute project path
    run,  # optional run with saved grid and ordinary choices
):
    """Use the survey driver's ladder and any completed selections in this run."""
    from shared_test_units import survey_driver as survey

    driver = project / "tests/data_vector/accuracy_run.py"
    cases = runpy.run_path(str(driver))["CASES"]
    for label, case in cases.items():
        info = survey.configuration(project=project, case=case)
        likelihood, = info["likelihood"].values()
        local = None
        lcdm = None

        # Without a completed grid selection, the estimator has only the settings in
        # the project inputs.
        if run is not None:
            out = run / "tests/data_vector/survey_accuracy"
            grid = out / label.replace("2x2pt", "3x2pt") / "grid_selection.json"
            if grid.is_file():
                local = survey.grid_choice(out=out, label=label)
            if case.lcdm and (out / case.lcdm / "results.json").is_file():
                lcdm = survey.baseline_for_case(case=case, out=out)
        ladder = survey.settings(info=info, case=case, lcdm=lcdm, local=local)
        for name, trial in ladder.items():
            native = likelihood.copy()
            native.update(trial["native"])
            yield f"{label} {name}", native, case.active, info["params"]


def fourier_trial():
    """Read the Fourier scan's N-models input and raise its active caps together."""
    from shared_test_units.fourier_scans import cap_setting, REFERENCE_CAP
    from shared_test_units.suites import nmodels_current_info
    import cocoa_test_utils as u

    example = u.NMODELS_EXAMPLES[0][0]
    info, _ = nmodels_current_info(u=u, example=example)
    native, = info["likelihood"].values()
    keys = (
        "lmax_nonlimber", "nonlimber_lowrank_lmax",
        "nonlimber_lowrank_gg", "nonlimber_lowrank_rank",
    )

    # Match the order of keys to the tuple expected by cap_setting. zip pairs each
    # returned value with its key.
    production = tuple(native[key] for key in keys)
    reference = cap_setting(production=production, cap=REFERENCE_CAP)
    native = dict(native)
    native.update(zip(keys, reference, strict=True))
    active = ("ss", "gs", "gg")
    return f"Fourier cap {REFERENCE_CAP}", native, active, info["params"]


def project_trials(
    project,  # project under Cocoa/projects
    run,  # optional data-vector run folder
):
    """Resolve one project's driver in this process, without importing another survey."""
    tests = project / "tests"
    scripts = tests / "data_vector"
    sys.path.insert(0, str(tests))
    sys.path.insert(0, str(project / "interface"))
    from shared_test_units import survey_reporting as survey_test_settings

    # The survey and w0wa drivers describe different trial sets. yield from forwards
    # each trial from the selected driver.
    if (scripts / "accuracy_run.py").is_file():
        yield from survey_trials(project=project, run=run)
        settings = survey_test_settings.load(project=project)
        if settings.get("bias_fourier_layout"):
            yield fourier_trial()
    elif (scripts / "test_w0wa_accuracy.py").is_file():
        yield from trials(project=project)
    else:
        raise ValueError(
            f"{project.name} has no supported two-point accuracy ladder. "
            "No memory estimate is available for this test suite."
        )


def dataset_dimensions(
    project,  # project whose example paths are relative to Cocoa/
    likelihood,  # resolved likelihood containing path and data_file
):
    """Read the full bin counts and reproduce init_binning_fourier when applicable."""
    from getdist import IniFile

    dataset = project.parents[1] / likelihood["path"] / likelihood["data_file"]
    if not dataset.is_file():
        raise ValueError(f"Missing {dataset}. Activate Cocoa and check the project data.")
    ini = IniFile(str(dataset))
    centers = None

    # Only Fourier datasets need multipole centers. Each bin extends half a log step
    # to either side of its center.
    if "n_cl" in ini.params:
        count = ini.int("n_cl")
        lower = ini.int("l_min")
        upper = ini.int("l_max")
        if count < 1 or not 0 < lower < upper:
            raise ValueError(f"Invalid Fourier bins in {dataset}")
        start = math.log(lower)
        step = (math.log(upper) - start) / count
        centers = [math.exp(start + (i + 0.5) * step) for i in range(count)]
    return ini.int("lens_ntomo"), ini.int("source_ntomo"), centers


def footprint(
    arrays,  # byte counts for one native trial
):
    """Combine retained tables with one simultaneous set of temporary arrays."""
    if not arrays["scratch"]:
        raise ValueError("No optical projection arrays found for this trial")
    retained = sum(arrays["persistent"].values())
    largest = max(arrays["scratch"].values())
    return retained + largest


def inspect_trials(
    project,  # absolute project path
    run,  # optional run folder
):
    """Compare one panel with the peak across the allowed panel counts."""

    counts = {}
    rows = []
    notes = set()
    for label, native, active, params in project_trials(project=project, run=run):
        bias = possible_lens_term(parameters=params, term="B2")
        magnification = possible_lens_term(parameters=params, term="BMAG")
        key = (native["path"], native["data_file"])
        if key not in counts:
            counts[key] = dataset_dimensions(project=project, likelihood=native)
        nlens, nsource, centers = counts[key]
        row = {"label": label, "dataset": key[1]}

        # Magnification can split a lens integral into two panels.
        for panels in (1, 2):
            arrays = estimate(
                native=native, active=active, nlens=nlens, nsource=nsource,
                nonlinear_bias=bias, panels=panels if magnification else 1,
                centers=centers,
            )
            # Halving the allowed group width rounds down. One panel
            # can therefore use slightly more scratch than two panels.
            size = footprint(arrays)
            if panels == 1 or size >= row[1]:
                row["arrays"] = arrays
            row[panels] = max(row.get(1, 0), size)
            notes.update(arrays["notes"])
        rows.append(row)
    if not rows:
        raise ValueError(f"No data-vector settings found for {project.name}")
    return rows, sorted(notes)


def report(
    rows,  # estimated trials, each with one- and two-panel projections
    notes,  # model-specific caveats
    ranks,  # simultaneous ranks on one machine
    budget,  # available bytes
    extra,  # optional allowance per rank, bytes
    details,  # show all settings and the largest arrays
):
    """Print the most demanding trial with every rank at that trial together."""

    # Size the projection budget from the largest complete rank estimate.
    peak = max(rows, key=lambda row: row[2])
    one_panel = max(row[1] for row in rows)
    arrays = peak["arrays"]
    largest = max(arrays["scratch"], key=arrays["scratch"].get)
    print(f"\tLargest projection estimate\t{peak['label']} ({peak['dataset']})")
    tied = [row["label"] for row in rows if row[2] == peak[2]]
    if len(tied) == 2:
        print(f"\tSame estimate\t{tied[1]}")
    elif len(tied) > 2:
        print(f"\tSame estimate\t{tied[1]} ({len(tied)} tied)")
    print(f"\tRetained per rank\t{sum(arrays['persistent'].values()) / GIB:.2f} GiB")
    print(f"\tLargest temporary\t{arrays['scratch'][largest] / GIB:.2f} GiB ({largest})")

    # Account for memory outside the projection arrays before reporting headroom.
    if extra:
        print(f"\tAdditional allowance\t{extra / GIB:.2f} GiB per rank")
    print("\tRanks\tOne panel (GiB)\tMax panels (GiB)\tBudget left (GiB)")

    # Show the budget for each requested rank count under simultaneous peaks.
    for count in ranks:
        low = count * (one_panel + extra)
        high = count * (peak[2] + extra)
        left = budget - high
        warning = "  OVER BUDGET" if left < 0 else ""
        print(f"\t{count:5d}\t{low / GIB:15.2f}\t{high / GIB:16.2f}"
              f"\t{left / GIB:+.2f}{warning}")
    if peak[2] + extra > budget:
        print("Even one rank exceeds this budget in the largest scenario.")
    if peak[2] > one_panel:
        print("With magnification, one split bin pads the whole table to two panels.")
    else:
        print("A second panel does not raise the largest estimate.")
    print("Projection arrays only. All ranks are assumed to peak together.")
    print("The budget left is for everything outside these arrays.")
    print("Allow extra RAM for CAMB, Python, FFTW, FAST-PT, optional halo")
    print("and velocity terms, cross-bin clustering scratch space, per-thread")
    print("storage, other tables and other stages.")
    for note in notes:
        print(f"\t{note}")
    if details:
        print("\tPer rank (GiB)\tSetting")
        for row in rows:
            print(f"\t{row[2] / GIB:.3f}\t{row['label']}")
        print("\tLargest setting, by allocation (GiB)")
        for group in ("persistent", "scratch"):
            for name, size in arrays[group].items():
                print(f"\t{size / GIB:.3f}\t{group} {name}")


def main():
    """Read only the project inputs. No MPI launch, model evaluation or output file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("project", type=Path, help="project folder under Cocoa/projects")
    parser.add_argument(
        "--ranks", nargs="+", type=int, default=[1, 2],
        help="simultaneous ranks per host to compare (default 1 and 2)",
    )
    parser.add_argument(
        "--memory-gib", type=float, help="node budget instead of Slurm or available RAM",
    )
    parser.add_argument(
        "--extra-gib-per-rank", type=float, default=0,
        help="extra GiB per rank for other allocations",
    )
    parser.add_argument(
        "--run", type=Path, help="read working YAMLs and available survey selections",
    )
    parser.add_argument(
        "--details", action="store_true", help="list trial sizes and the largest arrays",
    )
    args = parser.parse_args()
    project = args.project.resolve()
    if not (project / "tests/data_vector").is_dir():
        parser.error(f"Expected a Cocoa project with tests/data_vector. Got {project}.")
    if min(args.ranks) < 1:
        parser.error("--ranks requires positive integers")
    if not math.isfinite(args.extra_gib_per_rank) or args.extra_gib_per_rank < 0:
        parser.error("--extra-gib-per-rank requires a finite, nonnegative number")
    run = None
    if args.run:
        run = args.run.resolve()
        runs = chains_root(project) / "data_vector_tests"
        if not (run / "yamls").is_dir() or not run.is_relative_to(runs):
            parser.error(f"--run must contain a yamls folder under {runs}")
        os.environ["COCOA_TEST_YAMLS"] = str(run / "yamls")
        os.environ["COCOA_TEST_RUN"] = str(run)
    else:
        os.environ.pop("COCOA_TEST_YAMLS", None)
        os.environ.pop("COCOA_TEST_RUN", None)
    os.environ["COBAYA_NOMPI"] = "1"
    try:
        budget, source = memory_budget(requested=args.memory_gib, environment=os.environ)
        # Some native dependencies announce optional packages during import.
        with redirect_stdout(io.StringIO()):
            rows, notes = inspect_trials(project=project, run=run)
    except (ImportError, OSError, KeyError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"{project.name}   {len(rows)} settings   {budget / GIB:.2f} GiB {source}")
    if run is not None:
        print(f"\tInputs\t{run.name} working YAMLs and available selections")
    else:
        print("\tInputs\tProject defaults before run-specific selections")
    report(rows=rows, notes=notes, ranks=args.ranks, budget=budget,
           extra=int(args.extra_gib_per_rank * GIB), details=args.details)
    return 0


# Rescore a timed broad-tail diagnosis against finer native quadrature.
#
# How to read this module
# -----------------------
# Start with refine: it takes a saved diagnosis and measures a stricter local
# grid at the same points. measure_accuracy_only evaluates a validation grid
# without timing; the timed reference is always measured afresh so cost
# ratios share one denominator. Read reference-store lookup and cache keys
# only when tracing reuse. A target vector is the stricter prediction that
# a candidate's covariance-weighted error is measured against.
#
# Retain saved target vectors and their timings. Measure a high-controls
# local-grid reference and an independently finer validation grid at the same
# target and timing points. The configurations themselves, the native
# baseline included, come from the saved diagnosis.
#
# The finer validation grids (local x2 and, when the first reference does
# not stabilize, local x4 of the timed reference factor) serve only as the
# finer check, which reads no timing. Their target vectors come from the
# project's reference store (shared_test_units.reference_store) when an
# entry with the same key exists: the likelihood, the full resolved setting,
# the target point and the computation identity. Otherwise they are measured
# and written into the store. The timed reference itself is always measured
# with the fine CAMB angular setting, including when its native grid is promoted.
# --recompute-references measures every finer grid again.


LOCAL = ("integration_accuracy_ss", "integration_accuracy_gs", "integration_accuracy_gg")


def _digest(path):
    """Return a SHA-256 byte fingerprint for a saved measurement receipt.

    The receipt uses this value to reject inputs changed since the
    measurement, even when the file name is the same.
    """
    return sha256(path.read_bytes()).hexdigest()


def _measurement_cache_key(
    key,  # numerical configuration name
    target_only,  # whether the target was measured without changing-point costs
):
    """Give target-only and timed measurements separate cache identities."""
    if target_only:
        return f"{key}_target_only"
    return key


def _has_reference_timings(
    reference,  # target vector, controls, wall times and native times
):
    """Check whether a reference has the full changing-point timing sequence."""
    from .accuracy_and_grid import TIMING_COUNT

    wall = reference[2]
    native = reference[3]
    return (wall is not None and native is not None and
            len(wall) == TIMING_COUNT and len(native) == TIMING_COUNT)


def _result(
    vector,  # target theory vector from one measured configuration
    metric,  # masked survey precision matrix
    reference,  # target vector from the chosen high-controls reference
    readback,  # actual numerical controls adopted by the model
    elapsed,  # enclosing CAMB plus CosmoLike wall times, one per timing point
    survey,  # CosmoLike component times from the same evaluations
):
    """Score one target and retain its exclusive timing pairs."""
    import numpy as np
    from .accuracy_and_grid import TIMING_COUNT

    residual = vector - reference
    distance = float(residual @ metric @ residual)
    if not np.isfinite(distance) or distance < 0:
        raise ValueError(f"Invalid prediction distance {distance}")

    # The native calculation is inside the wall timer. Matching array lengths ensure
    # each comparison uses the same evaluation.
    wall = np.asarray(elapsed, dtype=float)
    native = np.asarray(survey, dtype=float)
    count = (TIMING_COUNT,)
    if wall.shape != count or native.shape != count or not np.all(wall > native):
        raise ValueError("The enclosing wall times must exceed native component times")
    return {
        "delta_chi2": distance,
        "actual_controls": readback,
        "wall_seconds": wall.tolist(),
        "likelihood_seconds": native.tolist(),
        "mean_wall_seconds": float(wall.mean()),
        "mean_likelihood_seconds": float(native.mean()),
    }


def _diagnostic_local_controls(
    high,  # the completed fine reference overrides
    local_keys,  # native rules at the shared multiplier
    factor,  # multiplier of each native integration grid
    ultra,  # whether to raise the CAMB angular sampling for the stability check
):
    """Copy the reference controls for one local grid and CAMB angular setting.

    Arguments:
      high       = fine reference overrides for the likelihood and CAMB.
      local_keys = tuple of native integration controls.
      factor     = common multiplier for those native controls.
      ultra      = use the finer CAMB angular floor for an independent check.

    Returns:
      Numerical overrides applied to the ordinary model for this evaluation.
    """
    change = deepcopy(high)
    for key in local_keys:
        change["likelihood"][key] = float(factor)
    if ultra:
        angular = change["camb"]["lAccuracyBoost"]
        change["camb"]["lAccuracyBoost"] = max(angular, CAMB_ANGULAR_ULTRA)
    return change


def measure_accuracy_only(
    u,  # project interface that owns the point bank and model builder
    args,  # parsed seed, local factor, optional custom inputs and output path
):
    """Save one high-controls target vector, at any thread count, without timings."""

    import numpy as np
    from .accuracy_and_grid import (
        _local_keys,
        _measure,
        _read_inputs,
        diagnostic_computation_identity,
    )
    from .freeze import configure_nmodels_threads

    # Reject a local refinement that cannot serve as the accuracy reference.
    factor = args.reference_only_local
    if not np.isfinite(factor) or factor < 4:
        raise ValueError("Accuracy-only local factor must be finite and at least 4")
    info, like, target, _, cases, label, hashes, _, _ = _read_inputs(
        u=u, args=args,
    )
    local_keys = _local_keys(u=u)

    high = _diagnostic_local_controls(
        high=cases["reference"],
        local_keys=local_keys,
        factor=factor,
        ultra=args.reference_only_ultra,
    )
    if int(high["likelihood"]["integration_accuracy"]) < 7:
        raise ValueError("Accuracy-only reference requires native level at least 7")
    print(json.dumps({
        "point": label,
        "input_sha256": hashes,
        "high_controls": high,
        "omp_threads": int(u._cct.REQUIRED_OMP_THREADS),
        "blas_threads": 1,
    }, indent=2), flush=True)

    # A dry run reports resolved inputs before model construction or output writes.
    if args.dry_run:
        return
    configure_nmodels_threads(u=u)
    threads = int(u._cct.REQUIRED_OMP_THREADS)
    if threads == 1 and os.environ.get("COCOA_ACCURACY_ONLY_SINGLE_THREAD") != "1":
        raise ValueError("Single-thread reference mode was not enabled before project import")

    # Evaluate the copied high-accuracy configuration at the fixed target.
    trial = deepcopy(info)
    trial["likelihood"][like].update(high["likelihood"])
    trial["theory"]["camb"]["extra_args"].update(high["camb"])
    with chdir(os.environ["ROOTDIR"]):
        vector, metric, readback, elapsed, survey = _measure(
            u=u, info=trial, like_name=like, target=target, timing=[],
            precision=None, threads=threads,
        )
    if elapsed or survey or not np.isfinite(vector).all() or not np.isfinite(metric).all():
        raise ValueError("Accuracy-only reference has invalid vector or timing output")

    # Write the vector and precision together so later scores use one reference.
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "reference.npz", vector=vector, precision=metric)
    (out / "reference.json").write_text(json.dumps({
        "point_label": label,
        "target": target,
        "likelihood": like,
        "input_sha256": hashes,
        "computation_identity": diagnostic_computation_identity(u=u),
        "high_controls": high,
        "actual_controls": readback,
        "omp_threads": threads,
        "blas_threads": 1,
        "local_factor": factor,
        "timings_measured": False,
    }, indent=2) + "\n")
    print(f"Saved accuracy-only local×{factor:g} reference in {out}", flush=True)


def refine(
    u,  # project interface that builds the native survey model
    args,  # parsed CLI inputs, including --seed and --refine-from
):
    """Verify and rescore a saved diagnosis; resume verified reference measurements."""
    # Only the timing study needs the model and array libraries. The memory
    # estimate must also work before a user has built a survey interface.
    import numpy as np
    from . import reference_store
    from .accuracy_and_grid import (
        _check_rank_errors,
        _check_root_error,
        _diagnostic_grid_digest,
        _local_keys,
        _measure_cases,
        _read_inputs,
        _validate_points,
        diagnostic_computation_identity,
        plot_diagnostic,
    )
    from .common import require_timing_threads
    from .freeze import configure_nmodels_threads

    local_keys = _local_keys(u=u)
    mpi_comm = args.mpi_comm
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    old_dir = args.refine_from.resolve()
    out = args.output.resolve()
    if old_dir == out or old_dir in out.parents:
        raise ValueError("The refined output must be separate from the original diagnosis")
    old_path = old_dir / "diagnostic.json"
    vectors_path = old_dir / "vectors.npz"
    old = json.loads(old_path.read_text())
    if old["limit"] != float(u.CHI2_TOLERANCE):
        raise ValueError("Saved tolerance differs from the current project tolerance")
    with np.load(vectors_path, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        vectors = {name: value.copy() for name, value in zip(names, saved["vectors"], strict=True)}
        metric = saved["precision"].copy()
    if names != list(old["results"]) or names != list(old["case_overrides"]):
        raise ValueError("Saved vector, result, and case orders differ")
    input_args = argparse.Namespace(
        config=args.config,
        point=args.point,
        timing_points=args.timing_points,
        seed=args.seed,
        reference_overrides=args.reference_overrides,
        native_selection=args.native_selection,
    )
    info, like, target, _, cases, label, _, saved_score, native_choice = _read_inputs(
        u=u, args=input_args,
    )
    # The refinement computes from the record itself: its target, its
    # timing points, its cases and its tolerance (checked above). The
    # input-file digests (old["input_sha256"]) are receipts: a yaml
    # comment or a redrawn point table changes them without changing
    # what is measured here. The computation identity gates the code.
    identity = diagnostic_computation_identity(u=u)
    if old.get("computation_identity") != identity:
        raise ValueError(
            "The saved diagnosis has another computation identity (CosmoLike, "
            "Cobaya, CAMB, likelihood or data sources), or none; rerun the diagnosis.",
        )
    if (target != old["target"] or cases != old["case_overrides"] or
            label != old["point_label"] or like != old["likelihood"] or
            native_choice != old.get("native_scan_choice")):
        raise ValueError(
            "Saved diagnostic target, cases, native selection or likelihood "
            "differ from today's",
        )
    grid_digest = _diagnostic_grid_digest(u=u, cases=cases, seed=args.seed)
    if old.get("grid_sha256") != grid_digest:
        raise ValueError("Saved grid settings differ; rerun the base diagnosis.")
    ordinary_angular = info["theory"]["camb"]["extra_args"]["lAccuracyBoost"]
    for name, changes in cases.items():
        angular = changes.get("camb", {}).get("lAccuracyBoost", ordinary_angular)
        if old["results"][name]["actual_controls"].get("lAccuracyBoost") != angular:
            raise ValueError(
                f"Saved diagnosis lacks matching CAMB angular readback for {name}."
            )
    timing = old["timing_points"]
    _validate_points(info=info, like=like, target=target, timing=timing)
    if saved_score != old["archived_ordinary_distance"]:
        raise ValueError("Archived ordinary score changed")
    native_table = args.native_selection.resolve()
    normal_likelihood = info["likelihood"][like]
    high = deepcopy(cases["reference"])
    if abs(int(high["likelihood"]["integration_accuracy"])) < 7:
        raise ValueError("Refined cost reference requires |native integration level| ≥ 7")
    base_local = max(
        float(high["likelihood"].get(key, normal_likelihood[key])) for key in local_keys
    )
    first_factor = max(4.0, 2.0 * base_local)
    configured_anchor = getattr(u, "ACCURACY_DIAGNOSTIC_ANCHOR_LOCAL_FACTOR", None)
    if configured_anchor is not None:
        if (isinstance(configured_anchor, bool) or
                not isinstance(configured_anchor, (int, float)) or
                not np.isfinite(configured_anchor) or configured_anchor < max(4.0, base_local)):
            raise ValueError(
                "ACCURACY_DIAGNOSTIC_ANCHOR_LOCAL_FACTOR must be finite and "
                "at least 4 and every ordinary local factor"
            )
        first_factor = float(configured_anchor)
    def high_local(
        factor,  # common local multiplier for every active native integration rule
        ultra=True,  # use the angular setting of the independent stability check
    ):
        """Specify both the native grid and the angular resolution."""
        return _diagnostic_local_controls(
            high=high,
            local_keys=local_keys,
            factor=factor,
            ultra=ultra,
        )
    configured_finer = getattr(u, "ACCURACY_DIAGNOSTIC_FINER_LOCAL_FACTOR", None)
    if configured_finer is not None:
        if (isinstance(configured_finer, bool) or
                not isinstance(configured_finer, (int, float)) or
                not np.isfinite(configured_finer) or
                not first_factor < configured_finer <= 2.0 * first_factor):
            raise ValueError(
                "ACCURACY_DIAGNOSTIC_FINER_LOCAL_FACTOR must exceed the timed "
                "reference factor by at most 2×"
            )
        configured_finer = float(configured_finer)
    external_finer = args.accuracy_only_finer is not None
    def read_accuracy_only(
        directory,  # directory containing target-only vector and provenance
        expected_factor,  # local multiplier required by this refinement stage
    ):
        """Load an externally computed target-only reference vector.

        The saved provenance must name this same diagnosis: the
        computation identity, target, likelihood, point, controls and
        local factor are compared, and a timed record is refused (a
        target-only vector must come from an untimed run). The vector
        must be finite and match the candidate shape.

        Returns:
          a measurement tuple (vector, actual controls, no timings), the
          file-digest receipt, and the saved metadata dictionary.
        """
        metadata = directory.resolve() / "reference.json"
        arrays = directory.resolve() / "reference.npz"
        saved = json.loads(metadata.read_text())
        expected_controls = high_local(
            expected_factor, ultra=first_factor < expected_factor,
        )
        # saved["input_sha256"] is a receipt; the computation identity
        # and the target, controls and factor are compared
        if (saved.get("computation_identity") != identity or saved["target"] != target or
                saved["likelihood"] != like or saved["point_label"] != label or
                saved["high_controls"] != expected_controls or
                saved["actual_controls"].get("lAccuracyBoost") !=
                expected_controls["camb"]["lAccuracyBoost"] or
                saved["local_factor"] != expected_factor or
                saved["blas_threads"] != 1 or
                saved["timings_measured"]):
            raise ValueError(f"Accuracy-only reference differs from the saved diagnosis: {directory}")
        with np.load(arrays, allow_pickle=False) as z:
            vector = z["vector"].copy()
            np.testing.assert_array_equal(z["precision"], metric)
        if vector.shape != next(iter(vectors.values())).shape or not np.isfinite(vector).all():
            raise ValueError(f"Invalid accuracy-only reference vector: {directory}")
        source = {"metadata_sha256": _digest(metadata), "vector_sha256": _digest(arrays)}
        return (vector, saved["actual_controls"], None, None), source, saved
    if external_finer:
        finer_metadata = json.loads((args.accuracy_only_finer.resolve() / "reference.json").read_text())
        second_factor = float(finer_metadata["local_factor"])
        if configured_finer is not None and second_factor != configured_finer:
            raise ValueError("Accuracy-only finer factor differs from the configured finer factor")
        if not first_factor < second_factor <= 2.0 * first_factor:
            raise ValueError("Accuracy-only finer factor must exceed the timed reference by at most 2×")
        anchor, anchor_hashes, anchor_metadata = read_accuracy_only(
            args.accuracy_only_anchor, first_factor,
        )
        external_second, finer_hashes, finer_metadata = read_accuracy_only(
            args.accuracy_only_finer, second_factor,
        )
        # accuracy only: the two grids may use different thread counts
        accuracy_only_threads = finer_metadata["omp_threads"]
    else:
        second_factor = 2.0 * first_factor
        if configured_finer is not None:
            second_factor = configured_finer
    unverified = args.unverified_reference
    third_factor = 2.0 * second_factor
    # the finer grids come from the reference store when it holds them;
    # an accuracy-only finer reference or an unverified run uses none
    use_store = not unverified and not external_finer
    baseline_name = native_choice["case_name"]
    if root:
        print(json.dumps({
            "point": label,
            "native_scan_choice": native_choice,
            "reference_start": high_local(first_factor, ultra=False),
            "reference_stability_check": None if unverified else high_local(second_factor),
            "accuracy_only_finer": external_finer,
            "unverified_reference": unverified,
        }, indent=2), flush=True)
    if args.dry_run:
        return

    cache_dir = out / "measurements"
    error = None
    if root:
        try:
            out.mkdir(parents=True, exist_ok=True)
            cache_dir.mkdir(exist_ok=True)
            (out / "complete.rc").unlink(missing_ok=True)
        except Exception as exc:
            error = f"Cannot prepare refinement output {out}: {type(exc).__name__}: {exc}"
    _check_root_error(mpi_comm=mpi_comm, error=error)
    error = None
    try:
        # a cached measurement is reused only for the same computation,
        # original record, vectors and native selection
        fingerprint = {
            "computation_identity": identity,
            "original_record_sha256": _digest(old_path),
            "original_vectors_sha256": _digest(vectors_path),
            "native_selection_sha256": _digest(native_table),
        }
        configure_nmodels_threads(u=u)
        # the refinement times the reference, so it runs at the timing
        # count, the count of the timed diagnosis it extends
        threads = int(u._cct.REQUIRED_OMP_THREADS)
        require_timing_threads(threads=threads)
        if old["omp_threads"] != threads or old["blas_threads"] != 1:
            raise ValueError(
                f"The diagnosis was timed with {old['omp_threads']} OpenMP and "
                f"{old['blas_threads']} BLAS threads, this run uses {threads} and 1: "
                "timings of different thread counts do not mix; repeat the diagnosis")
    except Exception as exc:
        error = f"Cannot configure refinement threads: {type(exc).__name__}: {exc}"
    _check_rank_errors(mpi_comm=mpi_comm, error=error)

    available = {}
    store = None
    error = None
    if root and use_store:
        try:
            store = reference_store.open_store(
                tests_dir=u.TESTS_DIR,
                producer=os.path.abspath(sys.argv[0]),
                recompute=args.recompute_references,
            )
        except Exception as exc:
            error = f"Cannot open the reference store: {type(exc).__name__}: {exc}"
    _check_root_error(mpi_comm=mpi_comm, error=error)
    # stored grids computed with other sources, by key digest (rank 0). A
    # finer grid has one row, so its row check is the measurement itself:
    # the grid is measured, and store_finer compares it with the stored row
    pending_checks = {}

    def lookup_finer(
        factor,  # common local multiplier of the finer grid
    ):
        """Look up the target vector of a finer grid on rank 0; share the answer.

        Returns:
          (key, entry): the store key and the stored entry, or (key, None)
          when the grid is measured in this run (also when its row check
          is pending); (None, None) on the other ranks' key and when no
          store is used.
        """

        # Only rank zero touches the reference store; other ranks receive its decision.
        key = None
        entry = None
        error = None
        if root and store is not None:
            try:
                trial = deepcopy(info)
                change = high_local(factor)
                trial["likelihood"][like].update(change["likelihood"])
                trial["theory"]["camb"]["extra_args"].update(change["camb"])
                key = reference_store.reference_key(
                    context=store,
                    name=f"accuracy_diagnostic/{like}/reference_local{factor:g}",
                    setting={
                        "likelihood": trial["likelihood"][like],
                        "camb": trial["theory"]["camb"]["extra_args"],
                    },
                    points=[target],
                    physics_sha256=reference_store.physics_digest(
                        info=info,
                        cocoa_root=store["cocoa_root"],
                    ),
                )

                # A pending row check is treated as a cache miss until it is verified.
                entry = reference_store.lookup(
                    context=store,
                    key=key,
                    check=True,
                )
                print(f"Finer grid local×{factor:g}: reference store: {key['reason']}",
                      flush=True)
                if entry is not None and entry["check_pending"]:
                    pending_checks[key["key_sha256"]] = entry
                    entry = None
                if entry is not None:
                    reference_store.check_entry(
                        entry=entry,
                        precision=metric,
                        mask=reference_store.mask_from_precision(precision=metric),
                        count=1,
                    )
            except Exception as exc:
                error = f"Reference store lookup failed: {type(exc).__name__}: {exc}"

        # Share root lookup failures before broadcasting any cached vector.
        _check_root_error(mpi_comm=mpi_comm, error=error)
        if mpi_comm is not None:
            entry = mpi_comm.bcast(entry, root=0)
        return key, entry

    def store_finer(
        key,  # lookup_finer key of the grid
        result,  # (vector, readback, wall, native) of the measured grid
    ):
        """Write a measured finer grid into the reference store (rank 0).

        A grid whose stored entry waited for its row check is compared
        with that entry first; when they agree the check is recorded and
        the stored entry stays.
        """
        if root and store is not None:
            entry = pending_checks.pop(key["key_sha256"], None)
            if entry is not None:

                def measured_row(
                    row,  # the only row of a finer grid, 0
                ):
                    """Return the measured target vector (n_data,)."""
                    return np.asarray(result[0], dtype=float)

                passed = reference_store.check_stored_row(
                    context=store,
                    key=key,
                    entry=entry,
                    precision=metric,
                    evaluate_row=measured_row,
                )
                print(f"Finer grid {key['name']}: reference store: {key['reason']}",
                      flush=True)
                if passed:
                    return

            # If the stored row failed validation, keep the new measurement. The extra
            # axis in [None, :] makes a one-row matrix.
            reference_store.save(
                context=store,
                key=key,
                vectors=np.asarray(result[0], dtype=float)[None, :],
                precision=metric,
                mask=reference_store.mask_from_precision(precision=metric),
            )

    def measure_many(requested, target_only_keys=()):
        """Broadcast cache status, measure missing cases, and share verified results."""

        # Separate verified cache hits from cases still requiring model evaluation.
        pending = None
        pending_target_only = set()
        complete = {}
        error = None

        # Root validates both cache files and their input fingerprints before reuse.
        if root:
            try:
                pending = {}
                for key, changes in requested.items():
                    target_only = key in target_only_keys
                    cache_key = _measurement_cache_key(
                        key=key, target_only=target_only,
                    )
                    data = cache_dir / f"{cache_key}.npz"
                    meta = cache_dir / f"{cache_key}.json"
                    if data.exists() or meta.exists():
                        if not (data.is_file() and meta.is_file()):
                            raise ValueError(f"Incomplete cached measurement {cache_key}")
                        saved_meta = json.loads(meta.read_text())
                        if (saved_meta["fingerprint"] != fingerprint or
                                saved_meta["changes"] != changes or
                                saved_meta.get("timings_measured", True) == target_only):
                            raise ValueError(
                                f"Cached measurement {cache_key} has different inputs"
                            )
                        angular = changes["camb"]["lAccuracyBoost"]
                        if saved_meta["readback"].get("lAccuracyBoost") != angular:
                            raise ValueError(
                                f"Cached measurement {cache_key} lacks matching "
                                "CAMB angular readback"
                            )
                        expected_count = 0 if target_only else len(timing)
                        if (len(saved_meta["wall"]) != expected_count or
                                len(saved_meta["native"]) != expected_count):
                            raise ValueError(
                                f"Cached measurement {cache_key} has incomplete timing"
                            )
                        with np.load(data, allow_pickle=False) as saved:
                            vector = saved["vector"].copy()
                        complete[cache_key] = (
                            vector,
                            saved_meta["readback"],
                            saved_meta["wall"],
                            saved_meta["native"],
                        )
                    else:
                        pending[cache_key] = changes
                        if target_only:
                            pending_target_only.add(cache_key)
            except Exception as exc:
                error = f"Cannot read refinement cache: {type(exc).__name__}: {exc}"
        _check_root_error(mpi_comm=mpi_comm, error=error)

        # All ranks must receive the same missing-case list before evaluation.
        if mpi_comm is not None:
            pending = mpi_comm.bcast(pending, root=0)
            pending_target_only = mpi_comm.bcast(pending_target_only, root=0)

        # Evaluate only cases that were absent from the verified cache.
        if pending:
            measured, actual_metric = _measure_cases(
                u=u,
                info=info,
                like=like,
                target=target,
                timing=timing,
                cases=pending,
                threads=threads,
                precision=metric,
                mpi_comm=mpi_comm,
                target_only_cases=pending_target_only,
            )
            error = None
            if root:
                try:

                    # A new vector is stored only with the original masked precision.
                    np.testing.assert_array_equal(actual_metric, metric)
                    for key, result in measured.items():
                        vector, readback, wall, native_time = result
                        data = cache_dir / f"{key}.npz"
                        meta = cache_dir / f"{key}.json"
                        temporary = data.with_suffix(".npz.tmp")
                        with temporary.open("wb") as stream:
                            np.savez_compressed(stream, vector=vector)
                        temporary.replace(data)
                        temporary = meta.with_suffix(".json.tmp")
                        temporary.write_text(json.dumps({
                            "fingerprint": fingerprint,
                            "changes": pending[key],
                            "readback": readback,
                            "wall": wall,
                            "native": native_time,
                            "timings_measured": key not in pending_target_only,
                            "mpi_ranks": 1 if mpi_comm is None else mpi_comm.Get_size(),
                        }, indent=2) + "\n")
                        temporary.replace(meta)
                        complete[key] = result
                except Exception as exc:
                    error = f"Cannot save refinement cache: {type(exc).__name__}: {exc}"
            _check_root_error(mpi_comm=mpi_comm, error=error)
        if mpi_comm is not None:
            complete = mpi_comm.bcast(complete, root=0)

        # Share completed records after root has finished all file writes.
        available.update(complete)

    def measure(
        key,  # cache name for this exact numerical configuration
        changes,  # numerical overrides applied to the ordinary model
        target_only=False,  # return only the stability vector, without costs
    ):
        """Return a verified cached result or collectively measure the missing case."""
        cache_key = _measurement_cache_key(key=key, target_only=target_only)
        if cache_key not in available:
            requested_target_only = (key,) if target_only else ()
            measure_many({key: changes}, target_only_keys=requested_target_only)
        return available[cache_key]

    second_key = None
    second_entry = None
    if use_store:
        second_key, second_entry = lookup_finer(second_factor)
    first_name = f"reference_local{first_factor:g}"
    first_controls = high_local(first_factor, ultra=False)
    independent = {first_name: first_controls}
    independent_target_only = ()
    if use_store and second_entry is None:
        independent[f"reference_local{second_factor:g}"] = high_local(second_factor)
        if getattr(u, "PAIRED_COST_DIAGNOSTIC", False):
            independent_target_only = (f"reference_local{second_factor:g}",)
    measure_many(independent, target_only_keys=independent_target_only)

    first_reference = measure(first_name, first_controls)
    if unverified:
        second_reference = None
    elif external_finer:
        second_reference = external_second
    elif second_entry is not None:
        # a stored finer grid: its vector, without readback or timings
        second_reference = (second_entry["vectors"][0], None, None, None)
    else:
        second_reference = measure(
            f"reference_local{second_factor:g}",
            high_local(second_factor),
            target_only=bool(independent_target_only),
        )
        store_finer(key=second_key, result=second_reference)
    def distance(
        a,  # first masked target theory vector
        b,  # second masked target theory vector in the same data convention
    ):
        """Score the prediction distance residual^T C^-1 residual.

        A nonfinite or negative value means a broken vector or metric
        and stops the diagnosis.
        """
        residual = a - b
        value = float(residual @ metric @ residual)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"Invalid reference or candidate distance {value}")
        return value
    first_drift = None if unverified else distance(first_reference[0], second_reference[0])
    cross_thread_drift = None
    if external_finer:
        cross_thread_drift = distance(first_reference[0], anchor[0])
        if cross_thread_drift >= 1e-8:
            raise RuntimeError(
                f"The local×{first_factor:g} vectors at {threads} and "
                f"{anchor_metadata['omp_threads']} threads differ: "
                f"Δχ²={cross_thread_drift:g}"
            )
    if unverified:
        factor = first_factor
        reference = first_reference
        finer = None
        drift = None
    elif first_drift < old["limit"]:
        factor = first_factor
        reference = first_reference
        finer = second_reference
        drift = first_drift
    else:
        if external_finer:
            raise RuntimeError(
                f"Accuracy-only local×{first_factor:g}→×{second_factor:g} "
                f"reference drift {first_drift:g} exceeds {old['limit']:g}"
            )
        third_key, third_entry = lookup_finer(third_factor)
        if third_entry is not None:
            third_reference = (third_entry["vectors"][0], None, None, None)
        else:
            third_reference = measure(
                f"reference_local{third_factor:g}",
                high_local(third_factor),
                target_only=getattr(u, "PAIRED_COST_DIAGNOSTIC", False),
            )
            store_finer(key=third_key, result=third_reference)
        # The promoted native grid still needs a fine CAMB prediction so the
        # stability decision checks the same fine-to-ultra angular step.
        promoted_reference = measure(
            f"reference_local{second_factor:g}_fine",
            high_local(second_factor, ultra=False),
        )
        second_drift = distance(promoted_reference[0], third_reference[0])
        if second_drift >= old["limit"]:
            raise RuntimeError(
                "Broad-tail reference did not stabilize: "
                f"local {first_factor:g}→{second_factor:g} {first_drift:g}, "
                f"{second_factor:g}→{third_factor:g} {second_drift:g}"
            )
        factor = second_factor
        reference = promoted_reference
        finer = third_reference
        drift = second_drift
    finer_factor = None
    finer_camb = None
    reference_controls = high_local(factor, ultra=False)
    reference_camb = reference_controls["camb"]
    if not unverified:
        finer_factor = second_factor
        if factor != first_factor:
            finer_factor = third_factor
        finer_camb = high_local(finer_factor)["camb"]
    if root and unverified:
        print(f"Reference local×{factor:g}; independent finer-grid convergence unverified", flush=True)
    elif root:
        if external_finer:
            method = f"accuracy-only at {accuracy_only_threads} OMP"
        elif _has_reference_timings(reference=finer):
            method = f"timed at {threads} OMP"
        else:
            method = f"target-only at {threads} OMP"
        print(
            f"Reference local×{factor:g} stability Δχ²={drift:.6g}; "
            f"finer local×{finer_factor:g} {method}; CAMB lAccuracyBoost "
            f"{reference_camb['lAccuracyBoost']:g}→{finer_camb['lAccuracyBoost']:g}",
            flush=True,
        )

    if not root:
        return

    # Every saved configuration is rescored against the refined reference;
    # the saved local x1 reference survives only as its distance
    # (reference_refinement.previous_local1_to_local4_delta_chi2).
    new_cases = {}
    new_vectors = {}
    old_results = old["results"]
    new_results = {}
    for name in names:
        if name == "reference":
            continue
        new_cases[name] = cases[name]
        new_vectors[name] = vectors[name]
        old_measurement = old_results[name]
        new_results[name] = _result(
            vectors[name], metric, reference[0],
            old_measurement["actual_controls"],
            old_measurement["wall_seconds"], old_measurement["likelihood_seconds"],
        )
    new_cases["reference"] = reference_controls
    new_vectors["reference"] = reference[0]
    new_results["reference"] = _result(
        reference[0], metric, reference[0], *reference[1:],
    )
    if finer is not None:
        for name, vector in new_vectors.items():
            new_results[name]["delta_chi2_finer"] = distance(vector, finer[0])
    record = deepcopy(old)
    record["refinement_mpi_ranks"] = 1 if mpi_comm is None else mpi_comm.Get_size()
    record["case_overrides"] = new_cases
    record["results"] = new_results
    record["archived_ordinary_distance_original_reference"] = record.pop("archived_ordinary_distance")
    record["reference_status"] = "unverified" if unverified else "validated"
    if unverified:
        record["reference_note"] = (
            f"high controls, level {high['likelihood']['integration_accuracy']:g}, "
            f"local ×{factor:g}, CAMB lAccuracyBoost "
            f"{reference_camb['lAccuracyBoost']:g} "
            "(provisional)"
        )
    else:
        method = f"accuracy-only at {accuracy_only_threads} OMP" if external_finer else "check"
        record["reference_note"] = (
            f"high controls, level {high['likelihood']['integration_accuracy']:g}, "
            f"local ×{factor:g}; finer local ×{finer_factor:g} {method}; "
            f"CAMB lAccuracyBoost {reference_camb['lAccuracyBoost']:g}"
            f"→{finer_camb['lAccuracyBoost']:g}"
        )
    record["reference_refinement"] = {
        "first_local_factor": first_factor,
        "second_local_factor": None if unverified else second_factor,
        "local_factor": factor,
        "finer_local_factor": finer_factor,
        "delta_chi2": drift,
        "first_to_second_delta_chi2": first_drift,
        "finer_camb": finer_camb,
        "finer_readback": None if unverified else finer[1],
        "node_count_per_rule": ceil(8192 * factor),
        "finer_node_count_per_rule": None if unverified else ceil(8192 * finer_factor),
        "finer_omp_threads": None if unverified else accuracy_only_threads if external_finer else threads,
        "finer_timing_measured": not unverified and _has_reference_timings(
            reference=finer,
        ),
        "cross_thread_anchor_delta_chi2": cross_thread_drift,
        "previous_local1_to_local4_delta_chi2": distance(vectors["reference"], reference[0]),
        "converged": not unverified,
    }
    if external_finer:
        record["reference_refinement"]["accuracy_only_sha256"] = {
            "anchor": anchor_hashes,
            "finer": finer_hashes,
        }
    record["reprocessing_sha256"] = fingerprint
    # every reference-store entry of the finer grids, reused or written
    record["reference_store"] = [] if store is None else store["used"]
    if unverified:
        passed = []
        record["discordant_reference_verdicts"] = None
        record["provisional_below_threshold"] = [
            name for name, result in new_results.items()
            if name != "reference" and result["delta_chi2"] < record["limit"]
        ]
    else:
        passed = [name for name, result in new_results.items()
                  if name != "reference" and result["delta_chi2"] < record["limit"]
                  and result["delta_chi2_finer"] < record["limit"]]
        record["discordant_reference_verdicts"] = [
            name for name, result in new_results.items() if name != "reference" and
            ((result["delta_chi2"] < record["limit"]) !=
             (result["delta_chi2_finer"] < record["limit"]))
        ]
    record["qualified_by_wall_time"] = sorted(
        passed, key=lambda name: new_results[name]["mean_wall_seconds"]
    )
    record["qualified_by_likelihood_time"] = sorted(
        passed, key=lambda name: new_results[name]["mean_likelihood_seconds"]
    )
    temporary_vectors = out / "vectors.partial.npz"
    np.savez_compressed(
        temporary_vectors, names=list(new_cases),
        vectors=np.vstack([new_vectors[name] for name in new_cases]),
        precision=metric,
    )
    temporary_vectors.replace(out / "vectors.npz")
    if finer is not None:
        temporary_stability = out / "reference_stability.partial.npz"
        np.savez_compressed(temporary_stability, finer_vector=finer[0])
        temporary_stability.replace(out / "reference_stability.npz")
    temporary_record = out / "diagnostic.partial.json"
    temporary_record.write_text(json.dumps(record, indent=2) + "\n")
    temporary_record.replace(out / "diagnostic.json")
    plot_diagnostic(out)
    (out / "complete.rc").write_text("0\n")
    if unverified:
        print(
            f"Finished provisional local×{factor:g} reference; "
            f"baseline {baseline_name}, "
            f"distance={new_results[baseline_name]['delta_chi2']:.6g}; "
            "no independent finer-grid pass verdict",
            flush=True,
        )
    else:
        print(f"Finished reference local×{factor:g}, drift={drift:.6g}, "
              f"baseline {baseline_name}, "
              f"distances=({new_results[baseline_name]['delta_chi2']:.6g}, "
              f"{new_results[baseline_name]['delta_chi2_finer']:.6g}), "
              f"discordant={record['discordant_reference_verdicts']}", flush=True)
