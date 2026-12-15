"""Compare survey accuracy profiles with fixed derivatives and shared noise.

The survey supplies the endpoint choices. This module resolves their
numerical grids and writes advisory comparisons. Production covariance
defaults and the likelihood's covariance file stay untouched.
"""

import json

import numpy as np

from .covariance_metrics import metric_shifts


NAMES = ("mcmc", "midpoint", "postprocessing")
HALO = ("halo_128", "halo_256")


def trial_names(records):
    """Order the three profiles and any additional halo trials.

    Arguments:
      records = mapping keyed by trial name.
    Returns:
      Tuple of three or five names in reporting order.
    Raises:
      ValueError if a profile is missing, the halo pair is incomplete
      or a name is unknown.
    """
    if set(records) == set(NAMES):
        return NAMES
    if set(records) == set(NAMES + HALO):
        return NAMES + HALO
    raise ValueError(f"Incomplete covariance profile set: {list(records)}")


def comparison_pairs(records):
    """Share the Postprocessing row between the two comparisons.

    Arguments:
      records = mapping keyed by the names accepted by trial_names.
    Returns:
      List of (source, target) pairs, three per ladder.
    Raises:
      ValueError for an incomplete or unknown trial set.
    """
    pairs = [
        ("mcmc", "midpoint"),
        ("mcmc", "postprocessing"),
        ("midpoint", "postprocessing"),
    ]
    if trial_names(records) == NAMES + HALO:
        pairs.extend([
            ("postprocessing", "halo_128"),
            ("halo_128", "halo_256"),
            ("postprocessing", "halo_256"),
        ])
    return pairs


def check_halo_controls(trials):
    """Check that the additional trials vary only halo integration.

    Arguments:
      trials = resolved controls for all three or five matrices.
    Returns:
      None. The three-profile comparison has no separate halo trials.
    Raises:
      ValueError for an incomplete trial set, incorrect quadrature orders
      or a change outside the halo nodes, tree panels and level metadata.
    """
    if trial_names(trials) == NAMES:
        return
    baseline = trials["postprocessing"]
    for level, name in enumerate(("postprocessing", *HALO)):
        trial = trials[name]
        nodes = (96, 128, 256)[level]
        expected = dict(baseline)
        expected.update(
            integration_accuracy_halo=level,
            halo_mass_nquad=nodes,
            radial_nquad=nodes,
            tree_nquad=nodes,
            tree_npanel=20 + level,
        )
        if level:
            expected["accuracy_parameters"] = dict(
                baseline["accuracy_parameters"], integration_accuracy_halo=level,
            )
        if trial != expected:
            wrong = [key for key in expected if trial.get(key) != expected[key]]
            raise ValueError(f"{name} does not isolate halo quadrature: {wrong}")


def assigned_trials(
    profiles,  # numerical inputs by trial name
    rank,  # zero-based MPI rank
    size,  # number of ranks in this matrix step
):
    """Give the most expensive halo integral its own rank when possible.

    Arguments:
      profiles = three profiles, optionally with the two halo trials.
      rank     = rank index from zero through size minus one.
      size     = number of ranks, at most the number of trials.
    Returns:
      Tuple of matrix names this rank builds in sequence.
    Raises:
      ValueError for invalid ranks or an incomplete trial set.
    """
    names = trial_names(profiles)
    if not 0 <= rank < size <= len(names):
        raise ValueError("Use at most one rank per covariance profile")
    schedule = tuple(reversed(names))
    if size > 1 and names == NAMES + HALO:
        if rank == 0:
            return schedule[:1]
        # Rank zero owns the first job. Cycle the rest over ranks 1 to size-1.
        workers = size - 1
        return schedule[rank::workers]
    return schedule[rank::size]


def _anchored_grid(
    original,  # production multipoles, including both ends
    cutoff,  # final signal cutoff in this profile
):
    """Retain production nodes through the cutoff or append complete log cells.

    Arguments:
      original = one-dimensional array uniform in log(ell + 1/2).
      cutoff   = final signal multipole to cover.
    Returns:
      Multipoles through the first node at or above the cutoff.
    """
    from cosmolike_notebook_utils.covariance.accuracy import non_gaussian_multipoles

    grid = original
    if cutoff > original[-1]:
        step = np.log((original[-1] + 0.5) / (original[0] + 0.5)) / (len(original) - 1)
        extra = int(np.ceil(np.log((cutoff + 0.5) / (original[-1] + 0.5)) / step))
        appended = (original[-1] + 0.5) * np.exp(step * np.arange(1, extra + 1)) - 0.5
        grid = np.concatenate((original, appended))
    return non_gaussian_multipoles(samples=grid, ell_max=cutoff)


def resolve(
    original,  # production configuration returned by the survey
    profile,  # numerical settings of one data-vector profile
):
    """Resolve one covariance without multiplying the data-vector cutoffs twice.

    Arguments:
      original = survey configuration with production geometry and noise.
      profile  = requested controls including the combined CAMB range.
    Returns:
      A new settings dictionary. Only the CAMB and numerical controls vary.
    """
    from cosmolike_notebook_utils.covariance.accuracy import covariance_accuracy

    parameters = dict(original["accuracy_parameters"])
    if "integration_accuracy_halo" in profile:
        parameters["integration_accuracy_halo"] = profile["integration_accuracy_halo"]
    parameters.update(
        integration_accuracy_limber=profile["integration_accuracy_limber"],
        core_accuracyboost=profile["accuracyboost"],
        nonlimber_accuracyboost=profile["radial_boost"],
        ell_max=profile["lmax"],
        nonlimber_lmax=profile["lmax_nonlimber"] - 1,
    )
    trial = dict(original)
    trial.update(covariance_accuracy(accuracy_boost=1, **parameters))
    trial["ng_ell"] = _anchored_grid(
        original=original["ng_ell"],
        cutoff=trial["ell_max"],
    )
    cosmology = dict(original["cosmology"])
    cosmology.update(
        AccuracyBoost=1.0,
        explicit_accuracy=True,
        CLAccuracyBoost=profile["accuracyboost"],
        CAMBAccuracyBoost=profile["AccuracyBoost"],
        k_per_logint=profile["k_per_logint"],
        kmax=profile["effective_kmax"],
        lens_potential_accuracy=1.0,
    )
    trial["cosmology"] = cosmology
    return trial


def controls(settings):
    """Collect the resolved inputs that must agree in the plan and saved matrix.

    Arguments:
      settings = resolved covariance configuration, live or archived.
    Returns:
      JSON-compatible numerical controls without the per-call CAMB receipt.
    """
    fields = (
        "accuracy_boost",
        "accuracy_parameters",
        "integration_accuracy",
        "integration_accuracy_limber",
        "limber_nquad",
        "radial_nquad",
        "halo_mass_nquad",
        "tree_nquad",
        "tree_npanel",
        "angle_nquad",
        "core_accuracyboost",
        "power_refinement",
        "ell_max",
        "nonlimber_lmax",
        "nonlimber_nchi",
        "mask_ell_max",
        "nwindow",
        "response_step",
        "gaussian",
    )
    record = {}
    for key in fields:
        record[key] = settings[key]
    record["integration_accuracy_halo"] = settings.get(
        "integration_accuracy_halo", settings["integration_accuracy"]
    )
    record["ng_ell"] = np.asarray(settings["ng_ell"]).tolist()
    record["cosmology"] = dict(settings["cosmology"])
    record["cosmology"].pop("accuracy_record", None)
    return record


def check_camb(settings):
    """Check the transfer range, sampling, lensing and physical model CAMB used.

    Arguments:
      settings = initialized profile, including the actual CAMB readback.
    Raises:
      ValueError if any required readback is missing or inconsistent.
    """
    cosmology = settings["cosmology"]
    actual = cosmology.get("accuracy_record", {})
    expected = {
        "AccuracyBoost": cosmology["CAMBAccuracyBoost"],
        "k_per_logint": cosmology["k_per_logint"],
        "kmax": cosmology["kmax"],
        "max_eta_k": 18000.0,
        "halofit_version": "mead2020",
    }
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"CAMB {key} is {actual.get(key)}, expected {value}")
    if not np.isclose(actual.get("nnu", np.nan), 3.046, rtol=0, atol=1.e-12):
        raise ValueError(f"CAMB N_eff is {actual.get('nnu')}, expected 3.046")


def report(
    run,  # directory of this calculation
    metrics,  # Fisher metrics for each covariance
    components,  # full matrices, indexed by profile then term
    timing,  # initialization and construction time by profile
    fixed,  # checked derivative archive
):
    """Write forecast differences and paired fixed-truth diagnostics.

    Arguments:
      run        = run directory.
      metrics    = FoMs, standard deviations and marginalized planes.
      components = G, SSC, cNG and total matrices for each profile.
      timing     = per-profile elapsed times in seconds.
      fixed      = derivative columns, priors, parameter and row ordering.
    Returns:
      Zero for valid inputs. Accuracy differences are advisory.
    Side effects:
      Write convergence.json, convergence.tsv and convergence.md and print a table.
    """
    from .covariance_diagnostics import diagnostics

    names = trial_names(metrics)
    comparisons = {}
    for source, target in comparison_pairs(metrics):
        shifts = metric_shifts(base=metrics[source], other=metrics[target])
        shifts["largest_percent"] = -1.0
        for target_name, change in shifts["fom"].items():
            percent = abs(100 * change)
            if percent > shifts["largest_percent"]:
                shifts["largest_target"] = target_name
                shifts["largest_percent"] = percent
        comparisons[source + "__" + target] = shifts

    noise = diagnostics(
        components=components,
        rows=np.array(fixed["layout"]["covariance_rows"]),
        derivatives=fixed["derivatives"],
        names=fixed["names"],
        gaussian_width=fixed["gaussian_width"],
    )
    result = {
        "advisory": True,
        "derivatives": fixed["sha256"],
        "metrics": metrics,
        "comparisons": comparisons,
        "timing": timing,
        "diagnostics": noise,
    }
    relative_time = {}
    for name in names:
        elapsed = timing[name]["matrix_s"]
        if not np.isfinite(elapsed) or elapsed <= 0:
            raise ValueError(f"Invalid construction time for {name}: {elapsed}")
        relative_time[name] = timing["postprocessing"]["matrix_s"] / elapsed
    result["postprocessing_time_over_profile_time"] = relative_time
    text = json.dumps(result, indent=2, allow_nan=False)
    (run / "convergence.json").write_text(text + "\n")
    targets = list(metrics["postprocessing"]["fom"])
    headings = [
        "profile",
        *targets,
        "setup_s",
        "matrix_s",
        "post_time/profile_time",
        "mean_chi2",
        "PTE<0.05",
        "PTE<0.01",
    ]
    table = [headings]
    print("  Advisory comparison    fixed derivatives and paired Gaussian noise")
    for name in names:
        score = noise["originals"][name]["gof"]
        row = [name]
        for target in targets:
            row.append(metrics[name]["fom"][target])
        row.extend([
            timing[name]["setup_s"],
            timing[name]["matrix_s"],
            relative_time[name],
            score["chi2"]["mean"],
            score["rejection_fraction"]["0.05"],
            score["rejection_fraction"]["0.01"],
        ])
        table.append(row)

    tsv = []
    markdown = [
        "# Covariance accuracy",
        "",
        "These test times include concurrent work when MPI ranks run together.",
        "The paired noise uses the Postprocessing covariance at fixed truth.",
        "",
    ]
    for index, row in enumerate(table):
        tsv.append("\t".join(map(str, row)))
        cells = []
        for value in row:
            cells.append(value if isinstance(value, str) else f"{value:.6g}")
        print("  " + "\t".join(cells))
        markdown.append("| " + " | ".join(cells) + " |")
        if 0 == index:
            markdown.append("| " + " | ".join(["---"] * len(cells)) + " |")
    markdown.extend(["", "## Signed FoM changes", ""])
    for pair, shift in comparisons.items():
        source, target = pair.split("__")
        if target == "halo_128":
            label = "Halo quadrature at fixed Postprocessing settings (96, 128, 256)"
            markdown.extend(["## " + label, ""])
            print("  " + label)
        values = []
        for label, fraction in shift["fom"].items():
            values.append(f"{label} {100 * fraction:+.4g}%")
        line = f"{source} to {target}   " + "   ".join(values)
        markdown.extend([line, ""])
        print(f"  {line}   largest |change| {shift['largest_percent']:.4g}%"
              f" ({shift['largest_target']})")
    for name, swap in noise["swaps"].items():
        if "invalid" == swap["status"]:
            print(f"  Unavailable component comparison {name}    {swap['reason']}")
            markdown.append(f"- {name} unavailable because {swap['reason']}")
    (run / "convergence.tsv").write_text("\n".join(tsv) + "\n")
    (run / "convergence.md").write_text("\n".join(markdown) + "\n")
    return 0
