"""The result tables of a project's covariance test README.

A run of tests/covariance/run_end_to_end.sh keeps its records in its run
folder (chains/covariance_tests/<run>/): plan.json (the resolved settings
of every matrix), matrices/<profile>.json, and convergence.json (the
forecasts, the comparisons of the profile pairs, the goodness-of-fit
diagnostics and the component replacements). Each function below writes
one README table from those records (shared_test_units/readme_results.py
installs it after its marker line). Numbers follow readme_format.

Every function takes records = function(relative) -> absolute path of a
file of the run, and returns the markdown table text.
"""

import json

from shared_test_units.readme_format import dchi2_text, markdown_table

# The three numerical profiles and the two halo refinements, in the order
# of the README.
PROFILES = ("mcmc", "midpoint", "postprocessing")
HALO_TRIALS = ("postprocessing", "halo_128", "halo_256")
# The README names of the profiles and matrices.
PROFILE_TITLES = {
    "mcmc": "MCMC",
    "midpoint": "Midpoint",
    "postprocessing": "Postprocessing",
    "halo_128": "`halo_128`",
    "halo_256": "`halo_256`",
}
# The FoM targets of convergence.json, with their README column titles.
TARGETS = (
    ("w0_wa", "$`(w_0,w_a)`$"),
    ("As_Om_w0wa", "$`(10^9A_s,\\Omega_m)`$, dark energy free"),
    ("As_Om_lcdm", "$`(10^9A_s,\\Omega_m)`$, ΛCDM"),
)
# The profile pairs of the two comparison tables, as convergence.json
# names them ("first__second").
PROFILE_PAIRS = ("mcmc__midpoint", "mcmc__postprocessing", "midpoint__postprocessing")
HALO_PAIRS = ("postprocessing__halo_128", "halo_128__halo_256", "postprocessing__halo_256")
# The PTE thresholds of the goodness-of-fit diagnostics.
THRESHOLDS = ("0.05", "0.01")


def read_json(records, relative):
    """Return the parsed JSON record at relative.

    Arguments:
      records  = function(relative) -> absolute path.
      relative = the record, relative to the run folder.

    Returns:
      the parsed object.

    Raises:
      FileNotFoundError from records; ValueError naming the file when it
      is not valid JSON.
    """
    path = records(relative)
    with open(path) as stream:
        try:
            return json.load(stream)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not valid JSON: {error}") from error


def field(mapping, key, where):
    """Return mapping[key], or fail naming the record and the key.

    Raises:
      KeyError naming where and key when the key is missing.
    """
    if key not in mapping:
        raise KeyError(f"{where} has no {key!r}")
    return mapping[key]


def setting_text(value):
    """Return a setting as the README writes it: exact, integers grouped.

    Settings keep every digit (Section 3.1 of the Cocoa maintenance
    skill): 65000 is "65,000", 1.525 is "1.525", 45.0 is "45".

    Arguments:
      value = an int or float.

    Returns:
      the text.
    """
    number = float(value)
    if number == int(number):
        return f"{int(number):,}"
    return f"{number:g}"


def signed_percent(fraction, maximum=False):
    """Return a signed fractional change as a percentage.

    The size follows dchi2_text with an explicit sign: 4.12e-5 is
    "+4.1×10⁻³%". A change rounds to nearest; a change chosen as the
    largest in magnitude passes maximum=True and rounds away from zero.

    Arguments:
      fraction = the fractional change (0.01 = 1%).
      maximum  = True for the largest of several changes.

    Returns:
      the text.
    """
    percent = 100.0 * fraction
    if 0.0 == percent:
        return "0%"
    sign = "+"
    if percent < 0.0:
        sign = "−"
    return sign + dchi2_text(abs(percent), maximum=maximum) + "%"


def table_profile_settings(records):
    """Table: the settings of the MCMC, Midpoint and Postprocessing matrices.

    Records: plan.json, its "trials" (the covariance controls) and
    "profiles" (the data-vector and CAMB settings each profile mirrors).
    Two rows share a key name: the native nonlimber_accuracyboost is the
    data-vector setting of the profile, the effective FFTLog distance
    factor the covariance's own (trials accuracy_parameters).
    The halo level is the trial's integration_accuracy_halo when it sets
    one, else the inherited integration_accuracy.

    Raises:
      FileNotFoundError, KeyError naming a missing field.
    """
    plan = read_json(records, "plan.json")
    trials = field(plan, "trials", "plan.json")
    profiles = field(plan, "profiles", "plan.json")
    rows_spec = (
        ("Shared core table factor `core_accuracyboost`", "trial", "core_accuracyboost"),
        ("Gaussian radial level `integration_accuracy_limber`", "trial",
         "integration_accuracy_limber"),
        ("Gaussian nodes per radial panel", "trial", "limber_nquad"),
        ("Halo level `integration_accuracy_halo`, inherited", "halo", None),
        ("Signal cutoff `ell_max`", "trial", "ell_max"),
        ("Data-vector exclusive non-Limber cap", "profile", "lmax_nonlimber"),
        ("Covariance last corrected multipole `nonlimber_lmax`", "trial", "nonlimber_lmax"),
        ("Native `nonlimber_accuracyboost`", "profile", "nonlimber_accuracyboost"),
        ("Effective FFTLog distance factor", "accuracy", "nonlimber_accuracyboost"),
        ("FFTLog distance samples", "trial", "nonlimber_nchi"),
        ("CAMB `AccuracyBoost`", "profile", "AccuracyBoost"),
        ("CAMB `k_per_logint`", "profile", "k_per_logint"),
        ("CAMB input `kmax` in inverse Mpc", "profile", "kmax"),
        ("Likelihood `kmax_boltzmann` in inverse Mpc", "profile", "kmax_boltzmann"),
        ("Effective CAMB range in inverse Mpc", "profile", "effective_kmax"),
    )
    rows = []
    for title, source, key in rows_spec:
        row = [title]
        for name in PROFILES:
            trial = field(trials, name, "plan.json trials")
            if "trial" == source:
                value = field(trial, key, f"plan.json trials {name}")
            elif "accuracy" == source:
                value = field(field(trial, "accuracy_parameters", f"plan.json trials {name}"),
                              key, f"plan.json trials {name} accuracy_parameters")
            elif "profile" == source:
                value = field(field(profiles, name, "plan.json profiles"), key,
                              f"plan.json profiles {name}")
            else:
                parameters = field(trial, "accuracy_parameters", f"plan.json trials {name}")
                value = parameters.get("integration_accuracy_halo",
                                       field(trial, "integration_accuracy",
                                             f"plan.json trials {name}"))
            row.append(setting_text(value))
        rows.append(row)
    header = ["Setting", "MCMC", "Midpoint", "Postprocessing"]
    return markdown_table(header=header, align=["left", "right", "right", "right"],
                          rows=rows)


def table_halo_settings(records):
    """Table: the halo integration of the Postprocessing matrix and its refinements.

    Records: plan.json "trials" of postprocessing, halo_128 and halo_256.
    The radial, mass and tree rules must share one node count; the
    function stops otherwise, because the table has one column for them.

    Raises:
      FileNotFoundError, KeyError naming a missing field; ValueError when
      the three node counts of a trial differ.
    """
    plan = read_json(records, "plan.json")
    trials = field(plan, "trials", "plan.json")
    rows = []
    for name in HALO_TRIALS:
        trial = field(trials, name, "plan.json trials")
        where = f"plan.json trials {name}"
        nodes = set()
        for key in ("radial_nquad", "halo_mass_nquad", "tree_nquad"):
            nodes.add(int(field(trial, key, where)))
        if 1 != len(nodes):
            raise ValueError(f"{where}: the radial, mass and tree rules have "
                             f"different node counts {sorted(nodes)}")
        parameters = field(trial, "accuracy_parameters", where)
        level = parameters.get("integration_accuracy_halo",
                               field(trial, "integration_accuracy", where))
        rows.append([f"`{name}`", setting_text(level), setting_text(nodes.pop()),
                     setting_text(field(trial, "tree_npanel", where))])
    header = ["Matrix", "Halo level", "Nodes per radial, mass and tree panel",
              "Tree panels"]
    return markdown_table(header=header, align=["left", "right", "right", "right"],
                          rows=rows)


def comparison_rows(records, pairs):
    """Return the rows of a FoM comparison table for the given profile pairs.

    Each row: the pair, the signed FoM change of each target (second
    against first), and the change of a marginalized error that is
    largest in magnitude, with its sign and parameter.

    Raises:
      FileNotFoundError, KeyError naming a missing pair or field.
    """
    record = read_json(records, "convergence.json")
    comparisons = field(record, "comparisons", "convergence.json")
    rows = []
    for pair in pairs:
        comparison = field(comparisons, pair, "convergence.json comparisons")
        first, second = pair.split("__")
        row = [f"{PROFILE_TITLES[first]} → {PROFILE_TITLES[second]}"]
        fom = field(comparison, "fom", f"convergence.json comparisons {pair}")
        for target, unused_title in TARGETS:
            row.append(signed_percent(field(fom, target, f"comparisons {pair} fom")))
        sigma = field(comparison, "sigma", f"convergence.json comparisons {pair}")
        largest = None
        for parameter, change in sigma.items():
            if largest is None or abs(change) > abs(sigma[largest]):
                largest = parameter
        row.append(f"{signed_percent(sigma[largest], maximum=True)} (`{largest}`)")
        rows.append(row)
    return rows


def comparison_header():
    """Return the header of the FoM comparison tables."""
    header = ["Change"]
    for unused_target, title in TARGETS:
        header.append(f"FoM {title}")
    header.append("Largest error change (parameter)")
    return header


def table_profile_fom_changes(records):
    """Table: signed FoM and error changes between the three profiles.

    Records: convergence.json "comparisons" of mcmc__midpoint,
    mcmc__postprocessing and midpoint__postprocessing (fractional changes;
    printed in percent).

    Raises:
      FileNotFoundError, KeyError naming a missing pair or field.
    """
    return markdown_table(header=comparison_header(), align=["left"] + ["right"] * 4,
                          rows=comparison_rows(records, PROFILE_PAIRS))


def table_halo_fom_changes(records):
    """Table: signed FoM and error changes of the halo refinements.

    Records: convergence.json "comparisons" of postprocessing__halo_128,
    halo_128__halo_256 and postprocessing__halo_256.

    Raises:
      FileNotFoundError, KeyError naming a missing pair or field.
    """
    return markdown_table(header=comparison_header(), align=["left"] + ["right"] * 4,
                          rows=comparison_rows(records, HALO_PAIRS))


def table_goodness_of_fit(records):
    """Table: the goodness-of-fit of every matrix on the shared mocks.

    Records: convergence.json "diagnostics": "n_mocks", "degrees_of_freedom",
    and per matrix "originals"/<name>/"gof" (the mean chi-square and the
    fractions of mocks with PTE below 0.05 and 0.01); per pair
    "original_pairs" (the fraction of mocks whose verdict at each threshold
    differs between the two matrices, in either direction).

    Raises:
      FileNotFoundError, KeyError naming a missing field.
    """
    record = read_json(records, "convergence.json")
    diagnostics = field(record, "diagnostics", "convergence.json")
    originals = field(diagnostics, "originals", "convergence.json diagnostics")
    pairs = field(diagnostics, "original_pairs", "convergence.json diagnostics")
    rows = []
    for name in PROFILES + HALO_TRIALS[1:]:
        gof = field(field(originals, name, "diagnostics originals"), "gof",
                    f"diagnostics originals {name}")
        rejection = field(gof, "rejection_fraction", f"originals {name} gof")
        row = [PROFILE_TITLES[name],
               dchi2_text(field(field(gof, "chi2", f"originals {name} gof"), "mean",
                                f"originals {name} gof chi2"), maximum=False)]
        for threshold in THRESHOLDS:
            row.append(dchi2_text(field(rejection, threshold,
                                        f"originals {name} rejection_fraction"),
                                  maximum=False))
        rows.append(row)
    # the largest fraction of mocks that change verdict between any two
    # matrices, at each threshold
    changed = []
    for threshold in THRESHOLDS:
        largest = 0.0
        for pair, verdicts in pairs.items():
            entry = field(verdicts, threshold, f"original_pairs {pair}")
            share = (field(entry, "first_reject_second_accept_fraction", pair)
                     + field(entry, "first_accept_second_reject_fraction", pair))
            largest = max(largest, share)
        changed.append(dchi2_text(largest))
    rows.append(["Largest share of mocks that change verdict between a compared pair "
                 "(the rows of Tables 3 and 4)", "–"] + changed)
    header = [
        f"Matrix ({setting_text(field(diagnostics, 'n_mocks', 'diagnostics'))} mocks, "
        f"{setting_text(field(diagnostics, 'degrees_of_freedom', 'diagnostics'))} "
        "degrees of freedom)",
        "Mean $`\\chi^2`$",
        "Share with PTE < 0.05",
        "Share with PTE < 0.01",
    ]
    return markdown_table(header=header, align=["left", "right", "right", "right"],
                          rows=rows)


def table_component_swaps(records):
    """Table: the FoM change when one component of Postprocessing is replaced.

    Records: convergence.json "diagnostics"/"swaps": each replacement's
    component, source matrix, status and fractional FoM shifts against
    Postprocessing. A replacement whose status is not "valid" (an
    indefinite mixed total) prints its status instead of shifts.

    Raises:
      FileNotFoundError, KeyError naming a missing field.
    """
    record = read_json(records, "convergence.json")
    swaps = field(field(record, "diagnostics", "convergence.json"), "swaps",
                  "convergence.json diagnostics")
    names = {"gaussian": "G", "ssc": "SSC", "cng": "cNG"}
    rows = []
    for key, swap in swaps.items():
        component = field(swap, "component", f"swaps {key}")
        source = field(swap, "source", f"swaps {key}")
        row = [f"{names.get(component, component)} from {PROFILE_TITLES.get(source, source)}"]
        if "valid" != field(swap, "status", f"swaps {key}"):
            for unused_target in TARGETS:
                row.append(f"({swap['status']})")
        else:
            shifts = field(field(swap, "shifts", f"swaps {key}"), "fom", f"swaps {key} shifts")
            for target, unused_title in TARGETS:
                row.append(signed_percent(field(shifts, target, f"swaps {key} shifts fom")))
        rows.append(row)
    header = ["Postprocessing with one component replaced"]
    for unused_target, title in TARGETS:
        header.append(f"FoM {title}")
    return markdown_table(header=header, align=["left"] + ["right"] * 3, rows=rows)
