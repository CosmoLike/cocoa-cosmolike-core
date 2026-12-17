"""Write the setting tables of the quadratic-bias study and the endpoint test.

Two non-Limber checks run with settings of their own, not with the MCMC
settings of the example they start from:

  - the quadratic-bias study (nonlimber_bias.py, class BiasStudy) frees
    the second-order galaxy bias b_2 of every lens bin and compares the
    two clustering engines: FKEM (nonlimber_lowrank_gg = 0) and the
    low-rank SVD engine (nonlimber_lowrank_gg = 1, truncated at the rank
    nonlimber_lowrank_rank). Its Fisher stage computes the Fisher matrix
    of the point draw. Its comparison stage runs each engine at several
    values of the non-Limber cap, lmax_nonlimber. Its radial stage runs
    each engine at two densities of the radial grid,
    nonlimber_accuracyboost;
  - the endpoint test (suites.py, nonlimber_endpoint_suite) moves the end
    of the radial grid, nonlimber_zmax, through a fixed sequence in one
    running process, once per clustering engine.

Almost every setting of these runs is a constant of the shared code:
COMPARE_MODES, RADIAL_MODES, RADIAL_FACTOR, FISHER_ACCURACYBOOST,
STUDY_TOLERANCES and SVD_RANKS of nonlimber_bias.py, and the
NONLIMBER_ENDPOINT_* constants of suites.py. The table_* functions below
write those constants as README tables of two kinds:

  - a one-row table gives one fixed configuration, one column per setting;
  - a grid gives the runs of one stage: one row per value of the setting
    the stage varies, one column per engine, and a check mark for each
    run.

A few values belong to the project: the study cap, the cap of the
project's 3x2pt example, the two caps of its settings scan, and the
integration and CAMB settings of the Fisher stage. The shared tables
name each by its role ("study cap"); table_project_values writes the
project's values under the same names for the project guide.

The shared tables read nothing but the constants:
update_shared_readme.py installs them in the shared test units README.
A project driver (tests/data_vector/update_readme_results.py) lists
table_project_values with its other tables.
"""

from decimal import Decimal

from shared_test_units.nonlimber_bias import COMPARE_MODES
from shared_test_units.nonlimber_bias import FISHER_ACCURACYBOOST
from shared_test_units.nonlimber_bias import RADIAL_FACTOR
from shared_test_units.nonlimber_bias import RADIAL_MODES
from shared_test_units.nonlimber_bias import STUDY_TOLERANCES
from shared_test_units.nonlimber_bias import SVD_RANKS
from shared_test_units.suites import NONLIMBER_ENDPOINT_ENGINES
from shared_test_units.suites import NONLIMBER_ENDPOINT_GS_OVERRIDES
from shared_test_units.suites import NONLIMBER_ENDPOINT_OVERRIDES
from shared_test_units.suites import NONLIMBER_ENDPOINT_STEPS


# The mark of a grid cell: the stage runs this engine at this value.
CHECK = "✓"

# The role names of the values a project sets. The shared tables and
# table_project_values use the same words, so the reader finds the value
# behind a row of a shared table under the same name in the project guide.
STUDY_CAP_NAME = "study cap"
EXAMPLE_CAP_NAME = "example's cap"
# The caps of the non-Limber settings scan that the study compares as
# well, in the order a project binds them (SCAN_REFERENCE_CAPS of its
# tests/data_vector/nonlimber_bias.py).
SCAN_CAP_NAMES = (
    "stability cap of the settings scan",
    "reference cap of the settings scan",
)
# The nonlimber_accuracyboost of the run's working 3x2pt example: the
# first density of the radial stage.
EXAMPLE_BOOST_NAME = "example's value"
# The Fisher stage's integration_accuracy (BiasStudy.fisher_integration)
# and CAMB settings (BiasStudy.fisher_camb), set by the project.
FISHER_INTEGRATION_NAME = "`integration_accuracy` of the Fisher stage"
FISHER_CAMB_NAME = "CAMB settings of the Fisher stage"

# The settings every endpoint sequence fixes, in table order. The sequence
# grid gives the other two: nonlimber_zmax in its rows, and the rank of
# the SVD engine (nonlimber_lowrank_rank) in its engine column.
ENDPOINT_FIXED_KEYS = (
    "lmax_nonlimber",
    "nonlimber_lowrank_lmax",
    "nonlimber_tolerance_gg",
    "nonlimber_tolerance_gs",
    "adopt_limber_gg",
    "adopt_limber_gs",
)


def number_text(
    value,  # an int or float setting
):
    """Return a setting value as README text: 4.0 -> "4", 4.5 -> "4.5".

    Arguments:
      value = an int or a float, never a bool.

    Returns:
      the text: an integral value without ".0", any other value with its
      decimal digits and never in exponent notation (4e-05 -> "0.00004").

    Raises:
      TypeError when value is a bool or not an int or a float.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"the setting value {value!r} is not an int or a float")
    if float(value).is_integer():
        return str(int(value))
    # 12 significant digits remove the binary noise of a float such as
    # 0.1 + 0.2; Decimal then writes the value without an exponent
    return format(Decimal(f"{value:.12g}"), "f")


def setting_cell(
    value,  # an int or float setting
):
    """Return a setting value as a table cell, in a code span: 4.0 -> "`4`".

    Arguments:
      value = an int or a float, never a bool.

    Returns:
      the text of number_text between backticks.
    """
    return f"`{number_text(value=value)}`"


def table_text(
    header,  # the column titles
    rows,  # lists of cell texts, one list per row
):
    """Return a markdown table, the first column left-aligned, the others centered.

    The first column names each row; the other columns hold settings or
    check marks, which read best centered under their titles.

    Arguments:
      header = the column titles.
      rows   = lists of cell texts, one list per row.

    Returns:
      the table text: the header line, the separator and one line per row,
      without a final newline.

    Raises:
      ValueError when a row has another number of cells than header.
    """
    marks = ["---"]
    for unused_title in header[1:]:
        marks.append(":---:")
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(marks) + " |",
    ]
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"the row {row} has {len(row)} cells; the header has "
                             f"{len(header)}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def study_engine(
    mode,  # a study configuration: "fisher", "fkem" or a key of SVD_RANKS
):
    """Return the README name of the clustering engine of a study configuration.

    BiasStudy.configuration sets nonlimber_lowrank_gg = int(mode in
    SVD_RANKS): a key of SVD_RANKS runs the low-rank SVD engine at its
    rank, and "fisher" and "fkem" run FKEM.

    Arguments:
      mode = "fisher", "fkem" or a key of SVD_RANKS ("svd5").

    Returns:
      "FKEM" or "SVD rank <rank>".

    Raises:
      ValueError for any other configuration name.
    """
    if mode in SVD_RANKS:
        return f"SVD rank {SVD_RANKS[mode]}"
    if mode not in ("fisher", "fkem"):
        raise ValueError(f"unknown study configuration {mode!r}: expected "
                         f"'fisher', 'fkem' or one of {sorted(SVD_RANKS)}")
    return "FKEM"


def endpoint_engine(
    engine,  # nonlimber_lowrank_gg of an endpoint sequence: 0 or 1
):
    """Return the README name of the clustering engine of an endpoint sequence.

    Every sequence sets the SVD rank of NONLIMBER_ENDPOINT_OVERRIDES;
    FKEM ignores it.

    Arguments:
      engine = 0 (FKEM) or 1 (low-rank SVD).

    Returns:
      "FKEM" or "SVD rank <rank>".

    Raises:
      ValueError for any other engine.
    """
    if 0 == engine:
        return "FKEM"
    if 1 == engine:
        rank = NONLIMBER_ENDPOINT_OVERRIDES["nonlimber_lowrank_rank"]
        return f"SVD rank {number_text(value=rank)}"
    raise ValueError(f"unknown clustering engine {engine!r}: expected 0 (FKEM) "
                     "or 1 (low-rank SVD)")


def grid_rows(
    names,  # the name of each row, in order
    engines,  # the engines of the stage, one per column
):
    """Return the rows of a grid whose stage runs every engine at every row.

    Arguments:
      names   = the row names, one per value of the setting the stage
                varies.
      engines = the engines of the stage; only their number is used.

    Returns:
      one list per row: its name, then one check mark per engine.
    """
    rows = []
    for name in names:
        row = [name]
        for unused_engine in engines:
            row.append(CHECK)
        rows.append(row)
    return rows


def table_study_fisher():
    """Return the one-row table of the Fisher stage of the quadratic-bias study.

    The Fisher stage runs BiasStudy.configuration with mode "fisher": both
    caps at the study cap, the tolerances of STUDY_TOLERANCES, the engine
    of the "fisher" configuration, the accuracyboost FISHER_ACCURACYBOOST
    and the project's integration_accuracy; the project's CAMB settings,
    when it sets any, replace those of the example.

    Returns:
      the markdown table text: the header, the separator and one row.
    """
    header = [
        "Engine",
        "`lmax_nonlimber`",
        "`nonlimber_lowrank_lmax`",
    ]
    row = [
        study_engine(mode="fisher"),
        STUDY_CAP_NAME,
        STUDY_CAP_NAME,
    ]
    for key, value in STUDY_TOLERANCES.items():
        header.append(f"`{key}`")
        row.append(setting_cell(value=value))
    header.append("`accuracyboost`")
    row.append(setting_cell(value=FISHER_ACCURACYBOOST))
    header.append("`integration_accuracy`")
    row.append("project's value")
    header.append("CAMB settings")
    row.append("project's values, if any")
    return table_text(header=header, rows=[row])


def table_study_comparison():
    """Return the grid of the comparison stage of the quadratic-bias study.

    BiasStudy.compare_stage runs every engine of COMPARE_MODES at the study
    cap, then at each cap of the project's compare_caps: the cap of its
    3x2pt example, then the two caps of its settings scan, each left out
    when it equals an earlier one.

    Returns:
      the markdown table text: one row per cap, one column per engine of
      COMPARE_MODES.
    """
    header = ["`lmax_nonlimber`"]
    for mode in COMPARE_MODES:
        header.append(study_engine(mode=mode))
    names = [
        STUDY_CAP_NAME,
        EXAMPLE_CAP_NAME,
    ]
    for name in SCAN_CAP_NAMES:
        names.append(name)
    return table_text(
        header=header,
        rows=grid_rows(names=names, engines=COMPARE_MODES),
    )


def table_study_radial():
    """Return the grid of the radial stage of the quadratic-bias study.

    BiasStudy.radial_stage runs every engine of RADIAL_MODES at the radial
    boost of the run's working 3x2pt example, then at RADIAL_FACTOR times
    that boost, both at the study cap.

    Returns:
      the markdown table text: one row per nonlimber_accuracyboost, one
      column per engine of RADIAL_MODES.
    """
    header = ["`nonlimber_accuracyboost`"]
    for mode in RADIAL_MODES:
        header.append(study_engine(mode=mode))
    names = [
        EXAMPLE_BOOST_NAME,
        f"{number_text(value=RADIAL_FACTOR)} × {EXAMPLE_BOOST_NAME}",
    ]
    return table_text(
        header=header,
        rows=grid_rows(names=names, engines=RADIAL_MODES),
    )


def table_endpoint_fixed():
    """Return the one-row table of the settings every endpoint sequence fixes.

    The settings are NONLIMBER_ENDPOINT_OVERRIDES and
    NONLIMBER_ENDPOINT_GS_OVERRIDES, the overrides of
    nonlimber_endpoint_suite, without nonlimber_zmax and
    nonlimber_lowrank_rank, which the sequence grid gives.

    Returns:
      the markdown table text: one column per key of ENDPOINT_FIXED_KEYS.

    Raises:
      ValueError when the overrides set a key the table does not list, or
      lack one it lists: ENDPOINT_FIXED_KEYS must follow suites.py.
    """
    settings = {}
    for key, value in NONLIMBER_ENDPOINT_OVERRIDES.items():
        settings[key] = value
    for key, value in NONLIMBER_ENDPOINT_GS_OVERRIDES.items():
        settings[key] = value
    listed = set(ENDPOINT_FIXED_KEYS)
    listed.add("nonlimber_zmax")
    listed.add("nonlimber_lowrank_rank")
    if set(settings) != listed:
        raise ValueError(f"the endpoint sequences set {sorted(settings)}, the tables "
                         f"list {sorted(listed)}: update ENDPOINT_FIXED_KEYS")
    header = []
    row = []
    for key in ENDPOINT_FIXED_KEYS:
        header.append(f"`{key}`")
        row.append(setting_cell(value=settings[key]))
    return table_text(header=header, rows=[row])


def table_endpoint_sequence():
    """Return the grid of the endpoint sequence.

    Each sequence of nonlimber_endpoint_suite builds the model at the
    nonlimber_zmax of NONLIMBER_ENDPOINT_OVERRIDES (the start), then moves
    the endpoint to each value of NONLIMBER_ENDPOINT_STEPS in turn, once
    per engine of NONLIMBER_ENDPOINT_ENGINES.

    Returns:
      the markdown table text: one row per step with its endpoint, one
      column per engine.
    """
    header = [
        "Step",
        "`nonlimber_zmax`",
    ]
    for engine in NONLIMBER_ENDPOINT_ENGINES:
        header.append(endpoint_engine(engine=engine))
    rows = []
    start = NONLIMBER_ENDPOINT_OVERRIDES["nonlimber_zmax"]
    steps = [("start", start)]
    # enumerate(..., start=1) numbers the moves 1, 2, ... as the
    # sequence reports them
    for index, endpoint in enumerate(NONLIMBER_ENDPOINT_STEPS, start=1):
        steps.append((str(index), endpoint))
    for name, endpoint in steps:
        row = [
            name,
            setting_cell(value=endpoint),
        ]
        for unused_engine in NONLIMBER_ENDPOINT_ENGINES:
            row.append(CHECK)
        rows.append(row)
    return table_text(header=header, rows=rows)


def table_project_values(
    records,  # lookup of the run's files; unused, the values are arguments
    *,
    study,  # the project's BiasStudy (its nonlimber_bias.study)
    example_cap,  # lmax_nonlimber of the project's baseline 3x2pt example
    scan_caps,  # (stability cap, reference cap) of the settings scan
):
    """Return the project's values of the settings the shared tables name by role.

    The rows give the caps of the comparison grid, then the Fisher-stage
    settings the project sets: its integration_accuracy, and one row per
    CAMB setting (one row saying the example's settings stay when it sets
    none). The table first checks that the caps are those the study
    compares: study.compare_caps must be the example's cap, then each scan
    cap, without a cap equal to the study cap or to an earlier entry.

    Arguments:
      records     = the run's file lookup of readme_results.write_tables;
                    not used.
      study       = the project's BiasStudy.
      example_cap = the lmax_nonlimber of the project's baseline 3x2pt
                    example (nonlimber_bias.selected_cap()).
      scan_caps   = the stability and reference caps of the settings scan
                    (nonlimber_bias.SCAN_REFERENCE_CAPS).

    Returns:
      the markdown table text: one row per value, the project's value in
      the second column.

    Raises:
      ValueError when scan_caps does not hold one cap per name of
      SCAN_CAP_NAMES, or when study.compare_caps differs from the caps
      the table lists.
    """
    if len(scan_caps) != len(SCAN_CAP_NAMES):
        raise ValueError(f"scan_caps = {tuple(scan_caps)}: expected one cap per "
                         f"name of {SCAN_CAP_NAMES}")
    caps = [(STUDY_CAP_NAME, study.cap), (EXAMPLE_CAP_NAME, example_cap)]
    for name, cap in zip(SCAN_CAP_NAMES, scan_caps, strict=True):
        caps.append((name, cap))

    # the caps the study compares besides the study cap, as the project's
    # compare_caps() builds them
    compared = []
    for unused_name, cap in caps[1:]:
        if cap != study.cap and cap not in compared:
            compared.append(cap)
    if tuple(compared) != tuple(study.compare_caps):
        raise ValueError(f"the study compares the caps {tuple(study.compare_caps)} "
                         f"besides its cap {study.cap}; the example's cap and the "
                         f"scan caps give {tuple(compared)}: pass the caps the "
                         "study's compare_caps uses")

    rows = []
    for name, cap in caps:
        rows.append([name, setting_cell(value=cap)])
    rows.append([FISHER_INTEGRATION_NAME, setting_cell(value=study.fisher_integration)])
    if study.fisher_camb:
        for key, value in study.fisher_camb.items():
            rows.append([f"CAMB `{key}` of the Fisher stage", setting_cell(value=value)])
    else:
        rows.append([FISHER_CAMB_NAME, "those of the example"])
    return table_text(header=["Setting", "Value"], rows=rows)
