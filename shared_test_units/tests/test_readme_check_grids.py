"""Check the setting tables of the quadratic-bias study and the endpoint test.

Each test rebuilds what a table must show from the constants of
nonlimber_bias.py and suites.py, the settings those checks run with, and
compares it cell by cell with the table text. No model is built.
"""

import pytest

from shared_test_units import readme_tables_check_grids as check_grids
from shared_test_units.nonlimber_bias import BiasStudy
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


def table_cells(
    text,  # a markdown table: header, separator, rows
):
    """Return the header and the rows of a markdown table as lists of cells.

    Arguments:
      text = the table text, one line per row, without a caption.

    Returns:
      (header, rows): the column titles and one list of cells per row.
    """
    lines = text.split("\n")
    cells = []
    for line in lines:
        assert line.startswith("| ") and line.endswith(" |"), line
        cells.append(line[2:-2].split(" | "))
    return cells[0], cells[2:]


def engine_title(
    mode,  # "fisher", "fkem" or a key of SVD_RANKS
):
    """Return the column title of an engine, as BiasStudy.configuration picks it."""
    if mode in SVD_RANKS:
        return f"SVD rank {SVD_RANKS[mode]}"
    return "FKEM"


def make_study(
    compare_caps,  # the caps the study compares besides its own
    fisher_camb=None,  # the CAMB settings of the Fisher stage
):
    """Return a BiasStudy with study cap 250 and Fisher integration_accuracy 4."""
    return BiasStudy(
        likelihood="project.combo_3x2pt",
        linear_names=(),
        bias_names=(),
        dimension=1,
        amplitude=1.,
        cap=250,
        radial=1,
        fisher_integration=4,
        sizes_getter="sizes",
        fisher_camb=fisher_camb,
        compare_caps=compare_caps,
    )


def test_setting_cell():
    """Integral floats lose their ".0", others keep their digits without an exponent."""
    assert "`4`" == check_grids.setting_cell(value=4.0)
    assert "`4.5`" == check_grids.setting_cell(value=4.5)
    assert "`200`" == check_grids.setting_cell(value=200)
    assert "`0.00004`" == check_grids.setting_cell(value=4e-05)
    with pytest.raises(TypeError, match="not an int or a float"):
        check_grids.setting_cell(value=True)


def test_fisher_stage():
    """The Fisher row: FKEM at the study cap, the study's exits, FISHER_ACCURACYBOOST."""
    header, rows = table_cells(check_grids.table_study_fisher())
    assert 1 == len(rows)
    settings = dict(zip(header, rows[0], strict=True))
    assert engine_title(mode="fisher") == settings["Engine"]
    assert check_grids.STUDY_CAP_NAME == settings["`lmax_nonlimber`"]
    assert check_grids.STUDY_CAP_NAME == settings["`nonlimber_lowrank_lmax`"]
    for key, value in STUDY_TOLERANCES.items():
        assert check_grids.setting_cell(value=value) == settings[f"`{key}`"]
    expected = check_grids.setting_cell(value=FISHER_ACCURACYBOOST)
    assert expected == settings["`accuracyboost`"]
    assert "project's value" == settings["`integration_accuracy`"]


def test_comparison_grid():
    """One column per engine of COMPARE_MODES, a check mark at every cap."""
    header, rows = table_cells(check_grids.table_study_comparison())
    titles = ["`lmax_nonlimber`"]
    for mode in COMPARE_MODES:
        titles.append(engine_title(mode=mode))
    assert titles == header
    names = [check_grids.STUDY_CAP_NAME, check_grids.EXAMPLE_CAP_NAME]
    names.extend(check_grids.SCAN_CAP_NAMES)
    assert names == [row[0] for row in rows]
    for row in rows:
        assert [check_grids.CHECK] * len(COMPARE_MODES) == row[1:]


def test_radial_grid():
    """RADIAL_MODES columns; rows at the example's boost and RADIAL_FACTOR times it."""
    header, rows = table_cells(check_grids.table_study_radial())
    titles = ["`nonlimber_accuracyboost`"]
    for mode in RADIAL_MODES:
        titles.append(engine_title(mode=mode))
    assert titles == header
    name = check_grids.EXAMPLE_BOOST_NAME
    assert [name, f"{RADIAL_FACTOR} × {name}"] == [row[0] for row in rows]
    for row in rows:
        assert [check_grids.CHECK] * len(RADIAL_MODES) == row[1:]


def test_endpoint_fixed():
    """Every override of the endpoint sequences, except the endpoint and the rank."""
    header, rows = table_cells(check_grids.table_endpoint_fixed())
    assert 1 == len(rows)
    expected = {}
    for key, value in NONLIMBER_ENDPOINT_OVERRIDES.items():
        if key not in ("nonlimber_zmax", "nonlimber_lowrank_rank"):
            expected[f"`{key}`"] = check_grids.setting_cell(value=value)
    for key, value in NONLIMBER_ENDPOINT_GS_OVERRIDES.items():
        expected[f"`{key}`"] = check_grids.setting_cell(value=value)
    assert expected == dict(zip(header, rows[0], strict=True))


def test_endpoint_sequence():
    """The start, then each step of NONLIMBER_ENDPOINT_STEPS, for every engine."""
    header, rows = table_cells(check_grids.table_endpoint_sequence())
    rank = NONLIMBER_ENDPOINT_OVERRIDES["nonlimber_lowrank_rank"]
    titles = ["Step", "`nonlimber_zmax`"]
    for engine in NONLIMBER_ENDPOINT_ENGINES:
        if 0 == engine:
            titles.append("FKEM")
        else:
            titles.append(f"SVD rank {rank}")
    assert titles == header
    endpoints = [NONLIMBER_ENDPOINT_OVERRIDES["nonlimber_zmax"]]
    endpoints.extend(NONLIMBER_ENDPOINT_STEPS)
    assert len(endpoints) == len(rows)
    for index, row in enumerate(rows):
        assert check_grids.setting_cell(value=endpoints[index]) == row[1]
        assert [check_grids.CHECK] * len(NONLIMBER_ENDPOINT_ENGINES) == row[2:]
    assert "start" == rows[0][0]


def test_project_values():
    """The project's caps and Fisher settings, under the names of the shared tables."""
    study = make_study(compare_caps=(225, 600, 800))
    text = check_grids.table_project_values(None, study=study, example_cap=225,
                                            scan_caps=(600, 800))
    header, rows = table_cells(text)
    assert ["Setting", "Value"] == header
    names = [check_grids.STUDY_CAP_NAME, check_grids.EXAMPLE_CAP_NAME]
    names.extend(check_grids.SCAN_CAP_NAMES)
    names.append(check_grids.FISHER_INTEGRATION_NAME)
    names.append(check_grids.FISHER_CAMB_NAME)
    assert names == [row[0] for row in rows]
    assert ["`250`", "`225`", "`600`", "`800`", "`4`"] == [row[1] for row in rows[:5]]

    # the CAMB settings of the Fisher stage, one row each
    camb = {"AccuracyBoost": 2., "kmax": 10}
    study = make_study(compare_caps=(600, 800), fisher_camb=camb)
    text = check_grids.table_project_values(None, study=study, example_cap=250,
                                            scan_caps=(600, 800))
    unused_header, rows = table_cells(text)
    assert ["CAMB `AccuracyBoost` of the Fisher stage", "`2`"] == rows[-2]
    assert ["CAMB `kmax` of the Fisher stage", "`10`"] == rows[-1]


def test_project_values_refuse_other_caps():
    """Caps the study does not compare, or a missing scan cap, stop the table."""
    study = make_study(compare_caps=(225, 600, 800))
    with pytest.raises(ValueError, match="compares the caps"):
        check_grids.table_project_values(None, study=study, example_cap=300,
                                         scan_caps=(600, 800))
    with pytest.raises(ValueError, match="one cap per name"):
        check_grids.table_project_values(None, study=study, example_cap=225,
                                         scan_caps=(600,))
