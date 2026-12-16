"""Check the common table readers with small records, without a survey installation."""

import json

import pytest

from shared_test_units import readme_tables_native as native
from shared_test_units import readme_tables_nonlimber as nonlimber
from shared_test_units import readme_tables_w0wa_fom as forecast
from shared_test_units.readme_results import Table, record_finder, write_tables


def test_same_formatter_with_two_numbering_schemes(tmp_path):
    """An upgraded candidate must point to this guide's scan, even on a later run."""
    result = {
        "selected": "higher",
        "base": "base",
        "focused_delta_chi2": {"higher": [0.02]},
        "broad": {"selected": {"delta_chi2": [0.1, 0.3], "failures": 1}},
        "threshold": 0.2,
    }
    for probe in ("shear", "3x2pt"):
        folder = tmp_path / "tests/data_vector/w0wa_accuracy" / probe
        folder.mkdir(parents=True)
        (folder / "results.json").write_text(json.dumps(result))
    tables = [
        Table(
            key="named",
            formatter=forecast.table_w0wa_selected,
            options={"candidate_table": 20, "candidate_labels": [("higher", "Raised")]},
        ),
        Table(
            key="keys",
            formatter=forecast.table_w0wa_selected,
            options={"candidate_table": 6, "candidate_labels": None},
        ),
    ]
    texts, failures = write_tables(tables=tables, run=tmp_path)
    assert not failures
    assert texts["named"].count('"Raised" of Table 20') == 2
    assert texts["keys"].count("`higher` of Table 6") == 2

    result["broad"]["selected"]["failures"] = 0
    (folder / "results.json").write_text(json.dumps(result))
    texts, failures = write_tables(tables=tables, run=tmp_path)
    assert not texts
    assert set(failures) == {"named", "keys"}
    assert "failures" in failures["keys"]


def test_read_selected_radial_boost(tmp_path):
    """Only a scan that varied radial resolution requires its column."""
    path = tmp_path / "ladder.tsv"
    records = record_finder(tmp_path)
    heading = "# selected Fisher setting: Higher (refined)\n"
    columns = "\t".join(forecast.FOM_COLUMNS)
    row = "A\tHigher\trefined\t2\t4\t2\t50\t0.001"
    path.write_text(f"{heading}{columns}\n{row}\n")
    assert forecast.read_fom_ladder(records, path.name)["radial"] is None
    with pytest.raises(ValueError, match="nonlimber_accuracyboost"):
        forecast.read_fom_ladder(records, path.name, read_radial=True)
    columns += "\tnonlimber_accuracyboost"
    path.write_text(f"{heading}{columns}\n{row}\t4\n")
    assert forecast.read_fom_ladder(records, path.name, read_radial=True)["radial"] == 4
    other = row.replace("A", "B")
    path.write_text(f"{heading}{columns}\n{row}\t4\n{other}\t2\n")
    with pytest.raises(ValueError, match="radial boosts"):
        forecast.read_fom_ladder(records, path.name, read_radial=True)


def test_nonlimber_defaults_validate_component_without_camb(tmp_path):
    """The default switch table needs the specified likelihood only."""
    folder = tmp_path / "yamls"
    folder.mkdir()
    name = "survey.combo_3x2pt"
    settings = dict.fromkeys((key for _, key in nonlimber.NONLIMBER_ROWS), 1)
    example = {"likelihood": {name: settings}}
    (folder / "EXAMPLE_EVALUATE2.yaml").write_text(json.dumps(example))
    records = record_finder(tmp_path)
    result = nonlimber.table_nonlimber_defaults(
        records=records,
        likelihoods={"3x2pt": name},
        heading="Survey default",
    )
    assert "Survey default" in result and "low-rank SVD" in result
    with pytest.raises(ValueError, match="expected the likelihood"):
        nonlimber.table_nonlimber_defaults(
            records=records,
            likelihoods={"3x2pt": "other.combo_3x2pt"},
            heading="Different survey",
        )


def test_grid_without_selection_requires_explicit_choice(tmp_path):
    """A grid may report none. A required non-Limber choice may not."""
    records = record_finder(tmp_path)
    path = tmp_path / "scan.txt"
    path.write_text("# selected postprocessing setting: none (no row passed)\n")
    with pytest.raises(ValueError, match="no postprocessing setting"):
        native.selected_post(records, path.name)
    assert native.selected_post(records, path.name, allow_none=True) is None


def test_compact_layout_rejects_an_unshown_change():
    """Only a layout displaying the galaxy controls may leave these cells unused."""
    before = {"likelihood": {"integration_accuracy_gs": 1}, "camb": {}}
    after = {"likelihood": {"integration_accuracy_gs": 2}, "camb": {}}
    with pytest.raises(ValueError, match="integration_accuracy_gs"):
        native.check_rows(mcmc=before, post=after, probe="shear", column="LCDM")
    native.check_rows(
        mcmc=before,
        post=after,
        probe="shear",
        column="LCDM",
        rows=native.EXTENDED_TABLE1_ROWS,
    )


def test_failed_integration_only_cost_cannot_upgrade_by_default(tmp_path):
    """Some reports require a passing integration-only row at fixed CAMB settings."""
    choice = (0, 1, 1, 1)
    data = {
        "native_scan_choice": {"setting": choice},
        "results": {"integration": {"delta_chi2": 0.2}},
        "limit": 0.2,
    }
    with pytest.raises(ValueError, match="post integration setting alone fails"):
        native.lcdm_post_setting(
            records=record_finder(tmp_path),
            probe="shear",
            mcmc={},
            post_native={"setting": choice},
            cost=(data, "costs.json", "integration", "raised"),
        )


def test_survey_bias_prefixes():
    """The coordinate suffix identifies the bin for mixed-case survey names."""
    assert forecast.coordinate_title("survey_B1_8") == "$`b_8`$"
    assert forecast.coordinate_title("OTHER_KL_B1_10") == "$`b_10`$"
    with pytest.raises(ValueError, match="no README title"):
        forecast.coordinate_title("survey_B2_8")
