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


def test_check_settings_follow_the_study_and_the_endpoint_suite(tmp_path):
    """Each run of the two checks gets one row, with the values of their code."""
    from shared_test_units.nonlimber_bias import (
        COMPARE_MODES,
        FISHER_ACCURACYBOOST,
        RADIAL_FACTOR,
        RADIAL_MODES,
        BiasStudy,
    )
    from shared_test_units.suites import NONLIMBER_ENDPOINT_ENGINES

    name = "survey.combo_3x2pt"
    folder = tmp_path / "yamls"
    folder.mkdir()
    example = {"likelihood": {name: {"nonlimber_accuracyboost": 2}}}
    (folder / "EXAMPLE_EVALUATE2.yaml").write_text(json.dumps(example))
    study = BiasStudy(
        likelihood=name,
        linear_names=(),
        bias_names=(),
        dimension=1,
        amplitude=1.,
        cap=250,
        radial=1,
        fisher_integration=4,
        sizes_getter="sizes",
        compare_caps=(225,),
    )
    text = nonlimber.table_check_settings(records=record_finder(tmp_path), study=study)
    rows = text.split("\n")[2:]
    count = 1 + 2 * len(COMPARE_MODES) + 2 * len(RADIAL_MODES)
    assert len(rows) == count + len(NONLIMBER_ENDPOINT_ENGINES)
    boost = nonlimber.setting_text(FISHER_ACCURACYBOOST)
    assert f"`accuracyboost` {boost}, `integration_accuracy` 4" in rows[0]
    assert "`lmax_nonlimber` 225" in rows[1 + len(COMPARE_MODES)]
    finer = nonlimber.setting_text(RADIAL_FACTOR * 2)
    assert rows[count - 1].endswith(f"`nonlimber_accuracyboost` {finer} |")
    assert "`nonlimber_zmax`" in rows[-1]

    example["likelihood"][name]["nonlimber_accuracyboost"] = 0
    (folder / "EXAMPLE_EVALUATE2.yaml").write_text(json.dumps(example))
    with pytest.raises(ValueError, match="positive number"):
        nonlimber.table_check_settings(records=record_finder(tmp_path), study=study)


def test_emul2_caps_list_every_support_prior():
    """Each support prior of the shared box appears with its bound."""
    from shared_test_units.emulator import EMULATOR_BOX_CAPS, EMULATOR_OMEGABH2_BOUND

    text = forecast.table_emul2_caps(records=None)
    assert "`emulator_omegabh2_cap`" in text
    assert forecast.setting_text(EMULATOR_OMEGABH2_BOUND) in text
    for name, cap in EMULATOR_BOX_CAPS.items():
        assert f"`{name}`" in text
        assert forecast.setting_text(cap[3]) in text


def test_reference_rows_need_the_mcmc_camb_and_k_range():
    """A reference may raise CosmoLike settings, never CAMB or the k range."""
    mcmc = {
        "likelihood": {"accuracyboost": 1.0, "kmax_boltzmann": 5.0, "lmax": 50000,
                       "integration_accuracy": 0},
        "camb": {"AccuracyBoost": 1.05},
    }
    reference = {
        "likelihood": {"accuracyboost": 2.0, "kmax_boltzmann": 2.5, "lmax": 200000,
                       "integration_accuracy": 7},
        "camb": {"AccuracyBoost": 1.05},
    }
    scan = {"mcmc_controls": mcmc, "reference_controls": reference,
            "keys": ["integration_accuracy"]}
    raised = forecast.raised_controls(scan=scan, name="reference_controls", path="scan")
    assert raised == {"accuracyboost": 2.0, "lmax": 200000}
    reference["likelihood"]["kmax_boltzmann"] = 5.0
    with pytest.raises(ValueError, match="k up to"):
        forecast.raised_controls(scan=scan, name="reference_controls", path="scan")
    reference["likelihood"]["kmax_boltzmann"] = 2.5
    reference["camb"] = {"AccuracyBoost": 2.0}
    with pytest.raises(ValueError, match="changes CAMB"):
        forecast.raised_controls(scan=scan, name="reference_controls", path="scan")


def test_rung_settings_give_the_matter_power_range(tmp_path):
    """The wavenumber column takes the larger of the request and the CAMB kmax."""
    folder = tmp_path / "fom_shear" / "fisher"
    (folder / "higher").mkdir(parents=True)
    (folder / "fom_accuracy.tsv").write_text(
        "# selected Fisher setting: Higher (higher)\n"
        "target\tsetting\tnumerical_settings_file\n"
        "A\tDefault\tnumerical_settings.txt\n"
        "A\tHigher\thigher/numerical_settings.txt\n")
    (folder / "numerical_settings.txt").write_text(
        "likelihood={'accuracyboost': 1.0, 'kmax_boltzmann': 5.0}\nCAMB={'kmax': 10}\n")
    (folder / "higher" / "numerical_settings.txt").write_text(
        "likelihood={'accuracyboost': 3.0, 'kmax_boltzmann': 5.0}\nCAMB={'kmax': 10}\n")
    rungs = forecast.fom_rung_settings(records=record_finder(tmp_path), probe="shear")
    assert list(rungs) == ["Default", "Higher"]
    assert forecast.power_limit(rung=rungs["Default"], where="Default") == 10
    assert forecast.power_limit(rung=rungs["Higher"], where="Higher") == 15
    (folder / "higher" / "numerical_settings.txt").write_text("CAMB={'kmax': 10}\n")
    with pytest.raises(ValueError, match="no line likelihood="):
        forecast.fom_rung_settings(records=record_finder(tmp_path), probe="shear")
