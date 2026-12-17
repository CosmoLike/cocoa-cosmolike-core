"""Check which YAML receives a setting that an example inherits."""

import pytest
from cobaya.yaml import yaml_load_file

from shared_test_units import survey_settings as settings


def _project(folder):
    """Create two examples inheriting the same control from one class."""
    (folder / "likelihood").mkdir()
    (folder / "mcmc").mkdir()
    (folder / "likelihood/shear.yaml").write_text("accuracyboost: 1\n")
    for example, dark_energy in (
        ("fixed.yaml", "value: -1"),
        ("mcmc/EXAMPLE_MCMC3.yaml", "prior: {min: -2, max: 0}"),
    ):
        (folder / example).write_text(
            f"params:\n  w:\n    {dark_energy}\n"
            "likelihood:\n  survey.shear:\n    lmax: 50000\n"
        )


@pytest.mark.parametrize("separate", [False, True])
def test_inherited_keys_follow_selection_owner(tmp_path, separate):
    """Each runner must keep its class default and its independent override."""
    _project(tmp_path)
    fixed = "fixed.yaml"
    varying = "mcmc/EXAMPLE_MCMC3.yaml"
    if separate:
        class_owner, override = fixed, varying
        examples = settings.WORKING_EXCLUDED
    else:
        class_owner, override = varying, fixed
        examples = None
    # Separate w0wa selections report absent overrides as None. Joint
    # selections report the effective inherited value for the same key.
    current = "None" if separate else "1"
    report = tmp_path / "recommended_settings.tsv"
    report.write_text(
        "\t".join(settings.WORKING_REPORT_COLUMNS) + "\n"
        f"{class_owner}\tlikelihood/survey.shear\taccuracyboost\t1\t2\tclass\n"
        f"{override}\tlikelihood/survey.shear\taccuracyboost\t{current}\t3\toverride\n"
    )
    made, refused = settings.apply_report(
        report=report, project=tmp_path, separate_examples=examples,
    )
    assert len(made) == 2 and not refused
    assert yaml_load_file(str(tmp_path / "likelihood/shear.yaml"))["accuracyboost"] == 2
    for example in (fixed, varying):
        block = yaml_load_file(str(tmp_path / example))["likelihood"]["survey.shear"]
        assert block.get("accuracyboost", 2) == (3 if example == override else 2)
        assert ("accuracyboost" in block) == (example == override)


def test_conflicting_class_defaults_write_nothing(tmp_path):
    """Two recommendations for the same inherited key must agree."""
    _project(tmp_path)
    other = tmp_path / "other.yaml"
    other.write_bytes((tmp_path / "fixed.yaml").read_bytes())
    report = tmp_path / "recommended_settings.tsv"
    report.write_text(
        "\t".join(settings.WORKING_REPORT_COLUMNS) + "\n"
        "fixed.yaml\tlikelihood/survey.shear\taccuracyboost\t1\t2\tfirst\n"
        "other.yaml\tlikelihood/survey.shear\taccuracyboost\t1\t3\tsecond\n"
    )
    with pytest.raises(ValueError, match="from two examples"):
        settings.apply_report(
            report=report, project=tmp_path,
            separate_examples=settings.WORKING_EXCLUDED,
        )
    assert (tmp_path / "likelihood/shear.yaml").read_text() == "accuracyboost: 1\n"
