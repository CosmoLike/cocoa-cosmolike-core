"""Check explicit project test inputs without importing a compiled likelihood."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from shared_test_units.redshift import _physical_covariance
from shared_test_units.survey_projections import variants
from shared_test_units.survey_test_settings import load
from shared_test_units.tests.test_survey_projections import FakeInterface, FakeLike


class TestSurveyTestSettings(unittest.TestCase):
    """Each project path selects its own declarations in one process."""

    def test_loads_project_path_without_module_cache(self):
        """Two project files with the same basename retain separate choices."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, value in (("first", 1), ("second", 2)):
                tests = root / name / "tests"
                tests.mkdir(parents=True)
                (tests / "survey_test_settings.py").write_text(
                    f"SETTINGS = {{'example': {value}}}\n"
                )
            self.assertEqual(load(project=root / "first")["example"], 1)
            self.assertEqual(load(project=root / "second")["example"], 2)

    def test_missing_project_declaration_fails(self):
        """A missing survey input cannot borrow another project's setting."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "missing"):
                load(project=Path(directory))

    def test_missing_mandatory_choice_fails(self):
        """An omitted block roster cannot silently disable block checks."""
        with tempfile.TemporaryDirectory() as directory:
            tests = Path(directory) / "tests"
            tests.mkdir()
            (tests / "survey_test_settings.py").write_text(
                "SETTINGS = {}\n"
            )
            with self.assertRaisesRegex(ValueError, "missing block_cases"):
                load(project=Path(directory), required=("block_cases",))

    def test_redshift_covariance_uses_project_declaration(self):
        """A metric label comes from the selected project's declared inputs."""
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "survey"
            tests = project / "tests"
            tests.mkdir(parents=True)
            (tests / "survey_test_settings.py").write_text(
                "SETTINGS = {'redshift_physical_covariance': False}\n"
            )
            harness = SimpleNamespace(__file__=str(tests / "cocoa_test_utils.py"))
            self.assertFalse(_physical_covariance(harness=harness, project="survey"))
            with self.assertRaisesRegex(ValueError, "not another"):
                _physical_covariance(harness=harness, project="another")

    def test_lowrank_projection_cap_is_explicit(self):
        """The supplied low-rank cap controls the matched gg engine pair."""
        like = FakeLike()
        like.nonlimber_lowrank_lmax = 4000
        native = FakeInterface(like)
        native.state["lowrank_lmax"] = 4000
        results = variants(
            like=like,
            ci=native,
            read_vector=native.read_vector,
            active=("gg",),
            gg_cap_source="lowrank",
        )
        self.assertTrue(
            any(name.startswith("gg:SVD; lmax_nonlimber=4000") for name in results)
        )
        self.assertEqual(like.lmax_nonlimber, 150)


if __name__ == "__main__":
    unittest.main()
