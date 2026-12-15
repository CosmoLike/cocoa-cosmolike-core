"""Write a survey accuracy case as a run-local Fisher benchmark.

The accuracy run draws its focused points from a Fisher region. This
small command resolves one case of the project's accuracy_run.py CASES
table, fixes its dark-energy choice, and saves the exact probe
configuration as a run-local benchmark YAML, so the run can compute a
Fisher reference that matches the case it will test. The driver calls
it in a separate process to keep the thread settings it pins at import.
"""

import argparse
import importlib.util
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"

from cobaya.yaml import yaml_dump, yaml_load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from shared_test_units.survey_accuracy import configuration
from shared_test_units.survey_test_settings import load as load_survey_settings


def prepare(
    project,  # project directory
    label,  # key in tests/data_vector/accuracy_run.py CASES
    output,  # run-local benchmark YAML
):
    """Resolve a fixed-dark-energy case and save its exact probe configuration."""
    cases_path = project / "tests/data_vector/accuracy_run.py"
    spec = importlib.util.spec_from_file_location("survey_accuracy_run", cases_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load survey cases from {cases_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if label not in module.CASES:
        raise ValueError(f"Unknown Fisher case {label} in {cases_path}")
    case = module.CASES[label]
    declarations = load_survey_settings(
        project=project,
        required=(
            "fisher_keep_dark_energy",
            "fisher_amplitude_benchmark",
            "fisher_remove_amplitude_cut",
        ),
    )
    interface = Path(os.environ.get("COCOA_TEST_INTERFACE_DIR", project / "interface"))
    sys.path.insert(0, str(interface))
    sys.path.insert(0, str(project / "tests"))
    sys.path.insert(0, str(project.parents[1] / "cobaya"))
    info = configuration(project=project, case=case)
    params = info["params"]
    center = info["sampler"]["evaluate"]["override"]
    for name in ("w", "w0pwa"):
        specification = params.get(name)
        if not isinstance(specification, dict):
            raise ValueError(f"{label} has no {name} specification")
        if "prior" in specification:
            if center.get(name) != -1.0:
                raise ValueError(f"{label} needs an LCDM center with {name}=-1")
            if not declarations["fisher_keep_dark_energy"]:
                params[name] = {"value": -1.0, "latex": specification.get("latex", name)}
                center.pop(name)
        elif specification.get("value") != -1.0:
            raise ValueError(f"{label} needs fixed {name}=-1 for an LCDM Fisher summary")
    amplitude_file = declarations["fisher_amplitude_benchmark"]
    if amplitude_file is not None and "gg" in case.active:
        from compare_emulator_camb import AMPLITUDE_BIAS_CUTS

        prior = info.get("prior", {})
        if "amplitude_cut" not in prior:
            raise ValueError(f"{label} needs the clustering amplitude prior")
        benchmark = project / "tests/fisher_reference" / amplitude_file
        split = yaml_load_file(str(benchmark))["prior"]
        del prior["amplitude_cut"]
        for name in AMPLITUDE_BIAS_CUTS:
            if name not in split or name in prior:
                raise ValueError(f"{benchmark} needs the declared {name} prior")
            prior[name] = split[name]
        info["prior"] = prior
    if declarations["fisher_remove_amplitude_cut"]:
        from compare_emulator_camb import remove_redundant_amplitude_cut

        remove_redundant_amplitude_cut(info, info)
    if not output.is_relative_to(project / "chains"):
        raise ValueError(f"Fisher benchmark must stay below {project / 'chains'}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml_dump(info))
    print(f"Prepared {output}", flush=True)


def main():
    """Parse --project, --case and --output, then write the benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    project = args.project.resolve()
    output = args.output.resolve()
    prepare(project=project, label=args.case, output=output)


if __name__ == "__main__":
    main()
