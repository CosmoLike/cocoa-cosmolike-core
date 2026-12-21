"""Roman-like Fourier 3x2pt with predictions at the MCMC multipole centers."""

from _common import run_example
from _optical import roman_sample, roman_survey, three_probes


def survey_inputs():
    """Define the analytic sample, bias and measured lens-source pairs."""
    nz = roman_sample(z0=0.144, alpha=0.682, scatter=0.02)
    survey = roman_survey(nz, [1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2., 2.1])

    # Omit the nine lens-source pairs absent from the MCMC measurement.
    excluded = [(4, 0), (5, 0), (6, 0), (6, 1), (6, 2),
                (7, 0), (7, 1), (7, 2), (7, 3)]
    return survey, excluded


def compute(threads=4):
    """Compute EE, galaxy-E and galaxy-galaxy spectra at 15 multipoles."""
    survey, excluded = survey_inputs()
    data, _ = three_probes(threads, survey, excluded)

    # Only probes containing galaxy positions have the ell < 2000 cut.
    data["mask"] = (data["probe"] == "EE") | (data["ell"] < 2000)
    return data


if __name__ == "__main__":
    run_example(compute, __doc__)
