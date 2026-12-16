"""Read the records used by several data-vector README tables.

A driver supplies the lookup for one run. The source path travels with
the data so the caller can identify an incomplete or inconsistent record.
"""

import json

import yaml


# The run's working copies of the Evaluate examples: the MCMC settings the
# run recommends (its selections write into them; recommended_settings.tsv
# lists where they differ from tests/baseline_yamls).
EXAMPLE_YAMLS = {
    "shear": "yamls/EXAMPLE_EVALUATE1.yaml",
    "3x2pt": "yamls/EXAMPLE_EVALUATE2.yaml",
}


def read_json(
    records,  # lookup for this run
    relative,  # record path under the run
):
    """Return the parsed content of a JSON record.

    Arguments:
      records  = function(relative) -> absolute path.
      relative = the record path, relative to RUN/tests (or RUN).

    Returns:
      (content, path): the parsed JSON and the file it came from.

    Raises:
      FileNotFoundError from records when the run has no such file.
      ValueError when the file is not valid JSON.
    """
    path = records(relative)
    with open(path, encoding="utf-8") as stream:
        try:
            content = json.load(stream)
        except json.JSONDecodeError as error:
            raise ValueError(f"{path} is not valid JSON: {error}") from error
    return content, path


def read_text(
    records,  # lookup for this run
    relative,  # record path under the run
):
    """Return the lines of a text record.

    Arguments:
      records  = function(relative) -> absolute path.
      relative = the record path, relative to RUN/tests (or RUN).

    Returns:
      (lines, path): the lines without their newline and the file.

    Raises:
      FileNotFoundError from records when the run has no such file.
    """
    path = records(relative)
    with open(path, encoding="utf-8") as stream:
        lines = stream.read().splitlines()
    return lines, path


def read_example(
    records,  # lookup for this run
    probe,  # shear or 3x2pt
    likelihoods,  # exact component names declared by the project
):
    """Read one working example and verify its probe before reading settings."""
    path = records(EXAMPLE_YAMLS[probe])
    with open(path, encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    names = list(data["likelihood"])
    expected = likelihoods[probe]
    if names != [expected]:
        raise ValueError(f"{path}: expected the likelihood {expected}, found {names}")
    return data, path


def example_settings(
    records,  # lookup for this run
    probe,  # shear or 3x2pt
    likelihoods,  # exact component names declared by the project
):
    """Return the numerical controls from the likelihood and CAMB blocks."""
    data, path = read_example(records=records, probe=probe, likelihoods=likelihoods)
    try:
        camb = data["theory"]["camb"]["extra_args"]
    except KeyError as error:
        raise ValueError(f"{path}: missing CAMB extra_args") from error
    return {
        "likelihood": dict(data["likelihood"][likelihoods[probe]]),
        "camb": dict(camb),
    }
