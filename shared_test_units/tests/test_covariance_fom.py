"""Check covariance convergence records without evaluating a cosmological model.

A fixed four-row data-vector Jacobian and four covariance archives exercise the
same file reader used after an LSST covariance run. The test computes the full
Fisher matrix independently, including a Gaussian prior and the likelihood's
retained-row order. All archives live in a temporary directory.
"""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pytest

from shared_test_units.covariance_fom import TRIALS, _rows, assignments, compare


# Four distinct rows make a changed row order visible to the Fisher calculation.
ROWS = np.array([[0, 2, 2], [1, 2, 2], [2, 0, 2], [3, 0, 0]])
# The two angular coordinates give the saved row labels their physical role.
COORDINATE = np.array([2.0, 8.0])
NAMES = np.array(["As_1e9", "omegam", "w", "w0pwa"])
JACOBIAN = np.array([
    [1.0, 0.2, 0.0, 0.1],
    [0.1, 1.1, 0.2, 0.0],
    [0.0, 0.1, 1.2, 0.3],
    [0.2, 0.0, 0.1, 1.3],
])
MIXING = np.array([
    [1.3, 0.0, 0.0, 0.0],
    [0.2, 1.2, 0.0, 0.0],
    [0.1, 0.1, 1.4, 0.0],
    [0.0, 0.2, 0.1, 1.1],
])


def _digest(path):
    """Return the SHA-256 digest used by the production file receipts.

    Arguments:
      path = path to an existing archive or plan.

    Returns:
      Lowercase hexadecimal digest of the exact file bytes.
    """
    return sha256(path.read_bytes()).hexdigest()


def _write_json(path, record):
    """Save a small receipt with the same JSON representation as the runner.

    Arguments:
      path = destination path inside the temporary run.
      record = JSON-compatible mapping of resolved inputs.

    Returns:
      Nothing. The destination is replaced.
    """
    path.write_text(json.dumps(record, allow_nan=False) + "\n")


def _run(
    folder,  # temporary directory holding the complete synthetic run
    factors=None,  # covariance scale by trial name
    widths=None,  # Gaussian-prior widths by derivative column
):
    """Write the four matrix archives and one fixed Fisher archive.

    Covariance scale is the only difference among trials. A diagonal prior
    is recorded in the Fisher archive so the comparison must use the saved
    width rather than a current default. Every receipt binds its matrix to
    both the plan and the derivative archive by SHA-256.

    Arguments:
      folder = empty temporary run directory.
      factors = optional mapping from trial name to positive covariance scale.
      widths = four prior widths; NaN means no Gaussian prior.

    Returns:
      Path to the synthetic run folder. Writes plan, derivatives, matrices,
      and all receipts beneath it.
    """
    if factors is None:
        factors = {
            "default": 1.0,
            "quadrature": 1.002,
            "tables": 1.003,
            "both": 1.004,
        }
    if widths is None:
        widths = np.array([np.nan, np.nan, np.nan, 0.8])
    run = Path(folder)
    derivative_dir = run / "derivatives"
    matrix_dir = run / "matrices"
    derivative_dir.mkdir(parents=True)
    matrix_dir.mkdir()
    plan = run / "plan.json"
    _write_json(plan, {"project": "lsst_y1", "trials": TRIALS})
    layout = {
        "size": 4,
        "space": "real",
        "native_rows": [0, 1, 2, 3],
        "covariance_rows": [3, 0, 2, 1],
        "observables": ROWS.tolist(),
        "coordinate": COORDINATE.tolist(),
    }
    fisher = derivative_dir / "fisher.npz"
    np.savez(
        file=fisher,
        rows=np.arange(4),
        derivatives=JACOBIAN,
        names=NAMES,
        gaussian_width=widths,
    )
    derivative_hash = _digest(fisher)
    plan_hash = _digest(plan)
    _write_json(derivative_dir / "inputs.json", {
        "layout": layout,
        "sha256": derivative_hash,
        "run": plan_hash,
    })
    base = MIXING @ MIXING.T
    for trial, controls in TRIALS.items():
        total = factors[trial] * base
        gaussian = 0.8 * total
        ssc = 0.15 * total
        cng = total - gaussian - ssc
        archive = matrix_dir / (trial + ".npz")
        settings = {
            "accuracy_boost": controls[0],
            "integration_accuracy": controls[1],
        }
        np.savez(
            file=archive,
            rows=ROWS,
            coordinate=COORDINATE,
            gaussian=gaussian,
            ssc=ssc,
            cng=cng,
            total=total,
            settings_json=json.dumps(settings),
        )
        _write_json(archive.with_suffix(".json"), {
            "trial": controls,
            "seconds": 1.0,
            "sha256": _digest(archive),
            "derivatives": derivative_hash,
            "plan": plan_hash,
        })
    return run


def _rewrite_matrix(
    run,  # synthetic run root
    trial,  # matrix archive to alter
    changes,  # replacement archive fields
):
    """Replace archive fields while keeping its receipt digest current.

    This separates validation of archive content from the earlier digest
    check: a corrupt matrix cannot pass merely because its receipt matches.

    Arguments:
      run = synthetic run root.
      trial = one of the four saved trial names.
      changes = mapping of replacement NumPy archive fields.

    Returns:
      Nothing. Replaces one archive and its receipt.
    """
    archive = run / "matrices" / (trial + ".npz")
    with np.load(archive, allow_pickle=False) as data:
        fields = {name: data[name] for name in data.files}
    fields.update(changes)
    np.savez(file=archive, **fields)
    receipt_path = archive.with_suffix(".json")
    receipt = json.loads(receipt_path.read_text())
    receipt["sha256"] = _digest(archive)
    _write_json(receipt_path, receipt)


def test_compare_files_use_full_fisher_and_prior(tmp_path):
    """The saved forecast agrees with a direct full-Fisher inverse."""
    run = _run(tmp_path / "case")
    assert 0 == compare(run)
    result = json.loads((run / "convergence.json").read_text())
    assert "default" == result["selected"]
    assert set(TRIALS) == set(result["metrics"])
    active = [3, 0, 2, 1]
    for trial, metrics in result["metrics"].items():
        with np.load(run / "matrices" / (trial + ".npz")) as archive:
            covariance = archive["total"][np.ix_(active, active)]
        fisher = JACOBIAN.T @ np.linalg.solve(covariance, JACOBIAN)
        fisher[3, 3] += 1.0 / 0.8 ** 2
        parameter_covariance = np.linalg.inv(fisher)
        dark = parameter_covariance[np.ix_([2, 3], [2, 3])]
        projection = np.array([[1.0, 0.0], [-1.0, 1.0]])
        dark = projection @ dark @ projection.T
        free_amplitude = parameter_covariance[:2, :2]
        lcdm = np.linalg.inv(fisher[:2, :2])
        np.testing.assert_allclose(metrics["marginal"]["w0_wa"], dark)
        np.testing.assert_allclose(metrics["marginal"]["As_Om_w0wa"],
                                   free_amplitude)
        np.testing.assert_allclose(metrics["marginal"]["As_Om_lcdm"], lcdm)
        for index, name in enumerate(NAMES):
            np.testing.assert_allclose(metrics["sigma"][name],
                                       np.sqrt(parameter_covariance[index, index]))
        for target, plane in metrics["marginal"].items():
            expected = 1.0 / np.sqrt(np.linalg.det(plane))
            np.testing.assert_allclose(metrics["fom"][target], expected)


@pytest.mark.parametrize("field,value", [
    ("rows", ROWS[[1, 0, 2, 3]]),
    ("coordinate", COORDINATE[::-1]),
    ("settings_json", json.dumps({"accuracy_boost": 2, "integration_accuracy": 1})),
])
def test_compare_rejects_swapped_metadata(tmp_path, field, value):
    """Matching hashes cannot conceal wrong row, bin, or control labels."""
    run = _run(tmp_path / "case")
    _rewrite_matrix(run=run, trial="default", changes={field: value})
    with pytest.raises((AssertionError, ValueError)):
        compare(run)


def test_compare_rejects_changed_prior_and_stale_digest(tmp_path):
    """A changed Fisher prior or a matrix without its receipt is rejected."""
    run = _run(tmp_path / "case")
    archive = run / "derivatives" / "fisher.npz"
    with np.load(archive, allow_pickle=False) as data:
        fields = {name: data[name] for name in data.files}
    fields["gaussian_width"] = np.array([np.nan, np.nan, np.nan, 0.4])
    np.savez(file=archive, **fields)
    with pytest.raises(ValueError, match="Derivative archive"):
        compare(run)
    run = _run(tmp_path / "other")
    receipt = run / "matrices" / "default.json"
    record = json.loads(receipt.read_text())
    record["sha256"] = "0" * 64
    _write_json(receipt, record)
    with pytest.raises(ValueError, match="Stale or damaged"):
        compare(run)


def test_compare_rejects_incomplete_or_mixed_output(tmp_path):
    """All four complete matrices must belong to the same derivative run."""
    run = _run(tmp_path / "case")
    (run / "matrices" / "both.npz").unlink()
    with pytest.raises(FileNotFoundError):
        compare(run)
    run = _run(tmp_path / "other")
    receipt = run / "matrices" / "tables.json"
    record = json.loads(receipt.read_text())
    record["plan"] = "0" * 64
    _write_json(receipt, record)
    with pytest.raises(ValueError, match="Stale or damaged"):
        compare(run)


def test_compare_rejects_bad_component_sum_and_full_matrix(tmp_path):
    """Even a cut row must belong to a physical, complete full covariance."""
    run = _run(tmp_path / "case")
    _rewrite_matrix(run=run, trial="default", changes={"ssc": np.zeros((4, 4))})
    with pytest.raises(AssertionError):
        compare(run)
    run = _run(tmp_path / "other")
    bad = np.eye(4)
    bad[0, 1] = 2.0
    bad[1, 0] = 2.0
    _rewrite_matrix(run=run, trial="default", changes={
        "gaussian": bad,
        "ssc": np.zeros((4, 4)),
        "cng": np.zeros((4, 4)),
        "total": bad,
    })
    with pytest.raises(np.linalg.LinAlgError):
        compare(run)


@pytest.mark.parametrize("size,expected", [
    (1, ("both", "tables", "quadrature", "default")),
    (2, ("both", "tables", "default", "quadrature")),
    (3, ("quadrature", "tables", "both", "default")),
    (4, ("both", "tables", "quadrature", "default")),
])
def test_assignments_cover_each_trial_once(size, expected):
    """One through four ranks each receive all four trials exactly once."""
    schedule = assignments(size=size)
    assert expected == schedule
    assert set(TRIALS) == set(schedule)
    assert 4 == len(set(schedule))


def test_compare_requires_both_controls_and_strict_limit(tmp_path):
    """A one-control match cannot hide a failing other control or certify itself."""
    run = _run(tmp_path / "case", factors={
        "default": 1.0,
        "quadrature": 1.0,
        "tables": 1.03,
        "both": 1.0,
    })
    assert 1 == compare(run)
    result = json.loads((run / "convergence.json").read_text())
    assert result["selected"] is None
    assert result["trials"]["quadrature"]["passed"] is None
    assert result["trials"]["tables"]["passed"] is None
    assert result["trials"]["both"]["passed"] is None
    run = _run(tmp_path / "below", factors={
        "default": 1.0,
        "quadrature": 1.009,
        "tables": 1.009,
        "both": 1.009,
    })
    assert 0 == compare(run)
    run = _run(tmp_path / "above", factors={
        "default": 1.0,
        "quadrature": 1.011,
        "tables": 1.011,
        "both": 1.011,
    })
    assert 1 == compare(run)


def test_lsst_retained_mask_keeps_observable_identity():
    """The shipped LSST mask retains only rows with covariance identities.

    The real 1560-row mask gives a model-free check that selected galaxy–shear
    pairs map to the reduced covariance layout without changing probe or bin.
    """
    project = Path(__file__).resolve().parents[5] / "projects" / "lsst_y1"
    mask_file = project / "tests/frozen/data/lsst_y1_M1_GGLOLAP0.05.mask"
    mask_table = np.loadtxt(mask_file)
    np.testing.assert_array_equal(mask_table[:, 0], np.arange(1560))
    mask = mask_table[:, 1].astype(bool)
    all_pairs = [(lens, source) for lens in range(5) for source in range(5)]
    native = _rows(lenses=5, sources=5, ggl=all_pairs, space="real")
    included = []
    for pair_index, pair in enumerate(all_pairs):
        first = (30 + pair_index) * 26
        if np.any(mask[first:first + 26]):
            included.append(pair)
    measured = _rows(lenses=5, sources=5, ggl=included, space="real")
    assert (60, 3) == native.shape
    assert 1560 == mask.size
    lookup = {tuple(row): index for index, row in enumerate(measured)}
    mapped = []
    for row in np.flatnonzero(mask):
        observable, angular = divmod(int(row), 26)
        identity = tuple(native[observable])
        assert identity in lookup
        mapped.append(lookup[identity] * 26 + angular)
    assert len(mapped) == len(set(mapped))
    assert len(included) < len(all_pairs)
