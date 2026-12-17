"""Check prior-bounded joint draws in the legacy non-Limber bias study.

The analytic archive exercises the production bounded sampler and point walk
without constructing a survey likelihood. Run with pytest test_bounded_bias.py.
"""

from dataclasses import dataclass
import hashlib

import numpy as np
import pytest

from shared_test_units.common import check_focused_groups
from shared_test_units.nonlimber_bias import (
    BOUNDED_BIAS_METHOD,
    BiasStudy,
    _check_bounded_points,
    _receipt_differences,
    describe,
    seed_study,
)


@dataclass(frozen=True)
class _AnalyticStudy(BiasStudy):
    """Provide a two-coordinate study with one independently varying bias."""

    def configuration(self, u, mode):
        """Return the same complete prior and center for every test call."""
        if mode != "fisher":
            raise ValueError("The analytic study only defines Fisher inputs.")
        info = {
            "params": {
                "omegam": {"prior": {"min": 0.2, "max": 0.45}},
                "toy_B2_1": {"prior": {"min": -3., "max": 3.}},
            },
            "prior": {},
            "likelihood": {},
        }
        return info, {"omegam": 0.31, "toy_B2_1": 0.7}, {}


def _study():
    """Make the minimal declared free-bias study for the analytic archive."""
    return _AnalyticStudy(
        likelihood="toy",
        linear_names=("toy_B1_1",),
        bias_names=("toy_B2_1",),
        dimension=2,
        amplitude=2.,
        cap=225,
        radial=1,
        fisher_integration=1,
        sizes_getter="",
    )


def _archive(folder, study):
    """Write a positive definite full Fisher with finite joint prior bounds."""
    info, center, _ = study.configuration(None, "fisher")
    names = list(center)
    (folder / "fisher_config.yaml").write_text(describe(info, center))
    np.savez_compressed(
        folder / "fisher.npz",
        names=names,
        center=list(center.values()),
        lower=[0.2, -3.],
        upper=[0.45, 3.],
        fisher=[[1000., 10.], [10., 3.]],
    )


def test_point_stage_uses_bounded_joint_metric(tmp_path):
    """The focused radii and saved covariance come from the bounded integral."""
    study = _study()
    _archive(tmp_path, study)
    study.point_stage(u=None, output=tmp_path)
    with np.load(tmp_path / "fisher.npz") as fisher:
        names = fisher["names"].tolist()
        center = fisher["center"]
        raw_covariance = np.linalg.inv(fisher["fisher"])
    with np.load(tmp_path / "bias_points.npz") as points:
        assert points["values"].shape == (50, 2)
        assert points["group"].tolist() == ["prior"] * 25 + ["focused"] * 25
        assert points["bounded_method"].item() == BOUNDED_BIAS_METHOD
        covariance = points["bounded_covariance"]
        assert not np.allclose(covariance, raw_covariance)
        assert _check_bounded_points(points, tmp_path, names, center)
        inner = check_focused_groups(
            radius2=points["mahalanobis2"][25:],
            dimension=2,
            label="analytic bias points",
            inner=points["focused_inner"],
        )
        assert sum(inner) == 13
        assert np.ptp(points["values"][25:], axis=0).min() > 0
        assert points["bounded_covariance_sha256"].item() == hashlib.sha256(
            covariance.tobytes(),
        ).hexdigest()
    archive = tmp_path / "bounded_samples.npz"
    before = archive.stat().st_mtime_ns
    study.contour_stage(output=tmp_path)
    assert archive.stat().st_mtime_ns == before
    assert (tmp_path / "bias_contours.json").is_file()
    archive.unlink()
    with np.load(tmp_path / "bias_points.npz") as points:
        assert _check_bounded_points(points, tmp_path, names, center)
    study.contour_stage(output=tmp_path)
    assert archive.is_file()


def test_new_metric_and_provenance_are_required(tmp_path):
    """A changed radius, covariance, source hash or partial method fails."""
    study = _study()
    _archive(tmp_path, study)
    study.point_stage(u=None, output=tmp_path)
    with np.load(tmp_path / "bias_points.npz") as saved:
        original = {name: saved[name] for name in saved.files}
    with np.load(tmp_path / "fisher.npz") as fisher:
        names = fisher["names"].tolist()
        center = fisher["center"]
    for key in ("mahalanobis2", "bounded_covariance"):
        altered = dict(original)
        altered[key] = altered[key].copy()
        altered[key].flat[0] += 0.1
        np.savez_compressed(tmp_path / "altered.npz", **altered)
        with np.load(tmp_path / "altered.npz") as table:
            with pytest.raises((AssertionError, ValueError)):
                _check_bounded_points(table, tmp_path, names, center)
    altered = dict(original)
    altered["bounded_source_sha256"] = "wrong source"
    np.savez_compressed(tmp_path / "altered.npz", **altered)
    with np.load(tmp_path / "altered.npz") as table:
        with pytest.raises(ValueError, match="source changed"):
            _check_bounded_points(table, tmp_path, names, center)
    partial = dict(original)
    partial.pop("bounded_covariance")
    np.savez_compressed(tmp_path / "altered.npz", **partial)
    with np.load(tmp_path / "altered.npz") as table:
        with pytest.raises(ValueError, match="Incomplete bounded-bias provenance"):
            _check_bounded_points(table, tmp_path, names, center)
    (tmp_path / "bounded_samples.npz").write_bytes(b"mismatched archive")
    with np.load(tmp_path / "bias_points.npz") as table:
        assert _check_bounded_points(table, tmp_path, names, center)
    with pytest.raises(ValueError):
        study.contour_stage(output=tmp_path)


def test_legacy_point_record_keeps_its_validation_path(tmp_path):
    """A published record without bounded fields remains a legacy record."""
    np.savez_compressed(tmp_path / "legacy.npz", names=["x"], values=[[0.]])
    with np.load(tmp_path / "legacy.npz") as table:
        assert not _check_bounded_points(table, tmp_path, ["x"], np.array([0.]))


def test_published_seed_omits_large_sampling_cloud(tmp_path):
    """The cloud remains local even when an older publication contains one."""
    published = tmp_path / "published"
    published.mkdir()
    (published / "fisher.npz").write_bytes(b"small input")
    (published / "bounded_samples.npz").write_bytes(b"obsolete cloud")
    target = tmp_path / "seeded"
    seed_study(output=target, published=published)
    assert sorted(path.name for path in target.iterdir()) == ["fisher.npz"]


def test_fresh_legacy_receipt_still_requires_bounded_redraw():
    """Matching legacy hashes cannot certify a new bounded point bank."""
    legacy = {"grid": "same", "point_metric": "legacy_raw_fisher"}
    assert _receipt_differences(saved=legacy, today=legacy) == ["point_metric"]
    current = {"grid": "same", "point_metric": BOUNDED_BIAS_METHOD}
    assert _receipt_differences(saved=current, today=current) == []


class _RootComm:
    """Record the two rank-zero broadcasts without starting MPI workers."""

    def __init__(self):
        """Start with an empty broadcast log."""
        self.values = []

    def Get_rank(self):
        """Identify the local process as rank zero."""
        return 0

    def bcast(self, value, root):
        """Record the failure and covariance messages in their collective order."""
        assert root == 0
        self.values.append(value)
        return value


def test_bounded_sampling_failure_is_broadcast(tmp_path):
    """A failed root integration reaches peers before point drawing starts."""
    study = _study()
    _archive(tmp_path, study)
    with np.load(tmp_path / "fisher.npz") as saved:
        bad = {name: saved[name] for name in saved.files}
    bad["fisher"] = np.diag([1000., -1.])
    np.savez_compressed(tmp_path / "fisher.npz", **bad)
    comm = _RootComm()
    with pytest.raises(ValueError, match="Rank 0 bounded-Fisher sampling failed"):
        study.point_stage(u=None, output=tmp_path, comm=comm)
    assert len(comm.values) == 2
    assert comm.values[0] is not None
    assert comm.values[1] is None
    assert not (tmp_path / "bias_points.npz").exists()
