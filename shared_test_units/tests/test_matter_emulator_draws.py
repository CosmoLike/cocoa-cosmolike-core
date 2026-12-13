"""Check how the emulator comparison and the N-models check choose points.

The tests use toy models and toy configurations (no CAMB, no compiled
interface), so they run in seconds:
  - test_window_draws_keep_failures: the sigma8 window keeps the first
    n_models candidates inside it, counts the others as discarded, and
    keeps a point whose evaluation failed (nonfinite likelihood or
    sigma8, an exception), so the scoring run records the failure;
  - test_window_draws_cap: a window no candidate enters stops after
    20 n_models candidates;
  - test_nmodels_box_override_skips_unsampled: a box override for a
    parameter the example fixes, or gives a Gaussian prior, is skipped,
    and the overridden box is the one drawn from;
  - test_nmodels_current_info_keeps_example_settings: the ordinary side
    of the current-prior N-models check is the example as its samplers
    run it (its CAMB settings and its IA model); only the pushed side
    adds the high-accuracy settings, never lowering a CAMB control;
  - test_gaussian_prior_draws: the parameters with Gaussian priors are
    drawn from those priors (truncnorm bounds and hard cuts kept), the
    same seed gives the same values and the other values stay;
  - test_stress_point_table_gaussian_record: the reader of the broad
    N-models table redraws a table's Gaussian-prior columns from the row
    seeds and refuses a changed one.

Run this file with pytest from the activated Cocoa environment.
"""

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
from cobaya.yaml import yaml_dump

from shared_test_units import (
    CocoaTestHarness,
    _inside_sigma8_window,
    _matter_emulator_window_draws,
)
from shared_test_units.emulator import (
    _matter_emulator_emul2_example,
    _matter_emulator_reference_complete,
    _matter_emulator_score_counts,
    draw_matter_emulator_focused_points,
)

WINDOW = (0.6, 1.0)


def test_excluded_finite_row_cannot_inflate_e5_pass_count():
    """An unsupported row stays excluded and leaves the reference incomplete."""
    distances = np.array([0.1, 0.01, 2.0, np.nan])
    scored = np.array([True, False, True, True])
    counts = _matter_emulator_score_counts(distances, scored, limit=1.0)
    assert counts["scored"] == 3
    assert counts["passed"] == 1
    assert counts["below"][0.2] == 1
    assert counts["at_least_four"] == 0
    complete = _matter_emulator_reference_complete(
        scored,
        finite_reference=np.array([True, True, True, False]),
        camb_sigma8=np.array([0.8, 0.8, 0.9, np.nan]),
        sigma8_window=WINDOW,
    )
    assert complete.tolist() == [True, False, True, False]
    assert not complete.all()


def test_unknown_dark_energy_model_has_no_implicit_emul2_match(tmp_path):
    """A non-CPL expansion needs a declared support adapter."""
    info = {
        "params": {},
        "theory": {"camb": {"extra_args": {"dark_energy_model": "oscillatory"}}},
    }
    with pytest.raises(ValueError, match="explicit support adapter"):
        _matter_emulator_emul2_example(tmp_path, info, "toy.survey")


def _toy_summary(
    names,  # Fisher coordinate names
    center,  # Fisher center, one value per name
    sigma,  # standard deviation of each coordinate (diagonal covariance)
    lower,  # lower prior bound of each coordinate
    upper,  # upper prior bound of each coordinate
):
    """Return a toy Fisher summary: center, diagonal covariance and bounds.

    The focused draw reads only this summary (the committed
    reference.json and bounded_covariance.txt of a real reference).
    """
    return {
        "names": list(names),
        "center": np.asarray(center, dtype=np.float64),
        "covariance": np.diag(np.asarray(sigma, dtype=np.float64)**2),
        "lower": np.asarray(lower, dtype=np.float64),
        "upper": np.asarray(upper, dtype=np.float64),
    }


def test_focused_draw_filters_matched_support_before_selection(tmp_path):
    """The focused draw keeps 13 inner and 12 shell rows inside the EMUL2 caps."""
    names = ["omegam", "ns", "As_1e9", "w", "w0pwa", "nuisance"]
    summary = _toy_summary(
        names=names,
        center=[0.30, 0.96, 2.1, -1.2, -0.9, 10.0],
        sigma=[0.01, 0.01, 0.1, 0.1, 0.1, 1.0],
        lower=[0.2, 0.89, 1.0, -2.0, -2.0, -np.inf],
        upper=[0.475, 1.04, 3.5, -0.01, -0.4, np.inf],
    )
    example = {"prior": {
        "emulator_w_cap": "lambda w: 0.0 if w >= -1.35 else -np.inf",
        "emulator_w0pwa_cap": (
            "lambda w0pwa: 0.0 if w0pwa <= -0.7 else -np.inf"
        ),
    }}
    base = {
        "omegam": 0.30,
        "ns": 0.96,
        "As_1e9": 2.1,
        "w": -1.2,
        "w0pwa": -0.9,
        "nuisance": 10.0,
        "fixed": 7.0,
    }
    info = {"params": {name: {"value": value} for name, value in base.items()}}

    def toy_window(point):
        # the toy sigma8 window rejects a large nuisance value
        return point["nuisance"] < 11.0

    window_batches = []

    def toy_window_batch(points):
        """Check the same exact window for each point in its input order."""
        accepted = []
        window_batches.append([point["nuisance"] for point in points])
        for point in points:
            accepted.append(toy_window(point))
        return accepted

    paths = []
    for folder in ("first", "second"):
        paths.append(draw_matter_emulator_focused_points(
            summary=summary,
            destination=tmp_path / folder,
            seed=10137,
            base_point=base,
            support_example=example,
            support_info=info,
            window_check=toy_window,
            window_label="toy sigma8 in [0.6, 1.0]",
        ))
    draw_matter_emulator_focused_points(
        summary=summary,
        destination=tmp_path / "batch",
        seed=10137,
        base_point=base,
        support_example=example,
        support_info=info,
        window_check=None,
        window_batch=toy_window_batch,
        window_label="toy sigma8 in [0.6, 1.0]",
    )
    assert paths[0].read_bytes() == paths[1].read_bytes()
    for filename in (
        "focused_points.txt",
        "focused_definition.txt",
        "focused_selection.json",
    ):
        scalar_file = tmp_path / "first" / filename
        batch_file = tmp_path / "batch" / filename
        assert scalar_file.read_bytes() == batch_file.read_bytes()
    assert 1 < len(window_batches)
    assert any(1 < len(points) for points in window_batches)
    rows = np.genfromtxt(paths[0], names=True)
    assert rows.shape == (25,)
    assert all(rows["w"] >= -1.35)
    assert all(rows["w0pwa"] <= -0.7)
    assert all(rows["nuisance"] < 11.0)
    assert set(rows["fixed"]) == {7.0}
    selection = json.loads((tmp_path / "first/focused_selection.json").read_text())
    assert 13 == sum(selection["inner"]) and 25 == len(selection["inner"])
    assert selection["rejected"]["emul2_support"] > 0
    assert selection["rejected"]["camb_sigma8_window"] > 0
    for flag, radius2 in zip(selection["inner"], selection["radius2"]):
        if flag:
            assert radius2 <= selection["inner_limit"]
        else:
            assert selection["inner_limit"] < radius2 <= selection["joint_95_limit"]


class ToyModel:
    """A stand-in for a Cobaya model whose point carries its own result.

    The point's "s8" entry is the sigma8 the evaluation reports, "loglike"
    (default 0) its log-likelihood; "fail" makes the evaluation raise, and
    "no_derived" returns no derived values, as Cobaya does at a point
    outside the prior.
    """

    parameterization = SimpleNamespace(derived_params=lambda: {"sigma8": None})

    def logposterior(
        self,
        params_values,  # sampled parameter values
        cached,  # allow use of the previous Cobaya result
    ):
        if params_values.get("fail"):
            raise RuntimeError("toy evaluation failure")
        derived = [] if params_values.get("no_derived") else [params_values["s8"]]
        return SimpleNamespace(loglike=params_values.get("loglike", 0.0), derived=derived)


def test_window_draws_keep_failures():
    """Kept: inside points and failures; discarded: finite points outside."""
    model = ToyModel()
    candidates = [
        {"s8": 0.5},
        {"s8": 0.7},
        {"s8": np.nan},
        {"s8": 1.2},
        {"s8": 0.8, "loglike": -np.inf},
    ]
    extra = {
        5: {"s8": 1.01},
        6: {"s8": 0.9, "fail": True},
        7: {"s8": 0.0, "no_derived": True},
        8: {"s8": 0.6},
    }
    kept, discarded = _matter_emulator_window_draws(
        candidates,
        lambda index: extra[index],
        lambda point: _inside_sigma8_window(
            model,
            point,
            WINDOW,
        ),
        n_models=6,
    )
    assert 0.7 == kept[0]["s8"]
    assert np.isnan(kept[1]["s8"])
    assert kept[2]["loglike"] == -np.inf
    assert kept[3].get("fail") and kept[4].get("no_derived")
    assert 0.6 == kept[5]["s8"]
    assert 3 == discarded

    batches = []

    def window_batch(points):
        batches.append(len(points))
        return [_inside_sigma8_window(model, point, WINDOW) for point in points]

    batch_kept, batch_discarded = _matter_emulator_window_draws(
        candidates=candidates,
        draw=lambda index: extra[index],
        inside=None,
        n_models=6,
        window_batch=window_batch,
    )
    assert batch_discarded == discarded
    assert all(left is right for left, right in zip(batch_kept, kept, strict=True))
    assert [6, 3] == batches


def test_window_draws_cap():
    """No candidate inside the window: ValueError after 20 n_models draws."""
    calls = []

    def draw(index):
        calls.append(index)
        return {"s8": 2.0}

    with pytest.raises(
        ValueError,
        match="random draws have CAMB sigma8 inside the window",
    ):
        _matter_emulator_window_draws(
            [],
            draw,
            lambda point: _inside_sigma8_window(
                ToyModel(),
                point,
                WINDOW,
            ),
            n_models=2,
        )
    assert calls == list(range(40))

    calls.clear()
    batch_lengths = []

    def outside_batch(points):
        """Reject every point while recording the batch sizes."""
        batch_lengths.append(len(points))
        return [False] * len(points)

    with pytest.raises(
        ValueError,
        match="random draws have CAMB sigma8 inside the window",
    ):
        _matter_emulator_window_draws(
            candidates=[],
            draw=draw,
            inside=None,
            n_models=2,
            window_batch=outside_batch,
        )
    assert calls == list(range(40))
    assert 40 == sum(batch_lengths)


class ToyHarness(CocoaTestHarness):
    """A harness whose frozen configuration is a small dictionary."""

    def __init__(
        self,
        info,  # Cobaya configuration returned to the test
        point,  # sampled cosmological values of the test
    ):
        self.info = info
        self.point = point

    def load_frozen_info(
        self,
        example,  # configuration key in the project examples
        tatt=False,  # activate the tidal-alignment and tidal-torquing model
        **kwargs,  # additional options of the model configuration
    ):
        return self.info

    def load_frozen_point(self, example):
        return dict(self.point)


def test_nmodels_box_override_skips_unsampled():
    """Overrides for a fixed or Gaussian-prior parameter are skipped."""
    info = {"params": {
        "x": {"prior": {"min": 0.0, "max": 1.0}},
        "z": {"prior": {
            "dist": "norm",
            "loc": 0.1,
            "scale": 0.01,
        }},
        "y": 0.3,
    }}
    harness = ToyHarness(info, {"x": 0.5, "z": 0.1})
    points, _ = harness.nmodels_points(
        "toy",
        box_overrides={
            "x": (0.2, 0.3),
            "y": (0.0, 1.0),
            "z": (0.0, 1.0),
        },
        n_models=20,
        seed=7,
    )
    assert all(0.2 <= point["x"] <= 0.3 for point in points)
    assert all(0.1 == point["z"] for point in points)
    assert all("y" not in point for point in points)
    with pytest.raises(ValueError, match="inside the frozen box"):
        harness.nmodels_points(
            "toy",
            box_overrides={"x": (0.5, 1.5)},
            n_models=1,
        )


# A survey likelihood class the toy example names, so Cobaya's
# update_info resolves the example's options without a compiled
# interface. The module name is unique to this file.
TOY_LIKELIHOOD_MODULE = """from cobaya.likelihood import Likelihood


class Survey(Likelihood):
    \"\"\"Toy survey likelihood: only its options are read.\"\"\"

    accuracyboost = 1.0
    integration_accuracy = 0
    IA_model = 0
    print_datavector = True

    def logp(self, **params_values):
        return 0.0
"""


def test_nmodels_current_info_keeps_example_settings(tmp_path):
    """The ordinary N-models side is the example's own CAMB and IA model.

    The toy example is a TATT case (IA_model 1) with CAMB settings no
    shared baseline uses (AccuracyBoost 1.1, k_per_logint 50, kmax 60).
    The ordinary configuration must keep all four; the pushed one keeps
    the IA model, raises the likelihood to the project's
    HIGH_ACCURACY_LIKELIHOOD and each numerical CAMB control to the
    larger of the example's and HIGH_ACCURACY_CAMB_EXTRA_ARGS's value
    (kmax stays 60, above the pushed 50).
    """
    from shared_test_units import HIGH_ACCURACY_CAMB_EXTRA_ARGS
    from shared_test_units.suites import nmodels_current_info

    project = tmp_path / "toy_project"
    (project / "tests").mkdir(parents=True)
    (project / "nmodels_toy_likelihood.py").write_text(TOY_LIKELIHOOD_MODULE)
    example_camb = {
        "AccuracyBoost": 1.1,
        "k_per_logint": 50,
        "kmax": 60.0,
        "halofit_version": "mead2020",
        "nnu": 3.046,
        "standard_neutrino_neff": 3.046,
    }
    (project / "EXAMPLE_EVALUATE2.yaml").write_text(
        yaml_dump(
            {
                "likelihood": {"toy.survey": {
                    "class": "nmodels_toy_likelihood.Survey",
                    "python_path": str(project),
                    "IA_model": 1,
                    "print_datavector": True,
                }},
                "theory": {"camb"
                    : {"path": "example/camb", "extra_args": dict(example_camb)}},
                "params": {"H0": {"prior": {"min": 60.0, "max": 80.0}}},
                "sampler": {"evaluate": {"override": {"H0": 67.0}}},
                "output": "chains/toy",
            },
        ),
    )
    # the project's cocoa_test_utils module, reduced to what the function reads
    u = SimpleNamespace(
        TESTS_DIR=str(project / "tests"),
        EXAMPLES={"example2": {
            "provenance": "EXAMPLE_EVALUATE2.yaml",
            "likelihood": "toy.survey",
        }},
        HIGH_ACCURACY_LIKELIHOOD={"accuracyboost": 3.0, "integration_accuracy": 4},
    )

    ordinary, fiducial = nmodels_current_info(u=u, example="example2")
    assert fiducial == {"H0": 67.0}
    camb = ordinary["theory"]["camb"]["extra_args"]
    for key, value in example_camb.items():
        assert camb[key] == value, f"ordinary CAMB {key} = {camb[key]}, example {value}"
    options = ordinary["likelihood"]["toy.survey"]
    assert 1 == options["IA_model"], "the ordinary side must keep the example's TATT"
    assert 1.0 == options["accuracyboost"] and 0 == options["integration_accuracy"]
    assert options["print_datavector"] is False

    pushed, _ = nmodels_current_info(
        u=u,
        example="example2",
        high_accuracy=True,
    )
    camb = pushed["theory"]["camb"]["extra_args"]
    expected = dict(HIGH_ACCURACY_CAMB_EXTRA_ARGS)
    expected["kmax"] = 60.0
    for key, value in expected.items():
        assert camb[key] == value, f"pushed CAMB {key} = {camb[key]}, expected {value}"
    options = pushed["likelihood"]["toy.survey"]
    assert 1 == options["IA_model"], "the pushed side must keep the example's TATT model"
    assert 3.0 == options["accuracyboost"] and 4 == options["integration_accuracy"]


def test_analysis_prior_and_focused_draw_boundaries(tmp_path):
    """Apply the new matter and tilt bounds before drawing or taking stencils."""
    from shared_test_units.emulator import (
        _matter_emulator_configuration,
        draw_matter_emulator_focused_points,
    )

    fiducial = {
        "omegam": 0.3,
        "ns": 0.96,
        "As_1e9": 2.1,
        "H0": 70.0,
    }
    source = tmp_path / "benchmark.yaml"
    source.write_text(yaml_dump({
        "sampler": {"evaluate": {"override": fiducial}},
        "params": {
            "omegam": {"prior": {"min": 0.1, "max": 0.5}},
            "ns": {"prior": {"min": 0.87, "max": 1.07}},
            "As_1e9": {"prior": {"min": 1.01, "max": 3.5}},
            "H0": {"prior": {"min": 60, "max": 82}},
            "omegab": 0.049,
            "w": -1.0,
        },
        "likelihood": {"survey": {}},
    }))
    _, _, bounds, _, _ = _matter_emulator_configuration(source)
    inside = np.nextafter(0.475, -np.inf)
    assert bounds["omegam"][1] == inside
    assert bounds["ns"] == (0.89, 1.04)

    # A Fisher region centered next to the Omega_m and ns edges of the
    # analysis box: proposals beyond 0.475 or 1.04 are rejected even
    # though the wider prior bounds (0.5, 1.07) allow them.
    names = ["omegam", "ns", "DZ_source"]
    summary = _toy_summary(
        names=names,
        center=[0.47, 1.035, 0.0],
        sigma=[0.01, 0.01, 0.01],
        lower=[0.1, 0.87, -0.1],
        upper=[0.5, 1.07, 0.1],
    )
    path = draw_matter_emulator_focused_points(
        summary=summary,
        destination=tmp_path,
        seed=137,
    )
    first = path.read_bytes()
    points = np.loadtxt(path)
    # Dropping the nuisance column would break the joint draw and its
    # correlation with cosmology, even if both cosmological rows survived.
    assert "DZ_source" in path.read_text().splitlines()[0]
    assert (25, 3) == points.shape
    assert np.all(points[:, 0] < 0.475) and np.all(points[:, 1] <= 1.04)
    selection = json.loads((tmp_path / "focused_selection.json").read_text())
    assert selection["rejected"]["analysis_box"] > 0
    assert 13 == sum(selection["inner"])
    draw_matter_emulator_focused_points(summary=summary, destination=tmp_path, seed=137)
    assert first == path.read_bytes()
    base = {"ns": 0.96, "omegam": 0.3, "DZ_source": 0.0, "TATT_only": 0.05}
    path = draw_matter_emulator_focused_points(
        summary=summary,
        destination=tmp_path,
        seed=137,
        base_point=base,
    )
    full = np.genfromtxt(path, names=True)
    assert set(full.dtype.names) == set(base)
    assert np.all(full["TATT_only"] == 0.05)
    np.testing.assert_array_equal(full["DZ_source"], points[:, 2])


@pytest.mark.parametrize(
    "change, message",
    [
        ("digest", "has changed"),
        ("upper_matter", "outside Omega_m or ns"),
        ("upper_tilt", "outside Omega_m or ns"),
        ("lower_tilt", "outside Omega_m or ns"),
        ("external", "outside the current prior"),
        ("held", "changed a held parameter"),
        ("source", "source record"),
        ("seed", "source record"),
    ],
)
def test_independent_stress_point_table(tmp_path, change, message):
    """Refuse corrupted coordinates, source records and changed held rows."""
    from shared_test_units.common import sha256_of
    from shared_test_units.suites import _nmodels_table_points

    slots = np.arange(50)
    values = np.tile([0.3, 0.89, 2.], (50, 1))
    values[0] = [np.nextafter(0.475, -np.inf), 1.04, 1.6]
    values[2, 0] = 0.15  # The project controls the lower matter-density bound.
    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "ns": {"prior": {"min": 0.87, "max": 1.07}},
        "bias": {"prior": {"min": 0., "max": 3.}},
    }, "prior": {"bias_cut": "lambda bias: 0. if bias < 2.5 else -np.inf"}}
    record = {
        "names": ["omegam", "ns", "bias"],
        "values": values,
        "held": slots % 2 == 1,
        "source_rows": slots,
        "original_seeds": 137 + slots,
        "seeds": 137 + slots,
        "replacement": slots == 0,
        "source_sha256": "a" * 64,
        "source_revision": "b" * 40,
    }
    record["seeds"][0] = 187
    path = tmp_path / "points.npz"
    np.savez(file=path, **record)
    args = {
        "path": path,
        "expected_hash": sha256_of(path),
        "info": info,
        "fiducial": {"omegam": 0.3, "ns": 0.96, "bias": 2.},
        "hold": ("bias",),
        "amplitude_cut": None,
    }
    points, held = _nmodels_table_points(**args)
    assert len(points) == 50 and sum(held) == 25
    if change == "digest":
        record["proposal"] = "altered source description"
    elif change == "upper_matter":
        values[0, 0] = 0.475
    elif change == "upper_tilt":
        values[0, 1] = np.nextafter(1.04, np.inf)
    elif change == "lower_tilt":
        values[0, 1] = np.nextafter(0.89, -np.inf)
    elif change == "external":
        values[0, 2] = 2.5
    elif change == "held":
        values[1, 2] = 1.99
    elif change == "source":
        record["source_revision"] = "pending"
    elif change == "seed":
        record["seeds"][0] = 138
    np.savez(file=path, **record)
    if change != "digest":
        args["expected_hash"] = sha256_of(path)
    with pytest.raises(ValueError, match=message):
        _nmodels_table_points(**args)


@pytest.mark.parametrize("change", ["none", "window", "gap", "previous"])
def test_stress_point_table_sigma8_record(tmp_path, change):
    """Accept a sigma8 record whose seeds continue the run; refuse a broken one."""
    import json

    from shared_test_units.common import sha256_of
    from shared_test_units.suites import _nmodels_table_points

    slots = np.arange(50)
    values = np.tile([0.3, 0.96, 2.], (50, 1))
    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "ns": {"prior": {"min": 0.87, "max": 1.07}},
        "bias": {"prior": {"min": 0., "max": 3.}},
    }}
    seeds = 137 + slots
    seeds[0] = 187  # a domain replacement
    previous = seeds.copy()
    seeds[[0, 4]] = [188, 190]  # sigma8 replacements; seed 189 was skipped
    reasons = np.full(50, "", dtype="<U6")
    reasons[[0, 4]] = "sigma8"
    record = {
        "names": ["omegam", "ns", "bias"],
        "values": values,
        "held": slots % 2 == 1,
        "source_rows": slots,
        "original_seeds": 137 + slots,
        "seeds": seeds,
        "replacement": seeds != 137 + slots,
        "source_sha256": "a" * 64,
        "source_revision": "b" * 40,
        "previous_seeds": previous,
        "replacement_reason": reasons,
        "sigma8": np.full(50, 0.8),
        "rejected_seeds_json": json.dumps([{"slot": 4, "seed": 189, "sigma8": 1.2}]),
        "sigma8_window": np.array([0.6, 1.0]),
    }
    if change == "window":
        record["sigma8"][3] = 1.05
    elif change == "gap":
        record["rejected_seeds_json"] = "[]"
    elif change == "previous":
        record["previous_seeds"][2] = 140
    path = tmp_path / "points.npz"
    np.savez(file=path, **record)
    args = {
        "path": path,
        "expected_hash": sha256_of(path),
        "info": info,
        "fiducial": {"omegam": 0.3, "ns": 0.96, "bias": 2.},
        "hold": ("bias",),
        "amplitude_cut": None,
    }
    if change == "none":
        points, held = _nmodels_table_points(**args)
        assert len(points) == 50 and sum(held) == 25
        return
    with pytest.raises(ValueError, match="source record|sigma8 record"):
        _nmodels_table_points(**args)


def test_gaussian_prior_draws():
    """Draw only the Gaussian-prior parameters, reproducibly, inside every bound."""
    from shared_test_units.common import draw_gaussian_prior_values

    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "shift": {"prior": {"dist": "norm", "loc": 0.01, "scale": 0.002}},
        "calibration": {"prior": {"dist": "truncnorm", "loc": 0., "scale": 0.005,
                                  "min": -0.004, "max": 0.004}},
        "cut": {"prior": {"dist": "norm", "loc": 0., "scale": 1.}},
    }, "prior": {"cut_positive": "lambda cut: 0. if cut > 0. else -np.inf"}}
    point = {"omegam": 0.3, "shift": 0.01, "calibration": 0., "cut": 0.5}
    rows = []
    for seed in range(400):
        drawn = draw_gaussian_prior_values(info=info, point=point, seed=seed)
        assert 0.3 == drawn["omegam"]
        assert drawn == draw_gaussian_prior_values(info=info, point=point, seed=seed)
        rows.append([drawn["shift"], drawn["calibration"], drawn["cut"]])
    rows = np.array(rows)
    assert 0.01 == point["shift"]  # the input point is not changed
    assert abs(rows[:, 0].mean() - 0.01) < 0.0005
    assert 0.0017 < rows[:, 0].std() < 0.0023
    assert np.all(np.abs(rows[:, 1]) <= 0.004)
    assert np.all(rows[:, 2] > 0.)
    assert len(np.unique(rows[:, 0])) == len(rows)


@pytest.mark.parametrize("change", ["none", "value", "seed"])
def test_stress_point_table_gaussian_record(tmp_path, change):
    """Accept Gaussian-prior columns drawn from the row seeds; refuse others."""
    from shared_test_units.common import draw_gaussian_prior_values, sha256_of
    from shared_test_units.suites import _nmodels_table_points

    slots = np.arange(50)
    info = {"params": {
        "omegam": {"prior": {"min": 0.1, "max": 0.5}},
        "ns": {"prior": {"min": 0.87, "max": 1.07}},
        "shift": {"prior": {"dist": "norm", "loc": 0.01, "scale": 0.002}},
    }}
    names = ["omegam", "ns", "shift"]
    seeds = 137 + slots
    values = np.tile([0.3, 0.96, 0.01], (50, 1))
    for slot in slots:
        point = dict(zip(names, values[slot]))
        drawn = draw_gaussian_prior_values(info=info, point=point, seed=int(seeds[slot]))
        values[slot] = [drawn[name] for name in names]
    if change == "value":
        values[3, 2] += 1e-6
    record = {
        "names": names,
        "values": values,
        "held": slots % 2 == 1,
        "source_rows": slots,
        "original_seeds": 137 + slots,
        "seeds": seeds,
        "replacement": seeds != 137 + slots,
        "source_sha256": "a" * 64,
        "source_revision": "b" * 40,
        "gaussian_names": np.array(["shift"]),
    }
    if change == "seed":
        record["seeds"] = seeds.copy()
        record["seeds"][0] = 187
        record["original_seeds"] = 137 + slots
        record["replacement"] = record["seeds"] != 137 + slots
    path = tmp_path / "points.npz"
    np.savez(file=path, **record)
    args = {
        "path": path,
        "expected_hash": sha256_of(path),
        "info": info,
        "fiducial": {"omegam": 0.3, "ns": 0.96, "shift": 0.01},
        "hold": ("omegam",),
        "amplitude_cut": None,
    }
    if change == "none":
        points, held = _nmodels_table_points(**args)
        assert len(points) == 50 and sum(held) == 25
        assert len(np.unique(values[:, 2])) == 50
        return
    with pytest.raises(ValueError, match="Gaussian-prior values"):
        _nmodels_table_points(**args)
