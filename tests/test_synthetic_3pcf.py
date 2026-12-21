"""Run the synthetic DES aperture example against the installed package."""

import os
from itertools import combinations_with_replacement
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(scope="module")
def prediction(tmp_path_factory):
    pytest.importorskip("camb")
    tmp_path = tmp_path_factory.mktemp("des_3pcf")
    path = tmp_path / "prediction.npz"
    command = [sys.executable, str(EXAMPLES / "des_3pcf.py"), "--threads", "2"]
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       VECLIB_MAXIMUM_THREADS="1", OMP_DYNAMIC="FALSE", OMP_NUM_THREADS="2")
    subprocess.run(command + ["--output", str(path)], cwd=tmp_path, env=environment, check=True)
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive), path, command, environment


def test_finite_sas_prediction_uses_des_grids(prediction):
    finite, _, _, _ = prediction
    assert finite["signal"].shape == (80,)
    assert finite["mask"].all()
    assert np.isfinite(finite["signal"]).all() and np.any(finite["signal"] != 0)
    triplets = np.array(list(combinations_with_replacement(range(4), 3)))
    np.testing.assert_array_equal(finite["bins"], np.repeat(triplets, 4, axis=0))
    np.testing.assert_array_equal(finite["theta_arcmin"], np.tile([7., 14., 25., 40.], 20))
    edges = np.geomspace(0.5, 80.0, 21)
    np.testing.assert_array_equal(finite["sas_edges_arcmin"], edges)
    np.testing.assert_array_equal(np.flatnonzero(finite["sas_side_keep"]), np.arange(11, 20))
    np.testing.assert_allclose(finite["sas_theta_lower_arcmin"], edges[11:20], rtol=1.0e-14)
    np.testing.assert_allclose(finite["phi"], (np.arange(63) + 0.5) * np.pi / 63)
    ell = finite["fft_ell"]
    assert ell.size >= 512 and ell[0] <= 0.01 and ell[-1] >= 100000.0
    np.testing.assert_array_equal(finite["power_k_hmpc"], np.geomspace(1.0e-5, 1.0e3, 256))
    np.testing.assert_array_equal(finite["power_z"], np.linspace(0.0, 3.1, 125))
    np.testing.assert_array_equal(finite["bihalofit_grid_shape"], [49, 193, 97, 33])
    assert finite["source_nz"].shape == (9601, 5)
    np.testing.assert_array_equal(finite["source_nz"][:, 0], np.linspace(0.0, 3.1, 9601))


def test_default_archive_contains_only_finite_sas_mean(prediction):
    finite, _, _, _ = prediction
    assert finite["aperture_estimator"] == "finite_sas"
    assert "covariance" not in finite
    assert not any(key.startswith("finite_sas_") for key in finite)
    cosmology = dict(zip(finite["cosmology_parameter"], finite["cosmology_value"]))
    assert cosmology["mnu"] == 0.06 and cosmology["tau"] == 0.0697186


def test_redraw_aperture_prediction(prediction, tmp_path):
    pytest.importorskip("matplotlib")
    _, path, command, environment = prediction
    subprocess.run(command + ["--from-npz", str(path), "--plots", str(tmp_path)],
                   cwd=tmp_path, env=environment, check=True)
    assert {file.name for file in tmp_path.glob("*.png")} == {"des_3pcf_aperture.png"}
