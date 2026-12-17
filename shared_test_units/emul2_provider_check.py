"""Check the providers and native threads of a published EMUL2 graph."""

from ctypes import CDLL
import os

import numpy as np
from cobaya.yaml import yaml_load_file

from .emulator import check_emul2_providers


def check_runtime_providers(
    u, ci, yaml_path, filename, cmb_provider_file=None,
):
    """Evaluate the published graph, then request emulator sigma8 at z=0.

    Returns:
      The initial supplier map, sigma8(z=0), and native thread counts
      after model construction and both posterior evaluations.
    """
    u.require_cocoa_environment()
    info = yaml_load_file(str(yaml_path))
    sampler = info.pop("sampler")
    info.pop("output", None)
    expected_threads = int(os.environ["OMP_NUM_THREADS"])
    get_threads = CDLL(ci.__file__).omp_get_max_threads
    with u.make_model(info) as model:
        thread_counts = [get_threads()]
        original = check_emul2_providers(model)
        assert "emulrdrag" == original["rdrag"]
        if filename == cmb_provider_file:
            assert "emultheta" == original["H0"]
            assert "emulcmb" == original["Cl"]
            assert "emulbaosn" == original["angular_diameter_distance"]
            assert "emulbaosn" == original["Hubble"]
        else:
            assert "input" == original["H0"]
        if "evaluate" in sampler:
            point = sampler["evaluate"]["override"]
            posterior = model.logposterior(point, cached=False)
        else:
            point, posterior = model.get_valid_point(
                max_tries=50 * model.prior.d(),
                random_state=np.random.default_rng(42),
            )
        assert np.isfinite(posterior.logpost), f"{filename}: nonfinite posterior"
        thread_counts.append(get_threads())
        assert original == check_emul2_providers(model)

        model.add_requirements({"sigma8_z": {"z": [0.0]}})
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        posterior = model.logposterior(point, cached=False)
        assert np.isfinite(posterior.logpost), f"{filename}: nonfinite sigma8 check"
        thread_counts.append(get_threads())
        assert "emulmps" == check_emul2_providers(model)["sigma8_z"]
        sigma8 = np.asarray(model.provider.get_sigma8_z([0.0]))
        assert (1,) == sigma8.shape and np.isfinite(sigma8[0]) and 0 < sigma8[0]
        assert thread_counts[1:] == [expected_threads] * 2
        return original, float(sigma8[0]), thread_counts
