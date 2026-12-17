"""Shared refinement tests for the power, efficiency and FAST-PT grids."""

from importlib import import_module
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from .projection_suites import _interface, _masked_vector_fn
from .worker_process import run_worker

# The node counts with every refinement key at its default 1, at
# accuracyboost 1, 2 and 3: N_a = (256 - 1) m + 1 with m the boost rounded
# up to a power of two; the FAST-PT output grid 1100 + 200 int(boost - 1);
# the internal P(k, z) z nodes 175 m + 34 m + 1; the k nodes
# int(1250 + 250 boost). CAMB keeps its separate 140-node z grid.
BOOST_COUNTS = {
    1.0: {"n_a": 256, "fastpt": 1100, "pk_z": 210, "pk_k": 1500},
    2.0: {"n_a": 511, "fastpt": 1300, "pk_z": 419, "pk_k": 1750},
    3.0: {"n_a": 1021, "fastpt": 1500, "pk_z": 837, "pk_k": 2000},
}
# At accuracyboost 2 with r = 2 each grid doubles the intervals of the
# boost-2 grid (for pk_z this is the boost-4 count).
BOOST2_R2_COUNTS = {"n_a": 1021, "fastpt": 2600, "pk_z": 837, "pk_k": 3499}


def _set_boost(
    ci,  # the compiled interface
    boost,  # accuracyboost
):
    """Call init_accuracy_boost with level 0 and unit probe multipliers.

    Arguments:
      ci    = the compiled interface.
      boost = accuracyboost.
    """
    ci.init_accuracy_boost(
        accuracy_boost=boost,
        integration_accuracy=0,
        integration_accuracy_ss=1.0,
        integration_accuracy_gs=1.0,
        integration_accuracy_gg=1.0,
    )


def _c_counts(
    ci,  # the compiled interface
    boost,  # accuracyboost
    refinement,  # both C refinements
    setter_first,  # True calls the refinement setters before the boost
):
    """Return (N_a, FAST-PT output nodes) of a fresh setup.

    Arguments:
      ci           = the compiled interface.
      boost        = accuracyboost.
      refinement   = the value of both C refinements (lensing efficiency
                     and FAST-PT).
      setter_first = True calls the refinement setters before the boost,
                     False after it; both orders must give the same nodes.

    Returns:
      (N_a, FAST-PT nodes): the scale-factor nodes of the
      lensing-efficiency table and the FAST-PT output nodes.
    """
    ci.initial_setup()
    if setter_first:
        ci.init_lensing_efficiency_refinement(refinement=refinement)
        ci.init_fastpt_refinement(refinement=refinement)
    _set_boost(ci=ci, boost=boost)
    if not setter_first:
        ci.init_lensing_efficiency_refinement(refinement=refinement)
        ci.init_fastpt_refinement(refinement=refinement)
    return ci.get_lensing_efficiency_nodes(), ci.get_fastpt_nodes()


def build_grid_tests(u, project):
    """Bind grid tests to one survey's harness and compiled likelihood.

    The Python grid setter is checked before constructing any cosmology.
    Only the restoration check evaluates a model.
    """
    def _pk_counts(
        boost,  # accuracyboost
        z_refinement,  # pk_z_refinement
        k_refinement,  # pk_k_refinement
    ):
        """Return (z nodes, k nodes) of set_pk_grids for these settings.

        set_pk_grids reads only these attributes and the logger, so it runs on
        a plain namespace standing in for the likelihood object.

        Arguments:
          boost        = accuracyboost.
          z_refinement = pk_z_refinement (a positive integer is valid).
          k_refinement = pk_k_refinement (a positive integer is valid).

        Returns:
          (number of z nodes, number of k nodes) of the internal P(k, z) grid.

        Raises:
          cobaya's LoggedError when a refinement is not a positive integer;
          AssertionError when the CAMB z grid or the z spacing differs from
          the expected one.
        """
        from cobaya.log import get_logger
        module = import_module(f"cobaya.likelihoods.{project}._cosmolike_prototype_base")

        like = SimpleNamespace(
            accuracyboost=boost,
            pk_z_refinement=z_refinement,
            pk_k_refinement=k_refinement,
            log=get_logger("test_grid_refinements"),
        )
        module._cosmolike_prototype_base.set_pk_grids(like)
        assert like.len_z_interp_2D == len(like.z_interp_2D)
        assert like.len_log10k_interp_2D == len(like.log10k_interp_2D)
        camb = np.concatenate((
            np.linspace(0.0, 3.0, 105, endpoint=False),
            np.linspace(3.0, 49.99, 35),
        ))
        np.testing.assert_array_equal(like.z_interp_2D_camb, camb)

        redshifts = like.z_interp_2D
        # m = the boost rounded up to a power of two (at most 16), times the
        # z refinement, as set_pk_grids computes it; join = index of z = 5,
        # where the dense block (dz = 1/(35 m)) ends
        m = int(min(2**np.ceil(np.log2(max(1.0, boost))), 16)) * z_refinement
        join = 175 * m
        assert redshifts[0] == 0.0 and redshifts[join] == 5.0
        assert redshifts[-1] == 49.99
        np.testing.assert_allclose(np.diff(redshifts[:join + 1]), 1.0 / (35 * m))
        np.testing.assert_allclose(np.diff(redshifts[join:]), 44.99 / (34 * m))
        return like.len_z_interp_2D, like.len_log10k_interp_2D


    @pytest.mark.parametrize("boost, refinement, expected", [
        (1.0, 1, 210), (2.0, 1, 419), (3.0, 1, 837), (2.0, 2, 837),
    ])
    def test_python_pk_z_grid_transition(boost, refinement, expected):
        """The internal z grid reaches 5 at its join while CAMB stays at 140 nodes.

        Arguments:
          boost      = accuracyboost.
          refinement = pk_z_refinement.
          expected   = the number of internal z nodes.

        pytest runs the function once per tuple of the parametrize list.
        """
        assert _pk_counts(boost, refinement, 1)[0] == expected


    def test_boost_still_raises_every_grid():
        """At r = 1 the boost gives the BOOST_COUNTS nodes; at boost 2, r multiplies them."""
        u.require_cocoa_environment()
        ci = _interface(u)
        # Step 1: r = 1 at boosts 1, 2 and 3, with the setters before and after
        # the boost call
        for boost, counts in BOOST_COUNTS.items():
            assert (counts["pk_z"], counts["pk_k"]) == _pk_counts(boost, 1, 1), boost
            for setter_first in (True, False):
                assert (counts["n_a"], counts["fastpt"]) == _c_counts(
                    ci=ci,
                    boost=boost,
                    refinement=1,
                    setter_first=setter_first,
                ), (boost, setter_first)
        # Step 2: r = 2 on top of boost 2
        assert (BOOST2_R2_COUNTS["pk_z"], BOOST_COUNTS[2.0]["pk_k"]) == _pk_counts(2.0, 2, 1)
        assert (BOOST_COUNTS[2.0]["pk_z"], BOOST2_R2_COUNTS["pk_k"]) == _pk_counts(2.0, 1, 2)
        for setter_first in (True, False):
            assert (BOOST2_R2_COUNTS["n_a"], BOOST2_R2_COUNTS["fastpt"]) == _c_counts(
                ci=ci,
                boost=2.0,
                refinement=2,
                setter_first=setter_first,
            ), setter_first
        # Step 3: a refinement survives repeated boost calls; a new setup resets it
        ci.initial_setup()
        ci.init_lensing_efficiency_refinement(refinement=4)
        _set_boost(ci=ci, boost=1.0)
        _set_boost(ci=ci, boost=2.0)
        assert (511 - 1)*4 + 1 == ci.get_lensing_efficiency_nodes()
        ci.initial_setup()
        assert 256 == ci.get_lensing_efficiency_nodes()
        assert 1100 == ci.get_fastpt_nodes()


    @pytest.mark.parametrize("key", ["pk_z_refinement", "pk_k_refinement"])
    @pytest.mark.parametrize("value", [0, -1, 1.5])
    def test_python_refinement_rejects_invalid(key, value):
        """A P(k, z) refinement that is not a positive integer stops set_pk_grids.

        Arguments:
          key   = pk_z_refinement or pk_k_refinement, the key set to value.
          value = an invalid refinement (0, -1 or 1.5).
        """
        from cobaya.log import LoggedError

        settings = {"pk_z_refinement": 1, "pk_k_refinement": 1}
        settings[key] = value
        with pytest.raises(LoggedError):
            _pk_counts(1.0, settings["pk_z_refinement"], settings["pk_k_refinement"])


    @pytest.mark.parametrize("setter", ["init_fastpt_refinement",
                                        "init_lensing_efficiency_refinement"])
    @pytest.mark.parametrize("value", [0, 17])
    def test_c_refinement_rejects_invalid(setter, value):
        """A C refinement outside 1-16 stops the process with a message naming the setter.

        Arguments:
          setter = name of the interface setter under test.
          value  = an invalid refinement (0 or 17).
        """
        u.require_cocoa_environment()
        ci = _interface(u)
        # The setter calls exit(1), so it runs in a separate interpreter:
        # python -c CODE runs the code string. The child imports
        # shared_test_units.worker_process before the compiled library, as
        # every worker does, then the interface from the folder of this
        # process's ci, and calls the setter with the invalid value.
        core_dir = Path(__file__).resolve().parents[1]
        code = (f"import sys; sys.path.insert(0, {str(core_dir)!r}); "
                "from shared_test_units.worker_process import RANK_CPUS; "
                f"sys.path.insert(0, {os.path.dirname(ci.__file__)!r}); "
                f"import {ci.__name__} as ci; ci.initial_setup(); "
                f"ci.{setter}(refinement={value})")
        worker = run_worker([sys.executable, "-c", code], capture_output=True, text=True)
        assert 0 != worker.returncode
        message = worker.stdout + worker.stderr
        assert setter in message and "must be an integer in [1, 16]" in message
        # a float is not converted to an integer: the binding raises TypeError
        with pytest.raises(TypeError):
            getattr(ci, setter)(refinement=2.0)


    def test_refinements_leave_no_state():
        """r = 1, 8, 1 (A/B/A) on frozen 3x2pt TATT: equal ends bit for bit, a changed middle."""
        u.require_cocoa_environment()
        ci = _interface(u)
        read = _masked_vector_fn(u, ci)
        info = u.load_frozen_info(example="example2", tatt=True)
        with u.make_model(info) as model:
            like = model.likelihood[u.EXAMPLES["example2"]["likelihood"]]
            u.evaluate_chi2(model, u.build_point(model=model, example="example2", tatt=True))
            baseline = np.array(read(), dtype="float64")

            def python_key(key):
                """Return a setter for one P(k, z) refinement key of the likelihood."""
                # the P(k, z) keys: new nodes, then the tables again from the
                # CAMB results of the evaluation above
                def apply(value):
                    """Write the key, rebuild the grids and refill the tables."""
                    setattr(like, key, value)
                    like.set_pk_grids()
                    like.set_cosmo_related()
                return apply

            # Each key maps to a function of one value that applies it: the
            # P(k, z) keys through the likelihood (python_key returns a new
            # function that remembers its key), the C keys through the
            # interface setter (lambda value: ... is a one-line function).
            setters = {
                "pk_z_refinement": python_key("pk_z_refinement"),
                "pk_k_refinement": python_key("pk_k_refinement"),
                "lensing_efficiency_refinement":
                    lambda value: ci.init_lensing_efficiency_refinement(refinement=value),
                "fastpt_refinement": lambda value: ci.init_fastpt_refinement(refinement=value),
            }
            for key, apply in setters.items():
                apply(1)
                first = np.array(read(), dtype="float64")
                apply(8)
                other = np.array(read(), dtype="float64")
                apply(1)
                again = np.array(read(), dtype="float64")
                print(f"  {key}: r = 1, 8, 1: max |change| at 8 "
                      f"{np.max(np.abs(other - first)):.3e}", flush=True)
                assert np.array_equal(first, baseline), key
                assert not np.array_equal(first, other), key
                assert np.array_equal(first, again), key

    return {
        "transition": test_python_pk_z_grid_transition,
        "boost": test_boost_still_raises_every_grid,
        "python_invalid": test_python_refinement_rejects_invalid,
        "native_invalid": test_c_refinement_rejects_invalid,
        "restore": test_refinements_leave_no_state,
    }
