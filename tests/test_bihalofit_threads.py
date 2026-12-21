"""Exercise real OpenMP regions with the calling thread's default held at one."""
import ctypes
import numpy as np
import pytest

from cosmolike_core.theory.bihalofit import _native as native, model


def valid_inputs():
    # A positive equilateral triangle in each cell. Eight middle-side
    # slices permit eight independent workers in this small regression.
    return dict(middle=np.ones((2, 8)), small=np.ones((2, 8, 5)),
                large=np.ones((2, 8, 5, 5)), shape=np.ones((3, 4, 5, 5)),
                coefficients=np.ones((4, 14)))


def test_fill_uses_requested_team_and_restores_caller(monkeypatch):
    # Set the default in the OpenMP library linked to this exact extension.
    # On Linux an emulator imported first can leave that default at one.
    omp = ctypes.CDLL(native.__file__)
    omp.omp_set_num_threads.argtypes = [ctypes.c_int]
    omp.omp_set_num_threads.restype = None
    omp.omp_get_max_threads.restype = ctypes.c_int
    original = omp.omp_get_max_threads()
    inputs = valid_inputs()
    fill = native.bihalofit_fill_baseline_table
    try:
        omp.omp_set_num_threads(1)
        monkeypatch.setenv("OMP_NUM_THREADS", "4,2")
        expected, count = fill(**inputs, omp_threads=1, return_team_size=True)
        assert count == 1
        for request, team in ((None, 4), (4, 4), (8, 8), (2, 2), (1, 1)):
            actual, count = fill(**inputs, omp_threads=request, return_team_size=True)
            assert count == team
            assert omp.omp_get_max_threads() == 1
            assert expected.tobytes() == actual.tobytes()
        assert fill(**inputs).tobytes() == expected.tobytes()
    finally:
        omp.omp_set_num_threads(original)


def test_theory_worker_policy(monkeypatch):
    inputs = valid_inputs()
    fill = native.bihalofit_fill_baseline_table
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    assert model._resolve_omp_threads(None) == 1
    for setting in ("", " 2 , 1 ", "1", "4,3,2"):
        monkeypatch.setenv("OMP_NUM_THREADS", setting)
        resolved = model._resolve_omp_threads(None)
        assert fill(**inputs, return_team_size=True)[1] == resolved
    for setting in ("0", "-1", "1,0", "1,", "2.0", "2147483648"):
        monkeypatch.setenv("OMP_NUM_THREADS", setting)
        with pytest.raises(ValueError):
            model._resolve_omp_threads(None)
        with pytest.raises(ValueError):
            fill(**inputs)
        assert model._resolve_omp_threads(2) == 2
        assert fill(**inputs, omp_threads=2, return_team_size=True)[1] == 2
    for count in (False, 1.5, "2", 0, -1, 2**31, 2**80):
        with pytest.raises(ValueError):
            model._resolve_omp_threads(count)
        with pytest.raises(ValueError):
            fill(**inputs, omp_threads=count)


def test_producer_honors_override(monkeypatch):
    axes = dict(z=np.linspace(0., 2., 5), logk=np.linspace(-2., 3., 5),
                logu=np.linspace(-2., 0., 5), v=np.linspace(0., 1., 5))
    monkeypatch.setenv("OMP_NUM_THREADS", "4,2")
    assert model.BiHalofitProducer(**axes, use_native_table=True).omp_threads == 4
    explicit = model.BiHalofitProducer(**axes, use_native_table=True, omp_threads=2)
    assert explicit.omp_threads == 2
