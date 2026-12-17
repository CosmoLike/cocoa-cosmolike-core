import numpy as np
import pytest

from cosmolike_notebook_utils.camb_cosmology import (
    _camb_accuracy_values,
    _validate_explicit_camb_accuracy,
    get_camb_cosmology,
)


def _cosmology():
    return {
        'omegam': 0.3,
        'omegab': 0.05,
        'H0': 70.0,
        'ns': 0.965,
        'As_1e9': 2.1,
        'w': -1.0,
        'w0pwa': -1.0,
        'mnu': 0.06,
        'non_linear_emul': 2,
        'AccuracyBoost': 1.0,
        'CAMBAccuracyBoost': 1.05,
        'CLAccuracyBoost': 1.0,
        'k_per_logint': 10,
        'kmax': 10.0,
        'halofit_version': 'mead2020',
        'lens_potential_accuracy': 1.0,
        'explicit_accuracy': True,
    }


def test_explicit_accuracy_receipt_comes_from_camb_results():
    receipt = {}
    arrays = get_camb_cosmology(**_cosmology(), accuracy_record=receipt)

    assert len(arrays) == 10
    assert all(isinstance(value, np.ndarray) for value in arrays[:8])
    assert isinstance(arrays[8], float)
    assert isinstance(arrays[9], np.ndarray)
    # Both internal grids stay dense through z = 5.
    power_z = arrays[1]
    growth_z = arrays[5]
    distance_z = arrays[6]
    assert 1667 + 500 + 125 == distance_z.size
    assert np.all(np.diff(distance_z) > 0.0)
    assert 5.0 == distance_z[1667]
    assert np.max(np.diff(distance_z[:1668])) <= 0.003
    assert distance_z[1668] - distance_z[1667] > 0.003
    np.testing.assert_array_equal(growth_z, distance_z[distance_z <= power_z[-1]])
    assert 210 == power_z.size
    assert 5.0 == power_z[175]
    assert 49.99 == power_z[-1]
    np.testing.assert_allclose(np.diff(power_z[:176]), 1.0 / 35.0)
    np.testing.assert_allclose(np.diff(power_z[175:]), (49.99 - 5.0) / 34)
    for index in (2, 3, 9):
        assert arrays[0].size * power_z.size == arrays[index].size
    assert set(receipt) == {
        'AccuracyBoost',
        'k_per_logint',
        'kmax',
        'nnu',
        'halofit_version',
        'max_eta_k',
    }
    assert receipt['AccuracyBoost'] == pytest.approx(1.05)
    assert receipt['k_per_logint'] == 10
    assert receipt['kmax'] == pytest.approx(10.0)
    assert receipt['nnu'] == pytest.approx(3.046)
    assert receipt['halofit_version'] == 'mead2020'
    assert receipt['max_eta_k'] == pytest.approx(18000.0)


@pytest.mark.parametrize(
    ('boost', 'k_density', 'kmax'),
    [(1.05, 10, 10.0), (1.525, 30, 45.0), (2.0, 50, 120.0)],
)
def test_three_profile_parameters_are_not_rescaled(boost, k_density, kmax):
    import camb

    pars = camb.set_params(
        H0=70.0,
        ombh2=0.0245,
        omch2=0.1225,
        mnu=0.06,
        nnu=3.046,
        standard_neutrino_neff=3.046,
        halofit_version='mead2020',
        lmax=10,
        AccuracyBoost=boost,
        lens_potential_accuracy=1.0,
        k_per_logint=k_density,
        kmax=kmax,
    )
    pars.set_matter_power(
        redshifts=[0.0, 1.0],
        kmax=kmax,
        k_per_logint=k_density,
        silent=True,
    )
    expected = {
        'AccuracyBoost': boost,
        'k_per_logint': k_density,
        'kmax': kmax,
        'nnu': 3.046,
        'halofit_version': 'mead2020',
        'max_eta_k': 18000.0,
    }
    actual = _camb_accuracy_values(pars)
    _validate_explicit_camb_accuracy(actual, expected, 'parameters')
    assert actual['k_per_logint'] == k_density
    assert actual['kmax'] == kmax

    pars.Transfer.kmax = kmax + 1.0
    with pytest.raises(ValueError, match='kmax'):
        _validate_explicit_camb_accuracy(
            _camb_accuracy_values(pars), expected, 'parameters'
        )


@pytest.mark.parametrize('record', [{'already': 1}, [], 1])
def test_accuracy_receipt_requires_fresh_dict(record):
    with pytest.raises(ValueError, match='fresh empty dict'):
        get_camb_cosmology(**_cosmology(), accuracy_record=record)
