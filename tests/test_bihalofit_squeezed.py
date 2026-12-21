"""Independent checks of the amplified long-leg difference in BiHalofit."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from cosmolike_core.theory.bihalofit import _native, model


def reference(short, middle, long, powers):
    """Evaluate the cyclic F2 expression directly with 70 decimal digits.

    Use unit coefficients, except mu = 1.5 and nu = 7. The effective
    power, one-halo factor and damping then have simple closed forms.
    Convert the supplied binary64 inputs exactly, including the tiny
    difference between the two longer sides.
    """
    with localcontext() as context:
        context.prec = 70
        sides = [Decimal.from_float(float(x)) for x in (short, middle, long)]
        linear = [Decimal.from_float(float(x)) for x in powers]
        fitted = []
        one = Decimal(1)
        damping = Decimal(1)
        for q, power in zip(sides, linear):
            ratio = (1 + q*q)/(1 + q + q*q)
            tilt = q*q.sqrt() + q**7
            fitted.append(ratio*power + 1/(tilt*(1 + q**-3)))
            one /= 2*q*(1 + 1/q)
            damping /= 1 + q

        # Sum the three large signed terms before rounding to binary64.
        three = Decimal(0)
        for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            a, b, c = sides[i], sides[j], sides[k]
            cosine = (c*c - a*a - b*b)/(2*a*b)
            f2 = (5 + 2*cosine*cosine)/7 + cosine*(a/b + b/a)/2
            three += 2*(f2 + c)*fitted[i]*fitted[j]
        return float((one + damping*three).ln()), float(fitted[1] - fitted[2])


@pytest.mark.parametrize("planes", [3, 7])
def test_squeezed_limit(planes):
    # Include equal legs, complete four-lane groups, a scalar tail and
    # ratios on both sides of the transition. R_nl = 1 in these units.
    k = np.array([0.35, 0.875, 1.125, 3.25])
    u = np.array([np.exp(-24.), 1.e-8, 0.009, 0.011])
    v = np.linspace(0., 1., 10)
    s = k[:, None]*u
    long = k[:, None, None] + s[:, :, None]*v
    middle = np.stack([k, 1/(1 + k)])
    small = np.stack([s, 1/(1 + s)])
    large = np.stack([long, 1/(1 + long)])
    coefficients = np.ones((4, 14))
    coefficients[:, 9:11] = [1.5, 7.0]
    shape = np.ones((planes, 4, u.size, v.size))
    if planes == 7:
        shape[3:5] = u[:, None]
        shape[5:7] = 1 + u[:, None]*v

    actual = _native.bihalofit_fill_baseline_table(
        middle, small, large, shape, coefficients, omp_threads=2,
    )
    for i, j, t in np.ndindex(long.shape):
        sides = np.array([s[i, j], k[i], long[i, j, t]])
        powers = np.array([small[1, i, j], middle[1, i], large[1, i, j, t]])
        expected, difference = reference(*sides, powers)
        assert abs(actual[0, i, j, t] - expected) < 4.e-14
        if sides[0] < 0.01*sides[1] and planes == 3:
            fitted = (1 + sides**2)/(1 + sides + sides**2)*powers
            fitted += 1/((sides**1.5 + sides**7)*(1 + sides**-3))
            result = model._effective_power_difference(
                sides=sides, scaled=sides, linear_today=powers, growth2=1.,
                coefficients=dict(radius=1., f=1., g=1., h=1., m=1., n=1.,
                                  mu=1.5, nu=7., p=1.), effective=fitted,
            )
            np.testing.assert_allclose(result, difference, rtol=1.e-12, atol=1.e-27)
