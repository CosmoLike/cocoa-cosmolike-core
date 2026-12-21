"""Prepare the BiHalofit matter bispectrum outside the C integration code.

The fit is Takahashi et al., arXiv:1911.07886. Its coefficients and numerical
conventions follow the retired C matter fit and Sunao Sugiyama's fastnc
TATT branch, revision 7b2336ce37a909bed51f07f32a2a4f096e71b6ce. Rafael Gomes's
three-point analyses motivated the surrounding projection pipeline. This
module supplies the dark-matter-only baseline; feedback remains a separate
physical response, applied by the existing project machinery.

Units are k in h/Mpc, P in (Mpc/h)^3 and B in (Mpc/h)^6. The background is
provided as arrays. No w0-wa expansion model or flatness relation is assumed
here. The reference fit uses P_lin(k,0) D(z)^2 and explicit scalar sigma8
normalization; it does not promote this approximation to a calibrated
massive-neutrino bispectrum model.

Original fastnc license: MIT License, Copyright (c) 2024 Sunao Sugiyama.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""

import hashlib
import json
import os
from importlib import import_module

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import exp1, exprel, gammaincc, gammaln, zeta

def uniform_segments(
    coordinates,  # coordinates at which to sample or inspect the input grid
    name,  # axis name used in grid-validation diagnostics
    maximum=10,  # largest number of uniform grid segments permitted
):
    """Return inclusive endpoints of the declared uniform coordinate pieces.

    Cocoa's grid detector compares each interval with the first spacing
    in its current piece, allowing relative rounding error 1e-9. Adjacent
    pieces share their endpoint: [(0, 20), (20, 44)] describes 45 nodes.
    This check runs before constructing native models, where an invalid
    grid would otherwise terminate the process. It changes no samples.
    """
    axis = np.asarray(coordinates, dtype=np.float64)
    if (1 != axis.ndim or 2 > axis.size
            or not np.all(np.isfinite(axis)) or np.any(0.0 >= np.diff(axis))):
        raise ValueError(f"{name} requires at least two finite increasing nodes.")
    pieces = []
    begin = 0
    spacing = axis[1] - axis[0]
    for index in range(1, axis.size):
        following = spacing
        if index < axis.size - 1:
            following = axis[index + 1] - axis[index]
        if index == axis.size - 1 or abs(following - spacing) > 1.0e-9 * spacing:
            pieces.append((begin, index))
            if len(pieces) > maximum:
                raise ValueError(
                    f"{name} has more than {maximum} uniform pieces; "
                    "construct each coordinate segment with np.linspace.",
                )
            begin = index
            spacing = following
    return pieces


# Retain the C literal for 1/(2 pi^2) while comparing numerical conventions.
# It converts dimensional P into Delta^2=k^3 P/(2 pi^2).
INVERSE_TWO_PI_SQUARED = 0.05066059182116888572
# SHA-256 of the C source text this Python fit was transcribed from. The
# provenance record stores it, so a prepared table can be traced to that
# exact equation: the C projection library itself holds no BiHalofit fit
# and only receives the finished bispectrum table.
C_SOURCE_SHA256 = (
    "af3c533d7a85ddf493ab5840823134206fcd154ac2d5cd648875185de41ac351"
)


def _axis(
    values,  # axis coordinates to copy and validate
    name,  # axis name used in error messages
    uniform=False,  # require equal spacing between consecutive coordinates
):
    """Copy four or more finite increasing coordinates, checking uniformity."""
    result = np.array(
        values,
        dtype=np.float64,
        order="C",
        copy=True,
    )
    if 1 != result.ndim or 4 > result.size:
        raise ValueError(f"{name} needs at least four nodes on one axis.")
    if not np.all(np.isfinite(result)) or np.any(0.0 >= np.diff(result)):
        raise ValueError(f"{name} must contain finite increasing coordinates.")
    if uniform:
        regular = np.linspace(
            start=result[0],
            stop=result[-1],
            num=result.size,
        )
        scale = max(1.0, float(np.max(np.abs(result))))
        tolerance = 64.0 * np.finfo(float).eps * scale
        if not np.allclose(
            result,
            regular,
            rtol=0.0,
            atol=tolerance,
        ):
            raise ValueError(f"{name} must have uniform stored coordinates.")
    return result


def _integer(
    value,  # grid count to validate
    name,  # name of the integer count in error messages
    minimum,  # smallest permitted integer count
):
    """Require an explicit integer count before an allocation or grid build."""
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    if not np.isfinite(value) or int(value) != value or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    if value > np.iinfo(np.int32).max:
        raise ValueError(f"{name} exceeds the C integer range.")
    return int(value)


def _variance_settings(
    fit_nz,  # redshifts used to fit the nonlinear radius and slope
    table_boost,  # refinement of the interpolation grid
    source_readers,  # use the upstream cubic-spline boundary rule
    variance_nodes,  # quadrature nodes for the variance
    slope_nodes,  # quadrature nodes for the local spectral slope
    radius_rtol,  # fractional tolerance on the radius solve
):
    """Use identical controls for the fit, its input hash and saved settings.

    For example, 16, 16.0 and a NumPy integer of value 16 all specify
    the same quadrature. Check the counts before converting to integers
    so a fractional order cannot be truncated to a valid one.
    """
    if not isinstance(source_readers, (bool, np.bool_)):
        raise ValueError("source_readers must be an explicit Boolean.")
    if (not isinstance(radius_rtol, (float, int, np.floating, np.integer))
            or not np.isfinite(radius_rtol) or 0.0 >= radius_rtol
            or 1.0 <= radius_rtol):
        raise ValueError("radius_rtol must lie between zero and one.")
    return {
        "fit_nz": _integer(
            value=fit_nz,
            name="fit_nz",
            minimum=4,
        ),
        "table_boost": _integer(
            value=table_boost,
            name="table_boost",
            minimum=1,
        ),
        "source_readers": bool(source_readers),
        "variance_nodes": _integer(
            value=variance_nodes,
            name="variance_nodes",
            minimum=4,
        ),
        "slope_nodes": _integer(
            value=slope_nodes,
            name="slope_nodes",
            minimum=4,
        ),
        "radius_rtol": float(radius_rtol),
    }


def _values(
    values,  # table to copy and validate
    shape,  # required array dimensions
    name,  # table name used in error messages
    positive=False,  # require strictly positive table values
):
    """Own finite values with declared axes and optional positivity."""
    result = np.array(
        values,
        dtype=np.float64,
        order="C",
        copy=True,
    )
    if result.shape != shape or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} requires finite values with shape {shape}.")
    if positive and np.any(0.0 >= result):
        raise ValueError(f"{name} must be strictly positive.")
    return result


def input_hashes(
    arrays,  # named input arrays included in the content hash
    settings,  # scalar cosmological and numerical control values
):
    """Hash names, shapes, dtypes, every array byte and scalar/control values.

    This is the calculation's input record, not a hash of its answer.
    Dictionary keys are sorted so insertion order cannot change the record.
    File-based A/B gates must additionally record data, covariance and masks;
    the equation-level producer does not read those survey inputs.
    """
    result = {}
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        header = json.dumps({"shape": array.shape, "dtype": array.dtype.str})
        digest = hashlib.sha256(header.encode("utf-8"))
        digest.update(array.tobytes(order="C"))
        result[name] = digest.hexdigest()
    controls = json.dumps(
        settings,
        sort_keys=True,
        allow_nan=False,
    )
    result["settings"] = hashlib.sha256(controls.encode("utf-8")).hexdigest()
    return result


class _Curve:
    """Prepare a cubic once, then use arithmetic cells on a dense uniform grid.

    Production uses natural boundaries on each declared uniform piece.
    Cubic evaluation prepares dense samples once; repeated read() calls
    select a piece and find a cell by index arithmetic. Reference mode
    retains the original not-a-knot cubic for comparisons with fastnc.
    """

    def __init__(
        self,
        x,  # strictly increasing interpolation coordinates
        y,  # values on the interpolation coordinates
        natural=False,  # use natural endpoint conditions for the interpolating spline
    ):
        """Copy the nodes and fit one cubic spline per declared uniform piece.

        With natural=True each uniform piece gets a natural cubic (second
        derivative zero at its ends); with natural=False one not-a-knot
        cubic covers the whole range, as the upstream readers do. The end
        slopes from the outermost node pairs let read() extend the values
        with their original slope beyond the grid.
        """
        self.x = np.array(
            x,
            dtype=np.float64,
            copy=True,
        )
        self.y = np.array(
            y,
            dtype=np.float64,
            copy=True,
        )
        boundary = "natural" if natural else "not-a-knot"
        self.pieces = [(0, self.x.size - 1)]
        if natural:
            self.pieces = uniform_segments(coordinates=self.x, name="BiHalofit curve")
        self.cubics = []
        for first, last in self.pieces:
            curve = CubicSpline(
                x=self.x[first:last + 1],
                y=self.y[first:last + 1],
                bc_type=boundary,
            )
            self.cubics.append(curve)
        self.low_slope = (self.y[1] - self.y[0]) / (self.x[1] - self.x[0])
        self.high_slope = (self.y[-1] - self.y[-2]) / (
            self.x[-1] - self.x[-2])
        self.inverse_spacing = None

    def shift(self, offset):
        """Add a constant without refitting second derivatives or end slopes."""
        self.y += offset
        for cubic in self.cubics:
            cubic.c[-1, :] += offset

    def prepare_uniform(self, boost):
        """Refine original intervals before any repeated triangle evaluation."""
        count = (self.x.size - 1) * boost + 1
        if count > np.iinfo(np.int32).max:
            raise ValueError("Dense BiHalofit reader exceeds the C range.")
        axis = np.empty(shape=count)
        values = np.empty(shape=count)
        pieces = []
        inverse = []
        for segment, (first, last) in enumerate(self.pieces):
            lower = first * boost
            upper = last * boost
            nodes = np.linspace(
                start=self.x[first],
                stop=self.x[last],
                num=upper - lower + 1,
            )
            axis[lower:upper + 1] = nodes
            values[lower:upper + 1] = self.cubics[segment](x=nodes)
            pieces.append((lower, upper))
            inverse.append((upper - lower) / (nodes[-1] - nodes[0]))
        self.y = values
        self.x = axis
        self.pieces = pieces
        self.inverse_spacing = inverse
        self.cubics = None

    def cells(self, query, segment):
        """Locate samples on one dense uniform piece, including its ends."""
        first, last = self.pieces[segment]
        position = (query - self.x[first]) * self.inverse_spacing[segment]
        left = np.floor(np.clip(position, 0, last - first - 1))
        return first + left.astype(np.intp), position - left

    def read(
        self,
        coordinates,  # coordinates at which to sample or inspect the input grid
        endpoint_power=False,  # True extends log P with the original end slopes
    ):
        """Read y; endpoint_power extends log P with its original slope."""
        query = np.asarray(coordinates, dtype=np.float64)
        # At most ten uniform pieces need inspection, independent of the
        # number of samples. Queries beyond the ends use the edge piece.
        values = np.empty_like(query)
        for segment, (first, last) in enumerate(self.pieces):
            if self.inverse_spacing is None:
                candidate = self.cubics[segment](x=query)
            else:
                index, fraction = self.cells(query, segment)
                candidate = self.y[index] + fraction * (
                    self.y[index + 1] - self.y[index])
            if 0 == segment:
                values = candidate
            else:
                values = np.where(
                    query >= self.x[first],
                    candidate,
                    values,
                )
        if endpoint_power:
            below = self.y[0] + self.low_slope * (query - self.x[0])
            above = self.y[-1] + self.high_slope * (query - self.x[-1])
            values = np.where(
                query < self.x[0],
                below,
                values,
            )
            values = np.where(
                query > self.x[-1],
                above,
                values,
            )
        return values


def _simpson_uniform(
    values,  # integrand samples on the uniform grid
    spacing,  # distance between consecutive quadrature nodes
):
    """Integrate the last axis with the C Simpson/Cartwright end correction."""
    count = values.shape[-1]
    odd_count = count - 1 if 0 == count % 2 else count
    total = values[..., 0] + values[..., odd_count - 1]
    total += 4.0 * np.sum(values[..., 1:odd_count - 1:2], axis=-1)
    total += 2.0 * np.sum(values[..., 2:odd_count - 1:2], axis=-1)
    total *= spacing / 3.0
    if 0 == count % 2:
        # An even node count leaves one interval. Integrating the
        # quadratic through the last three nodes over just this interval
        # gives weights -1/12, 2/3 and 5/12 from left to right.
        total += spacing * (5.0 * values[..., -1] / 12.0
                            + 2.0 * values[..., -2] / 3.0
                            - values[..., -3] / 12.0)
    return total


def _gamma_fraction(
    shape,  # shape parameter of the incomplete gamma function
    lower,  # lower integration bound of the gamma-function term
):
    """Evaluate the upper-gamma fraction for x>1 and negative or small a.

    This expression returns the unnormalized upper integral directly, so
    it also avoids the large-x cancellation of downward recurrence when a
    is negative. No Gamma(a) normalization or division by a is involved.
    """
    x = lower
    epsilon = np.finfo(float).eps
    # Modified Lentz evaluation of the upper-gamma continued fraction.
    # Tiny-denominator protection bounds reciprocals within float range.
    tiny = np.finfo(float).tiny / epsilon
    denominator = x + 1.0 - shape
    c_value = np.full(shape=x.shape, fill_value=1.0 / tiny)
    d_value = 1.0 / denominator
    fraction = d_value.copy()
    active = np.ones(shape=x.shape, dtype=bool)
    for order in range(1, 1024):
        numerator = -order * (order - shape)
        denominator += 2.0
        d_value = numerator * d_value + denominator
        c_value = denominator + numerator / c_value
        d_value = np.where(
            np.abs(d_value) < tiny,
            np.copysign(tiny, d_value),
            d_value,
        )
        c_value = np.where(
            np.abs(c_value) < tiny,
            np.copysign(tiny, c_value),
            c_value,
        )
        d_value = 1.0 / d_value
        multiplier = d_value * c_value
        fraction[active] *= multiplier[active]
        active &= np.abs(multiplier - 1.0) > 4.0 * epsilon
        if not np.any(active):
            break
    if np.any(active):
        raise ValueError("The upper-gamma fraction did not converge.")
    with np.errstate(under="ignore"):
        result = np.exp(-x + shape * np.log(x)) * fraction
    if np.any(~np.isfinite(result)) or np.any(0.0 > result):
        raise ValueError("The upper-gamma fraction failed its finite check.")
    return result


def _gamma_near_zero(
    shape,  # shape parameter of the incomplete gamma function
    lower,  # lower integration bound of the gamma-function term
):
    """Evaluate Gamma(a,x) near a=0 without dividing a cancellation by a.

    For x<=1, subtract the lower-gamma series from Gamma(a) analytically.
    Writing L=log Gamma(1+a)/a removes its pole before floating arithmetic:
      Gamma(a,x)=x^a [(L-log x) exprel(a(L-log x)) - S],
      S=sum(n>=1) (-x)^n/[n! (a+n)].
    Here exprel(t)=(exp(t)-1)/t is itself evaluated stably by SciPy. The
    convergent zeta series for L is retained through a^5; for |a|<1e-3,
    the next term is below 2e-19. For x>1, the usual upper-gamma continued
    fraction converges without this subtraction. Both iterations have a
    fixed maximum length and an explicit failure; neither changes the
    physical integration nodes of the BiHalofit fit.
    """
    epsilon = np.finfo(float).eps
    result = np.empty_like(lower)
    small = 1.0 >= lower
    if np.any(small):
        x = lower[small]
        coefficient = 0.0
        for order in range(
            6,
            1,
            -1,
        ):
            value = (-1.0)**order * zeta(order, 1.0) / order
            coefficient = value + shape * coefficient
        log_gamma_ratio = -np.euler_gamma + shape * coefficient
        difference = log_gamma_ratio - np.log(x)
        first = difference * exprel(shape * difference)
        power = -x
        series = power / (shape + 1.0)
        for order in range(2, 128):
            power *= -x / order
            term = power / (shape + order)
            series += term
            if np.all(np.abs(term) <= epsilon * np.abs(series)):
                break
        else:
            raise ValueError("The near-zero gamma series did not converge.")
        result[small] = np.exp(shape * np.log(x)) * (first - series)
    if np.any(~small):
        result[~small] = _gamma_fraction(shape=shape, lower=lower[~small])
    if np.any(~np.isfinite(result)) or np.any(0.0 > result):
        raise ValueError("The near-zero gamma evaluation failed its check.")
    return result


def _upper_gamma(
    shape,  # shape parameter of the incomplete gamma function
    lower,  # lower integration bound of the gamma-function term
):
    """Return Gamma(shape,lower), including nonpositive shape if needed.

    SciPy's normalized gammaincc accepts positive shape. Recurrence extends
    the unnormalized integral to negative shape; Gamma(0,x)=E1(x) handles
    its zero step. Large lower bounds can underflow to a zero tail, as GSL
    permits in the C calculation. Negative or nonfinite answers are refused.
    """
    lower = np.asarray(lower, dtype=np.float64)
    if np.any(0.0 >= lower):
        raise ValueError("Gaussian tail requires a positive lower bound.")
    if 1.0e-3 > abs(shape):
        if 0.0 == shape:
            return exp1(lower)
        return _gamma_near_zero(shape=shape, lower=lower)
    if 0.0 > shape and np.any(1.0 < lower):
        # One split sends every large-x value to the direct fraction.
        # The remaining call contains only x<=1 and cannot split again.
        large = 1.0 < lower
        value = np.empty_like(lower)
        value[large] = _gamma_fraction(shape=shape, lower=lower[large])
        if np.any(~large):
            value[~large] = _upper_gamma(shape=shape, lower=lower[~large])
        return value
    steps = max(0, int(np.floor(-shape)) + 1)
    raised = shape + steps
    with np.errstate(divide="ignore", under="ignore"):
        value = np.exp(gammaln(raised) + np.log(gammaincc(raised, lower)))
        for step in range(steps):
            current = raised - step - 1.0
            if 0.0 == current:
                value = exp1(lower)
            elif 1.0e-3 > abs(current):
                value = _gamma_near_zero(shape=current, lower=lower)
            else:
                boundary = np.exp(current * np.log(lower) - lower)
                value = (value - boundary) / current
    if np.any(~np.isfinite(value)) or np.any(0.0 > value):
        raise ValueError("Gaussian upper-gamma tail failed its finite check.")
    return value


def fit_redshifts(
    zmax,  # upper redshift of the tabulated calculation
    fit_nz=33,  # redshift sampling of the BiHalofit fit
    source_readers=False,  # True keeps the upstream not-a-knot cubic readers
):
    """Return uniform production or upstream-comparison fit anchors."""
    fit_nz = _integer(
        value=fit_nz,
        name="fit_nz",
        minimum=4,
    )
    if not np.isfinite(zmax) or 0.0 >= zmax:
        raise ValueError("The fit requires a finite positive redshift maximum.")
    if not source_readers:
        return np.linspace(
            start=0.0,
            stop=zmax,
            num=fit_nz,
        )
    nodes = []
    index = 0
    while 0.15 * index < min(0.5, zmax):
        nodes.append(0.15 * index)
        index += 1
    if 0.5 < zmax:
        index = 0
        while 0.5 + 0.3 * index < zmax:
            nodes.append(0.5 + 0.3 * index)
            index += 1
    nodes.append(zmax)
    if 4 > len(nodes):
        return np.linspace(
            start=0.0,
            stop=zmax,
            num=4,
        )
    return np.asarray(nodes, dtype=np.float64)


def reference_smoothed_variance(
    linear,  # linear matter spectrum entering the smoothing integral
    radius,  # smoothing radius of the variance integral
    growth_squared,  # squared linear growth factor at the chosen redshift
    window,  # smoothing window applied in the variance integral
    logk_min,  # lower logarithmic wavenumber of the variance integral
    count,  # number of quadrature or grid nodes
    tail,  # True adds the analytic Gaussian tail above 100 h/Mpc
):
    """Integrate k^3 P W^2/(2 pi^2) on a uniform log k grid."""
    rule = _smoothing_rule(linear, window, logk_min, count, tail)
    return rule(radius, growth_squared)


def _smoothing_rule(linear, window, logk_min, count, tail):
    """Prepare the k-dependent part once for all trial smoothing radii.

    Window 0 is the spherical top hat for sigma8. Window 1 is the
    Gaussian of Takahashi et al. (B1). Multiplying the Gaussian by kR
    before squaring (window 2) gives -0.5 d(sigma_G^2)/d ln R.
    """
    coordinates = np.linspace(logk_min, np.log(100.0), count)
    spacing = (coordinates[-1] - coordinates[0]) / (count - 1)
    wave = np.exp(coordinates)
    power = np.exp(linear.read(coordinates, endpoint_power=True))
    spectrum = power * wave * wave * wave * INVERSE_TWO_PI_SQUARED
    if tail:
        # Continue k^3 P beyond 100 h/Mpc with the last log slope.
        end = coordinates[-1]
        previous = end - spacing
        log_last = linear.read(end, endpoint_power=True) + 3.0 * end
        log_previous = linear.read(previous, endpoint_power=True) + 3.0*previous
        slope = float((log_last - log_previous) / spacing)
        amplitude = 0.5 * np.exp(log_last - slope * end)

    def integrate(radius, growth_squared):
        # Each radius gives one row, with the k samples on the last axis.
        radius = np.asarray(radius, dtype=np.float64)
        x = radius[..., None] * wave
        if 0 == window:
            # sin(x) - x*cos(x) loses significant digits for small kR.
            # Use the Taylor expansion only there, including x = 0.
            square = x * x
            small = 1.0e-3 > np.abs(x)
            kernel = np.empty_like(x)
            kernel[small] = (1.0 - square[small] / 10.0
                             + square[small]**2 / 280.0)
            large = x[~small]
            kernel[~small] = 3.0 * (
                np.sin(large) - large * np.cos(large)) / large**3
        else:
            kernel = np.exp(-0.5 * x * x)
            if 2 == window:
                kernel *= x

        integrand = spectrum * np.asarray(growth_squared)[..., None]
        values = integrand * kernel * kernel
        result = _simpson_uniform(values=values, spacing=spacing)
        if tail:
            # With t=(kR)^2 the remaining Gaussian integral is an upper
            # incomplete gamma function with lower limit (100 R)^2.
            gamma = _upper_gamma(shape=0.5*slope, lower=(100.0*radius)**2)
            result += (amplitude * radius**(-slope) * gamma
                       * INVERSE_TWO_PI_SQUARED * growth_squared)
        if np.any(~np.isfinite(result)) or np.any(0.0 >= result):
            raise ValueError("BiHalofit variance must be positive and finite.")
        return result

    return integrate


class BiHalofit:
    """Own the supplied background and the fitted matter-bispectrum equation.

    Inputs use h/Mpc for k and (Mpc/h)^3 for P(k,0). The background
    starts at z=0 with D(0)=1. Without supplied variance anchors the
    reference calculation normalizes the spectrum to the given sigma8.
    With anchors the supplied power amplitude is retained.

    The tree, one-halo and three-halo components are diagnostics. Only
    the positive full bispectrum supplies the logarithmic table for C.
    """

    def __init__(
        self,
        k,  # positive comoving wavenumber nodes
        p_linear0,  # present-day linear matter power at the wavenumber nodes
        z,  # redshift coordinates of the input tables
        growth,  # linear growth factor on the redshift grid
        omega_m_z,  # matter density fraction on the redshift grid
        ns,  # primordial scalar spectral index
        sigma8,  # present-day linear rms fluctuation in spheres of radius 8 Mpc/h
        fit_nz=33,  # redshift sampling of the BiHalofit fit
        table_boost=8,  # refinement of the 1D power, background and fit readers
        source_readers=False,  # True keeps the upstream not-a-knot cubic readers
        omega_m_redshift=None,  # optional separate redshifts for omega_m_z
        variance_nodes=1000,  # number of nodes in the smoothed-variance integral
        slope_nodes=2000,  # number of nodes used to estimate the local spectral slope
        radius_rtol=1.0e-5,  # relative tolerance of the nonlinear-radius solve
        variance=None,  # optional z, rnl, neff and sigma8 arrays at fit nodes
    ):
        """Validate and copy every input table, then prepare the readers.

        Copies keep the fit independent of later edits to the inputs.
        """
        self.k = _axis(values=k, name="power k")
        self.z = _axis(values=z, name="background z")
        if 0.0 >= self.k[0] or 0.0 != self.z[0]:
            raise ValueError("Require k>0 and background z starting at 0.")
        self.p_linear0 = _values(
            values=p_linear0,
            shape=self.k.shape,
            name="p_linear0",
            positive=True,
        )
        self.growth = _values(
            values=growth,
            shape=self.z.shape,
            name="growth",
            positive=True,
        )
        if 1.0e-12 < abs(self.growth[0] - 1.0):
            raise ValueError("Growth must be normalized to D(0)=1.")
        if omega_m_redshift is None:
            omega_m_redshift = self.z
        self.omega_m_redshift = _axis(
            values=omega_m_redshift, name="Omega_m redshift")
        self.omega_m_z = _values(
            values=omega_m_z,
            shape=self.omega_m_redshift.shape,
            name="omega_m_z",
            positive=True,
        )
        if (0.0 < self.omega_m_redshift[0]
                or self.omega_m_redshift[-1] < self.z[-1]):
            raise ValueError("Omega_m samples must cover the whole background.")
        if (not np.isscalar(ns) or not np.isscalar(sigma8)
                or not np.isfinite(ns) or not np.isfinite(sigma8)
                or 0.0 >= sigma8):
            raise ValueError("Require finite ns and positive finite sigma8.")
        settings = _variance_settings(
            fit_nz=fit_nz,
            table_boost=table_boost,
            source_readers=source_readers,
            variance_nodes=variance_nodes,
            slope_nodes=slope_nodes,
            radius_rtol=radius_rtol,
        )
        self.ns = float(ns)
        self.sigma8 = float(sigma8)
        self.fit_nz = settings["fit_nz"]
        self.table_boost = settings["table_boost"]
        self.source_readers = settings["source_readers"]
        self.variance_nodes = settings["variance_nodes"]
        self.slope_nodes = settings["slope_nodes"]
        self.radius_rtol = settings["radius_rtol"]
        logk = np.log(self.k)
        uniform_segments(
            coordinates=logk,
            name="BiHalofit log k",
            maximum=1,
        )
        natural = not self.source_readers
        self._linear = _Curve(
            x=logk,
            y=np.log(self.p_linear0),
            natural=natural,
        )
        self._growth = _Curve(
            x=self.z,
            y=self.growth,
            natural=natural,
        )
        omega = _Curve(
            x=self.omega_m_redshift,
            y=self.omega_m_z,
            natural=natural,
        )
        if np.array_equal(self.omega_m_redshift, self.z):
            self.background_omega_m_z = self.omega_m_z.copy()
        else:
            self.background_omega_m_z = omega.read(coordinates=self.z)
        if np.any(0.0 >= self.background_omega_m_z):
            raise ValueError("Interpolated Omega_m must be positive.")

        if variance is None:
            # The reference first normalizes with a 1e-3 h/Mpc lower bound.
            # Fit variances then use 1e-4. Keeping both bounds is necessary for
            # equation comparisons; replacing the normalization is separate work.
            normalization = self._variance(
                radius=np.asarray(8.0),
                growth_squared=1.0,
                window=0,
                logk_min=np.log(1.0e-3),
                count=self.variance_nodes,
                tail=False,
            )
            self.power_normalization = self.sigma8**2 / float(normalization)
            self._linear.shift(offset=np.log(self.power_normalization))
            anchors = fit_redshifts(
                zmax=self.z[-1],
                fit_nz=self.fit_nz,
                source_readers=self.source_readers,
            )
            growth_squared = self._growth.read(coordinates=anchors)**2
            radius = self._nonlinear_radius(growth_squared=growth_squared)
            # At R_nl, sigma_G^2 = 1. Equation B2 gives
            # n_eff = -3 - d ln(sigma_G^2)/d ln R. Differentiating
            # exp(-(kR)^2) supplies -2(kR)^2 under the integral.
            spectral = -3.0 + 2.0 * self._variance(
                radius=radius,
                growth_squared=growth_squared,
                window=2,
                logk_min=np.log(1.0e-4),
                count=self.slope_nodes,
                tail=False,
            )
            sigma8z = np.sqrt(
                self._variance(
                    radius=np.full(anchors.shape, 8.0),
                    growth_squared=growth_squared,
                    window=0,
                    logk_min=np.log(1.0e-4),
                    count=self.variance_nodes,
                    tail=False,
                ),
            )
        else:
            if set(variance) != {
                "z",
                "rnl",
                "neff",
                "sigma8",
            }:
                raise ValueError(
                    "Shared fit variance requires exactly z/rnl/neff/sigma8.",
                )
            anchors = _axis(values=variance["z"], name="shared fit redshift")
            uniform_segments(coordinates=anchors, name="shared fit redshift")
            if 4 > anchors.size or 0.0 != anchors[0] or anchors[-1] != self.z[-1]:
                raise ValueError(
                    "Shared fit anchors must span exactly 0..background zmax "
                    "with at least four nodes.",
                )
            radius = _values(
                values=variance["rnl"],
                shape=anchors.shape,
                name="shared nonlinear radius",
                positive=True,
            )
            spectral = _values(
                values=variance["neff"],
                shape=anchors.shape,
                name="shared effective index",
                positive=False,
            )
            sigma8z = _values(
                values=variance["sigma8"],
                shape=anchors.shape,
                name="shared sigma8(z)",
                positive=True,
            )
            self.power_normalization = 1.0
        # Supplied anchors change who evaluates the smoothing integral,
        # not the interpolation convention selected for the comparison.
        natural = not self.source_readers
        self._radius = _Curve(
            x=anchors,
            y=radius,
            natural=natural,
        )
        self._neff = _Curve(
            x=anchors,
            y=spectral,
            natural=natural,
        )
        self._sigma8z = _Curve(
            x=anchors,
            y=sigma8z,
            natural=natural,
        )
        self._omega = _Curve(
            x=anchors,
            y=omega.read(coordinates=anchors),
            natural=natural,
        )
        self.fit_anchors = anchors
        self.radius_anchors = radius
        self.neff_anchors = spectral
        self.sigma8_anchors = sigma8z
        if not self.source_readers:
            for curve in (
                self._linear,
                self._growth,
                self._radius,
                self._neff,
                self._sigma8z,
                self._omega,
            ):
                curve.prepare_uniform(boost=self.table_boost)

    def _variance(
        self,
        radius,  # smoothing radius of the variance integral
        growth_squared,  # squared linear growth factor at the chosen redshift
        window,  # smoothing window applied in the variance integral
        logk_min,  # lower logarithmic wavenumber of the variance integral
        count,  # number of quadrature or grid nodes
        tail,  # True adds the analytic Gaussian tail above 100 h/Mpc
    ):
        """Evaluate the independent finite-grid reference on this spectrum."""
        return reference_smoothed_variance(
            linear=self._linear,
            radius=radius,
            growth_squared=growth_squared,
            window=window,
            logk_min=logk_min,
            count=count,
            tail=tail,
        )

    def _nonlinear_radius(self, growth_squared):
        """Solve sigma_G(R,z)=1 with the legacy bracket and stop criterion."""
        lower = np.full(growth_squared.shape, 0.01)
        upper = np.full(growth_squared.shape, 1.0e4)
        # The bisection changes R alone. Reuse all k samples and the
        # high-k slope, keeping the original quadrature and stopping test.
        variance = _smoothing_rule(
            self._linear, window=1, logk_min=np.log(1.0e-4),
            count=self.variance_nodes, tail=True,
        )
        at_lower = variance(lower, growth_squared) - 1.0
        for retry in range(10):
            retrying = 0.0 > at_lower
            if not np.any(retrying):
                break
            lower[retrying] *= 0.5
            at_lower = variance(lower, growth_squared) - 1.0
        at_upper = variance(upper, growth_squared) - 1.0
        if np.any(0.0 > at_lower) or np.any(0.0 < at_upper):
            raise ValueError("BiHalofit nonlinear radius is not bracketed.")
        active = np.ones(lower.shape, dtype=bool)
        for iteration in range(100):
            middle = 0.5 * (lower + upper)
            value = variance(middle, growth_squared) - 1.0
            move_lower = active & (0.0 < value)
            move_upper = active & ~move_lower
            lower[move_lower] = middle[move_lower]
            upper[move_upper] = middle[move_upper]
            active &= upper - lower > self.radius_rtol * middle
            if not np.any(active):
                break
        if np.any(active):
            raise ValueError("The nonlinear-radius solve did not converge.")
        return 0.5 * (lower + upper)

    def _coefficients(self, redshift):
        """Evaluate Takahashi's fitted polynomials in neff and log10 sigma8."""
        spectral = self._neff.read(coordinates=redshift)
        spectral2 = spectral * spectral
        spectral3 = spectral2 * spectral
        amplitude = np.log10(self._sigma8z.read(coordinates=redshift))
        amplitude2 = amplitude * amplitude
        amplitude3 = amplitude2 * amplitude
        matter = self._omega.read(coordinates=redshift)
        # B8 fits the one-halo coefficients. The triangle ratios enter
        # later, once the three side lengths are known.
        return {
            "radius": self._radius.read(coordinates=redshift),
            "loga": -2.167 - 2.944 * amplitude - 1.106 * amplitude2
                    - 2.865 * amplitude3,
            "b": 10.0**(-3.428 - 2.681 * amplitude + 1.624 * amplitude2
                         - 0.095 * amplitude3),
            "c": 10.0**(0.159 - 1.107 * spectral),
            "logalpha": -4.348 - 3.006 * spectral - 0.5745 * spectral2,
            "alpha_shape": 10.0**(-0.9 + 0.2 * spectral),
            "logbeta": -1.731 - 2.845 * spectral - 1.4995 * spectral2
                       - 0.2811 * spectral3,
            "gamma": 10.0**(0.182 + 0.57 * spectral),
            # B10 fits the enhanced power, damping and cyclic correction
            # of the three-halo term.
            "f": 10.0**(-10.533 - 16.838 * spectral - 9.3048 * spectral2
                         - 1.8263 * spectral3),
            "g": 10.0**(2.787 + 2.405 * spectral + 0.4577 * spectral2),
            "h": 10.0**(-1.118 - 0.394 * spectral),
            "m": 10.0**(-2.605 - 2.434 * amplitude + 5.71 * amplitude2),
            "n": 10.0**(-4.468 - 3.08 * amplitude + 1.035 * amplitude2),
            "mu": 10.0**(15.312 + 22.977 * spectral + 10.9579 * spectral2
                          + 1.6586 * spectral3),
            "nu": 10.0**(1.347 + 1.246 * spectral + 0.4525 * spectral2),
            "p": 10.0**(0.071 - 0.433 * spectral),
            "e": 10.0**(-0.632 + 0.646 * spectral),
            "d": 10.0**(-0.483 + 0.892 * amplitude - 0.086 * matter),
        }

    def evaluate(
        self,
        k1,  # magnitude of the first triangle side
        k2,  # magnitude of the second triangle side
        k3,  # magnitude of the third triangle side
        z,  # query redshift or array broadcast over the triangles
        component=0,  # bispectrum component selected for evaluation
    ):
        """Evaluate broadcast triangles, returning B in (Mpc/h)^6.

        component is 0/full, 1/tree, 2/one-halo or 3/three-halo. Three
        positive finite lengths must close; redshifts stay inside the supplied
        background. All triangle operations are NumPy arrays. Sorting and
        power-of-two rescaling keep the squeezed-limit subtractions stable.
        """
        if component not in (
            0,
            1,
            2,
            3,
        ):
            raise ValueError("BiHalofit component must be 0, 1, 2 or 3.")
        query_z = np.asarray(z, dtype=np.float64)
        if (np.any(~np.isfinite(query_z)) or np.any(0.0 > query_z)
                or np.any(query_z > self.z[-1])):
            raise ValueError("Bispectrum redshift lies outside the background.")
        arrays = np.broadcast_arrays(
            k1,
            k2,
            k3,
            query_z,
        )
        sides = np.stack(arrays[:3], axis=-1).astype(np.float64)
        if np.any(~np.isfinite(sides)) or np.any(0.0 >= sides):
            raise ValueError("Bispectrum sides must be positive and finite.")
        sides.sort(axis=-1)
        maximum = sides[..., 2]
        tolerance = 32.0 * np.finfo(float).eps
        if np.any(2.0 * maximum > np.sum(sides, axis=-1) * (1.0 + tolerance)):
            raise ValueError("Bispectrum sides do not close into a triangle.")
        # Scale all three sides by the same power of two. This is exact
        # for normal numbers and keeps products near unity for the ratios.
        exponent = np.frexp(maximum)[1]
        normalized = np.ldexp(sides, -exponent[..., None])
        if np.any(0.0 >= normalized):
            raise ValueError("Triangle side ratio underflows double precision.")
        growth = self._growth.read(coordinates=query_z)
        linear_today = np.exp(self._linear.read(np.log(sides), endpoint_power=True))
        # One growth factor per triangle multiplies all three side powers.
        # Retain P(k,0) for the factored squeezed difference below; subtract
        # unequal unevolved powers before applying their common growth.
        growth2 = growth * growth
        linear = linear_today * growth2[..., None]
        if 1 == component:
            return _tree_sum(sides=normalized, power=linear)
        coefficients = self._coefficients(redshift=query_z)
        (
            small,
            middle,
            large,
        ) = np.moveaxis(
            normalized,
            -1,
            0,
        )
        # B9 uses r1=s/l and r2=(s+k-l)/l. Subtract k from l first
        # to avoid losing the small side when k and l are nearly equal.
        ratio1 = small / large
        ratio2 = (small - (large - middle)) / large
        # The -0.310 and 0.007 shape corrections are fits (B8). Capping
        # alpha keeps the one-halo term subdominant at low k.
        amplitude = 10.0**(coefficients["loga"]
                          - 0.310 * ratio1**coefficients["gamma"])
        alpha = np.minimum(
            10.0**(coefficients["logalpha"]
                                 + coefficients["alpha_shape"] * ratio2**2),
            1.0 - 2.0 * self.ns / 3.0,
        )
        beta = 10.0**(coefficients["logbeta"] + 0.007 * ratio2)
        scaled = sides * coefficients["radius"][..., None]
        one_halo = np.ones(sides.shape[:-1])
        damping = np.ones(sides.shape[:-1])
        effective = np.empty_like(sides)
        # B4 multiplies one factor per leg. B6 gives the enhanced P
        # and damping I on each side. Each array spans all triangles.
        with np.errstate(over="ignore", under="ignore"):
            for leg in range(3):
                wave = scaled[..., leg]
                one_halo /= ((amplitude * wave**alpha
                              + coefficients["b"] * wave**beta)
                             * (1.0 + 1.0 / (coefficients["c"] * wave)))
                effective[..., leg] = (
                    (1.0 + coefficients["f"] * wave * wave)
                    / (1.0 + coefficients["g"] * wave
                       + coefficients["h"] * wave * wave) * linear[..., leg]
                    + 1.0 / ((coefficients["m"] * wave**coefficients["mu"]
                              + coefficients["n"] * wave**coefficients["nu"])
                             * (1.0 + (coefficients["p"] * wave)**(-3.0))))
                damping /= 1.0 + coefficients["e"] * wave
        # B5 adds d*q_opposite to F2 for each cyclic pair, then
        # multiplies the sum by I(k1) I(k2) I(k3).
        power_difference = _effective_power_difference(
            sides=sides, scaled=scaled, linear_today=linear_today,
            growth2=growth2, coefficients=coefficients, effective=effective,
        )
        three_halo = _tree_sum(
            sides=normalized, power=effective,
            power_difference=power_difference,
        )
        for leg in range(3):
            next_leg = (leg + 1) % 3
            opposite = (leg + 2) % 3
            three_halo += (2.0 * coefficients["d"] * scaled[..., opposite]
                           * effective[..., leg] * effective[..., next_leg])
        three_halo *= damping
        if 2 == component:
            result = one_halo
        elif 3 == component:
            result = three_halo
        else:
            result = one_halo + three_halo
        if np.any(~np.isfinite(result)):
            raise ValueError("BiHalofit is not finite on this domain.")
        return result


def _effective_power_difference(
    sides,        # sorted physical triangle sides (s, k, l)
    scaled,       # q_i = k_i * R_NL
    linear_today, # supplied P_lin(k, 0) evaluated on each leg
    growth2,      # common squared linear growth of the triangle
    coefficients, # fitted coefficients at the query redshift
    effective,    # ordinary P_eff from B6, in side order
):
    """Evaluate P_eff(k)-P_eff(l) robustly for the singular F2 term.

    Only for s < 0.01 k, use analytic differences instead of subtracting
    nearly equal fitted powers. The ratios and weight are computed from the
    actual rounded physical side gap l-k. The binary64 NumPy log1p and
    expm1 functions resolve small relative power increments without relying
    on the native implementation's binomial approximation.

    Write P_eff(q) = A(q) P_lin(k,0) D^2 + C(q), with
    A(q)=(1+f q^2)/(1+g q+h q^2) and C(q)=S(q)/T(q),
    S(q)=(p q)^3/[1+(p q)^3], T(q)=m q^mu+n q^nu.
    All ordinary P_eff terms and all other triangle configurations retain
    their existing evaluations. Exceptional scales for which the factored
    numerical form is ill-defined retain the direct subtraction.
    """
    difference = np.array(effective[..., 1] - effective[..., 2], copy=True)
    squeezed = sides[..., 0] < 0.01 * sides[..., 1]
    if not np.any(squeezed):
        return difference

    # The coefficients and growth may be scalars or broadcast redshift
    # arrays. Evaluate just the entries where the difference is amplified.
    def selected(values):
        return np.broadcast_to(values, squeezed.shape)[squeezed]

    q1 = scaled[..., 1][squeezed]
    q2 = scaled[..., 2][squeezed]
    k = sides[..., 1][squeezed]
    long = sides[..., 2][squeezed]
    p1 = linear_today[..., 1][squeezed]
    p2 = linear_today[..., 2][squeezed]
    radius = selected(coefficients["radius"])
    f = selected(coefficients["f"])
    g = selected(coefficients["g"])
    h = selected(coefficients["h"])
    m = selected(coefficients["m"])
    n = selected(coefficients["n"])
    mu = selected(coefficients["mu"])
    nu = selected(coefficients["nu"])
    p = selected(coefficients["p"])

    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        # The physical side gap, not two separately rounded q values,
        # determines both the absolute and relative scaled increments.
        gap = long - k
        x = gap/k
        dq = -gap*radius
        den1 = 1.0 + g*q1 + h*q1*q1
        den2 = 1.0 + g*q2 + h*q2*q2
        denominators = den1*den2
        a1 = (1.0 + f*q1*q1)/den1
        # A1-A2 after factoring q1-q2. Expanding the cross products of
        # the rational numerator and denominator leaves this polynomial.
        a_difference = dq*((f-h)*(q1+q2)-g+f*g*q1*q2)/denominators
        linear_difference = (a1*(p1-p2) + a_difference*p2)*selected(growth2)

        # Relative increments dT=(T2-T1)/T1 and dS=(S2-S1)/S1.
        # q2/q1 = 1+x algebraically, so expm1(alpha*log1p(x))
        # gives the small relative change of q^alpha.
        mu_term = m*np.power(q1, mu)
        nu_term = n*np.power(q1, nu)
        tilt = mu_term + nu_term
        c1 = 1.0/(tilt*(1.0 + np.power(p*q1, -3.0)))
        log_increment = np.log1p(x)
        dT = (mu_term/tilt)*np.expm1(mu*log_increment) + (
            nu_term/tilt)*np.expm1(nu*log_increment)
        # For S, (1+x)^3-1 = 3x + 3x^2 + x^3; form it directly.
        dS = x*(3.0+x*(3.0+x))/(1.0 + (p*q2)**3)
        additive_difference = c1*(dT-dS)/(1.0+dT)
        factored = linear_difference + additive_difference

    # The algebraic form has its own intermediate denominators. The
    # fallback retains the former direct subtraction if they leave their
    # finite positive range, as for unusual extreme direct-call inputs.
    valid = (
        (q1 > 0.0) & np.isfinite(q1) & (q2 > 0.0) & np.isfinite(q2)
        & (x >= 0.0) & np.isfinite(x) & (den1 > 0.0)
        & np.isfinite(den1) & np.isfinite(a1)
        & (m > 0.0) & (n > 0.0) & (p > 0.0)
        & (tilt > 0.0) & np.isfinite(tilt) & (c1 >= 0.0) & np.isfinite(c1)
        & (denominators >= np.finfo(np.float64).tiny) & np.isfinite(denominators)
        & (1.0+dT > 0.0) & np.isfinite(factored)
    )
    difference[squeezed] = np.where(valid, factored, difference[squeezed])
    return difference


def _pair_cosine(
    first,  # magnitude of the first Fourier side
    second,  # magnitude of the second Fourier side
    opposite,  # magnitude of the side opposite the requested angle
):
    """Use triangle closure to recover the angle between two wavevectors.

    Factor c^2-b^2 as (c-b)(c+b) before dividing by the short side a.
    """
    small = np.minimum(first, second)
    large = np.maximum(first, second)
    return (((opposite - large) * (opposite + large)) / small - small) / (
        2.0 * large)


def _gravity(
    first,  # magnitude of the first Fourier side
    second,  # magnitude of the second Fourier side
    opposite,  # magnitude of the side opposite the requested angle
):
    """F2 = 5/7 + mu*(a/b+b/a)/2 + 2*mu^2/7, with mu the pair cosine.

    Near opposite directions use 1+mu from side lengths directly.
    """
    small = np.minimum(first, second)
    large = np.maximum(first, second)
    cosine = _pair_cosine(
        first=small,
        second=large,
        opposite=opposite,
    )
    regular = (5.0 / 7.0 + 0.5 * (cosine * (small / large)
                + (cosine / small) * large) + 2.0 * cosine * cosine / 7.0)
    difference = large - small
    one_plus = 0.5 * ((opposite - difference) / small) * (
        (opposite + difference) / large)
    cancellation = (one_plus * (3.0 + 2.0 * one_plus) / 7.0
                    + 0.5 * cosine * (difference / small)
                    * (difference / large))
    return np.where(
        -0.5 > cosine,
        cancellation,
        regular,
    )


def _tree_sum(
    sides,  # three triangle side lengths
    power,  # matter power on the triangle sides
    power_difference=None,  # optional factored P(k)-P(l) for B6
):
    """Combine opposite large F2 terms with a small power difference.

    The fitted three-halo calculation supplies an independent factored
    squeezed power difference. Otherwise use the provided powers directly,
    preserving the tree-only diagnostic and other callers.
    """
    (
        small,
        first,
        second,
    ) = np.moveaxis(
        sides,
        -1,
        0,
    )
    cosine1 = _pair_cosine(
        first=small,
        second=first,
        opposite=second,
    )
    cosine2 = _pair_cosine(
        first=second,
        second=small,
        opposite=first,
    )
    # The two short-long F2 terms each contribute -1/4 to 5/7.
    # Their opposite large pieces combine into (l-k)(l+k)/(4 s^2)
    # times P(k)-P(l), so form the power difference before applying the
    # large ratio. B6 supplies an analytically factored small difference.
    regular1 = (13.0 / 28.0 + 2.0 * cosine1 * cosine1 / 7.0
                + 0.5 * cosine1 * (small / first))
    regular2 = (13.0 / 28.0 + 2.0 * cosine2 * cosine2 / 7.0
                + 0.5 * cosine2 * (small / second))
    difference = np.zeros_like(small)
    unequal = first != second
    dp = (power[..., 1] - power[..., 2] if power_difference is None
          else power_difference)
    difference[unequal] = (0.25 * ((second[unequal] - first[unequal])
                                   / small[unequal])
                           * (((second[unequal] + first[unequal])
                               / small[unequal]) * dp[unequal]))
    gravity = _gravity(
        first=first,
        second=second,
        opposite=small,
    )
    return 2.0 * (power[..., 0] * (regular1 * power[..., 1]
                                 + regular2 * power[..., 2] + difference)
                  + gravity * power[..., 1] * power[..., 2])


def prepare_reference_bispectrum(
    tables,  # matter power and background tables used for the fit
    axes,  # coordinates of the bispectrum interpolation table
    fit_nz=33,  # redshift sampling of the BiHalofit fit
    table_boost=8,  # refinement of the 1D power, background and fit readers
    source_readers=False,  # True keeps the upstream not-a-knot cubic readers
):
    """Prepare a complete B table and its consistently normalized power.

    This explicit theory operation retains the reference finite-integral
    convention. Shared-variance callers instead pass their snapshot to
    BiHalofitProducer.prepare. The returned table mapping is a new owner;
    the input spectrum is never modified. Projection constructors do no fit.
    """
    if "omega_m_z" not in tables:
        raise ValueError(
            "Theory B requires provider omega_m_z; regenerate the physical "
            "tables with include_bispectrum_background=True.",
        )
    from .variance import ReferenceVariance

    (
        fit,
        multiplier,
        unused,
    ) = ReferenceVariance().prepare(
        tables=tables,
        fit_nz=fit_nz,
        table_boost=table_boost,
        source_readers=source_readers,
    )
    prepared = dict(tables)
    prepared["p_linear0"] = np.asarray(tables["p_linear0"]) * multiplier
    producer = BiHalofitProducer(**axes)
    baseline = producer.prepare(
        tables=prepared,
        fit_nz=fit_nz,
        table_boost=table_boost,
        source_readers=source_readers,
        variance=fit,
    )
    return prepared, baseline


def bispectrum_axes(
    zmax,  # upper redshift of the tabulated calculation
    counts=(
        49,
        193,
        97,
        33,
    ),  # grid-point counts for the bispectrum coordinates
):
    """Return the existing supplied-theory example's uniform sampling axes.

    The domain covers log(k_middle)=-18..12 and log(k_small/k_middle)
    =-24..0, with the remaining triangle coordinate in [0,1]. Counts are
    starting settings, not a survey accuracy claim. Refine them with the
    bispectrum accuracy control and check the actual likelihood or forecast.
    Unit tests may pass smaller explicit counts to exercise ownership only.
    """
    if 4 != len(counts):
        raise ValueError("Bispectrum sampling requires four counts.")
    bounds = (
        (0.0, zmax),
        (-18.0, 12.0),
        (-24.0, 0.0),
        (0.0, 1.0),
    )
    axes = {}
    for (
        name,
        endpoints,
        count,
    ) in zip(
        (
            "z",
            "logk",
            "logu",
            "v",
        ),
        bounds,
        counts,
    ):
        count = _integer(
            value=count,
            name=name + " count",
            minimum=4,
        )
        axes[name] = np.linspace(
            start=endpoints[0],
            stop=endpoints[1],
            num=count,
        )
    axes["boost"] = 1
    return axes


def _resolve_omp_threads(configured):
    """Use an explicit worker count or the first level of OMP_NUM_THREADS."""
    if configured is not None:
        if type(configured) is not int or not 1 <= configured <= 2**31 - 1:
            raise ValueError("omp_threads must be a positive integer.")
        return configured

    setting = os.environ.get("OMP_NUM_THREADS", "").strip()
    if not setting:
        return 1
    levels = [token.strip() for token in setting.split(",")]
    if not all(t.isascii() and t.isdigit() and 1 <= int(t) <= 2**31 - 1 for t in levels):
        raise ValueError("OMP_NUM_THREADS needs positive integer counts.")
    return int(levels[0])


class BiHalofitProducer:
    """Retain output geometry and the latest table for an exact input state.

    Edits to the uniform z/logk/logu/v axes are checked on the next call.
    boost refines the four-dimensional table in C. table_boost refines
    the one-dimensional power, background and fit readers in Python.
    block_size bounds the number of triangles per Python reference block.
    The final four-dimensional ln B table is still an explicitly owned array.
    Changing a physical array or numerical setting rebuilds the result.
    Older returned owners remain usable after a later cosmology is prepared.
    """

    def __init__(
        self,
        z,  # uniform output redshift coordinates
        logk,  # logarithmic wavenumber nodes
        logu,  # logarithmic triangle-ratio nodes
        v,  # second triangle-shape coordinate
        boost=2,  # multiplier on the interpolation-grid resolution
        domain="error",  # "error" raises on out-of-range triangles, "clamp" clips them
        block_size=65536,  # Python reference triangles per block
        use_native_table=False,  # permit the installed OpenMP grid builder
        omp_threads=None,  # native workers, or the first OMP_NUM_THREADS count
    ):
        """Validate the uniform output axes and store the evaluation policy.

        The four axes must be uniformly spaced, with z >= 0, logu <= 0 and
        v in [0, 1] bounding the triangle coordinates. boost, domain and
        block_size are recorded for later prepare() calls; no table is
        built here.
        """
        self.boost = _integer(
            value=boost,
            name="baseline boost",
            minimum=1,
        )
        self.block_size = _integer(
            value=block_size,
            name="triangle block size",
            minimum=1,
        )
        if domain not in ("error", "clamp"):
            raise ValueError("Baseline domain must be error or clamp.")
        self.z, self.logk, self.logu, self.v = self._validated_axes(
            z, logk, logu, v,
        )
        self._checked_axis_objects = (self.z, self.logk, self.logu, self.v)
        self._checked_axes = self._axis_key()
        self.domain = domain
        if not isinstance(use_native_table, (bool, np.bool_)):
            raise ValueError("use_native_table must be a boolean.")
        self.use_native_table = bool(use_native_table)
        # Thread count affects only the assignment of independent k slices.
        # It is deliberately absent from the physical table cache key.
        self.omp_threads = _resolve_omp_threads(omp_threads)
        self._latest_cache = None
        self._geometry = None
        self._power_cells = None

    def _axis_key(self):
        """Include shape and dtype when comparing public grid values."""
        return (self.boost, tuple(
            (x.shape, x.dtype.str, x.tobytes())
            for x in (self.z, self.logk, self.logu, self.v)
        ))

    def _validated_axes(self, z, logk, logu, v):
        """Apply the same grid checks at construction and after an edit."""
        z = _axis(z, "baseline z", uniform=True)
        logk = _axis(logk, "baseline logk", uniform=True)
        logu = _axis(logu, "baseline logu", uniform=True)
        v = _axis(v, "baseline v", uniform=True)
        if 0.0 > z[0] or 0.0 < logu[-1]:
            raise ValueError("Baseline coordinates require z>=0 and logu<=0.")
        if 0.0 > v[0] or 1.0 < v[-1]:
            raise ValueError("Baseline v must lie in [0,1].")
        for name, axis in (("logk", logk), ("logu", logu)):
            endpoints = np.exp(axis[[0, -1]])
            if np.any(~np.isfinite(endpoints)) or np.any(0.0 >= endpoints):
                raise ValueError(f"Invalid positive baseline exp({name}).")
        for axis in (z, logk, logu, v):
            if self.boost * (axis.size - 1) + 1 > np.iinfo(np.int32).max:
                raise ValueError("Dense baseline axis exceeds the C range.")
        return z, logk, logu, v

    def _python_table(self, model):
        """Reference calculation for arbitrary triangles, in bounded blocks."""
        shape = (
            self.z.size,
            self.logk.size,
            self.logu.size,
            self.v.size,
        )
        logarithm = np.empty(shape=shape, dtype=np.float64)
        count = self.logk.size * self.logu.size * self.v.size
        for row, redshift in enumerate(self.z):
            output = logarithm[row].reshape(-1)
            for start in range(
                0,
                count,
                self.block_size,
            ):
                stop = min(start + self.block_size, count)
                offsets = np.arange(
                    start=start,
                    stop=stop,
                    dtype=np.intp,
                )
                # v varies fastest in C order, then u, then the middle side.
                v_index = offsets % self.v.size
                u_index = (offsets // self.v.size) % self.logu.size
                k_index = offsets // (self.v.size * self.logu.size)
                middle = np.exp(self.logk[k_index])
                small = middle * np.exp(self.logu[u_index])
                large = middle + self.v[v_index] * small
                values = model.evaluate(
                    k1=small,
                    k2=middle,
                    k3=large,
                    z=redshift,
                    component=0,
                )
                if np.any(~np.isfinite(values)) or np.any(0.0 >= values):
                    raise ValueError("Full B must be positive to supply ln B.")
                output[start:stop] = np.log(values)
        return logarithm

    def _triangle_grid(self):
        """Reuse the side lengths and logs while the three shape axes match."""
        # Only the three triangle axes affect the legs. A change to the
        # redshift grid alone can reuse the same triangle geometry.
        key = tuple((x.shape, x.dtype.str, x.tobytes())
                    for x in (self.logk, self.logu, self.v))
        previous = self._geometry
        if previous is not None and previous[0] == key:
            return previous[1]

        k = np.exp(self.logk)
        # Shapes below are [nk], [nk,nu] and [nk,nu,nv]. The last
        # coordinate v moves only the long side of the triangle.
        u = np.exp(self.logu)[:, None]
        short = k[:, None] * u[:, 0]
        long = k[:, None, None] + self.v * short[:, :, None]
        if np.any(short <= 0) or not np.isfinite(long).all():
            raise ValueError("BiHalofit triangle sides must be finite and positive.")

        # Divide s/l and (s - (l-k))/l by the middle side k. This gives
        # r1 = u/(1+uv), r2 = u(1-v)/(1+uv), independent of all 193 k rows.
        scale = 1.0 + u*self.v
        r1 = u/scale
        r2 = u*(1.0-self.v)/scale
        sides = tuple((wave, np.log(wave)) for wave in (k, short, long))
        # Separate the shape part of beta in B8 from its redshift fit.
        # These [nu,nv] planes are reused for all k and z.
        grid = (sides, np.log(u), np.log(scale), np.log(r1),
                10.0**(0.007*r2), r2*r2)
        self._geometry = (key, grid)
        return grid

    def _leg_cells(self, sides, linear):
        """Locate the legs once on the dense log k grid.

        Within a cell, log P = log P_left + fraction * delta(log P).
        The two extra cells extend the original end slopes in log k.
        Only the indices and distances survive a change in cosmology.
        """
        previous = self._power_cells
        if (previous is not None and previous[0] is sides
                and np.array_equal(previous[1], linear.x)):
            return previous[2]

        cells = []
        for wave, query in sides:
            # The linear spectrum has a single uniform segment.
            index, fraction = linear.cells(query, 0)
            # For each extension the distance is in ln k, measured from
            # the corresponding endpoint instead of in cell widths.
            for slot, boundary, outside in (
                (linear.x.size - 1, linear.x[-1], query > linear.x[-1]),
                (linear.x.size, linear.x[0], query < linear.x[0]),
            ):
                index[outside] = slot
                fraction[outside] = query[outside] - boundary
            cells.append((wave, index, fraction))
        self._power_cells = (sides, linear.x.copy(), cells)
        return cells

    def _leg_tables(self, sides, linear):
        """Pair each side in h/Mpc with the current P_lin(k,0) in (Mpc/h)^3."""
        if linear.inverse_spacing is None:
            # The comparison reader evaluates the original cubic directly.
            tables = []
            for wave, logwave in sides:
                power = np.exp(linear.read(logwave, endpoint_power=True))
                tables.append(np.stack((wave, power)))
            return tables

        # Each end slope belongs to the original input grid. Computing
        # it from the denser spline would change the extrapolated power.
        # The last two entries extend the high and low ends, respectively.
        origin = np.append(linear.y, linear.y[0])
        slope = np.append(
            np.diff(linear.y), [linear.high_slope, linear.low_slope],
        )
        tables = []
        for wave, index, fraction in self._leg_cells(sides, linear):
            table = np.empty((2, *wave.shape))
            table[0] = wave
            np.multiply(fraction, slope[index], out=table[1])
            table[1] += origin[index]
            np.exp(table[1], out=table[1])
            tables.append(table)
        return tables

    def _native_table(self, model, fill):
        """Prepare the current cosmology's powers and one-halo coefficients."""
        (sides, logu, logscale, logr1,
         beta_factor, r2_squared) = self._triangle_grid()

        middle, small, large = self._leg_tables(sides, model._linear)

        shape = np.empty((7, self.z.size, self.logu.size, self.v.size))
        # Each column spans the output redshifts in BH_* order.
        growth = model._growth.read(coordinates=self.z)
        c = model._coefficients(redshift=self.z)
        coeff = np.column_stack((
            growth*growth, c["radius"], c["b"], c["c"], c["f"], c["g"],
            c["h"], c["m"], c["n"], c["mu"], c["nu"], c["p"], c["e"], c["d"],
        ))
        # A redshift column [nz,1,1] times a triangle plane [nu,nv]
        # gives one fit value per (z,u,v). The first three planes are
        # A, alpha and beta in the one-halo term (B4 and B8).
        amp, alpha, beta = shape[:3]
        amp[:] = 10.0**(c["loga"][:, None, None]
                         - 0.310*np.exp(logr1*c["gamma"][:, None, None]))
        alpha[:] = np.minimum(
            10.0**(c["logalpha"][:, None, None]
                   + c["alpha_shape"][:, None, None]*r2_squared),
            1.0 - 2.0*model.ns/3.0,
        )
        beta[:] = (10.0**c["logbeta"][:, None, None])*beta_factor
        # Pull u and (1+uv) out of q^alpha and q^beta on the two outer
        # legs. Each shape factor now serves every middle wavenumber.
        b = coeff[:, 2, None, None]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            # The short side contributes u, the long side contributes
            # 1+uv. Store each power directly in its destination plane.
            for row, logratio, exponent, weight in (
                (3, logu, alpha, amp), (4, logu, beta, b),
                (5, logscale, alpha, amp), (6, logscale, beta, b),
            ):
                np.multiply(logratio, exponent, out=shape[row])
                np.exp(shape[row], out=shape[row])
                shape[row] *= weight
        # Extreme user grids may exhaust the exponent range when a power
        # is factored. Subnormal values also lose significant digits.
        # Supply the original three planes in either case.
        tiny = np.finfo(np.float64).tiny
        if not (np.isfinite(shape[3:]).all() and np.all(shape[3:] >= tiny)):
            shape = shape[:3]
        return fill(
            middle=middle, small=small, large=large,
            shape=shape, coefficients=coeff, omp_threads=self.omp_threads,
        )

    def prepare(
        self,
        tables,  # matter power and background tables used for the fit
        fit_nz=33,  # redshift sampling of the BiHalofit fit
        table_boost=8,  # refinement of the 1D power, background and fit readers
        source_readers=False,  # True keeps the upstream not-a-knot cubic readers
        variance_nodes=1000,  # number of nodes in the smoothed-variance integral
        slope_nodes=2000,  # number of nodes used to estimate the local spectral slope
        radius_rtol=1.0e-5,  # relative tolerance of the nonlinear-radius solve
        variance=None,  # optional z, rnl, neff and sigma8 arrays at fit nodes
        native_input_hash=True,  # include the full native-table digest in metadata
    ):
        """Return the table for explicit supplied arrays, reusing exact matches.

        tables contains k,p_linear0,z,growth,omega_m_z,ns,sigma8; optional
        omega_m_redshift declares the density-fraction array's own axis.
        No source distribution, IA amplitude or baryon response enters this
        DMO fit. Hashes include every consumed input and every numeric control.
        Returned background_omega_m_z is on tables['z'] for the C factory.
        native_input_hash=False omits only the optional digest of the built
        table; direct reference and export calls retain it by default.
        """
        # An in-place notebook edit can change a grid without changing its
        # array identity. Check all four axes before either builder runs.
        self.boost = _integer(value=self.boost, name="baseline boost", minimum=1)
        axes = (self.z, self.logk, self.logu, self.v)
        # Replacements with the same values must still become owned arrays.
        if (any(x is not y for x, y in zip(axes, self._checked_axis_objects))
                or self._axis_key() != self._checked_axes):
            self.z, self.logk, self.logu, self.v = self._validated_axes(*axes)
            self._checked_axis_objects = (self.z, self.logk, self.logu, self.v)
            self._checked_axes = self._axis_key()

        required = (
            "k",
            "p_linear0",
            "z",
            "growth",
            "omega_m_z",
        )
        arrays = {}
        for name in required:
            if name not in tables:
                raise ValueError(f"Supplied BiHalofit inputs lack {name}.")
            arrays[name] = np.array(
                tables[name],
                dtype=np.float64,
                order="C",
                copy=True,
            )
        arrays["omega_m_redshift"] = np.array(
            tables.get("omega_m_redshift", tables["z"]),
            dtype=np.float64,
            order="C",
            copy=True,
        )
        for name in ("ns", "sigma8"):
            if (name not in tables or not np.isscalar(tables[name])
                    or not np.isfinite(tables[name])):
                raise ValueError(f"BiHalofit needs a finite scalar {name}.")
        settings = _variance_settings(
            fit_nz=fit_nz,
            table_boost=table_boost,
            source_readers=source_readers,
            variance_nodes=variance_nodes,
            slope_nodes=slope_nodes,
            radius_rtol=radius_rtol,
        )
        controls = {
            "ns": float(tables["ns"]),
            "sigma8": float(tables["sigma8"]),
            **settings,
            "baseline_boost": self.boost,
            "domain": self.domain,
            "block_size": self.block_size,
        }
        geometry = {
            "output_z": self.z,
            "output_logk": self.logk,
            "output_logu": self.logu,
            "output_v": self.v,
        }
        all_inputs = dict(arrays)
        all_inputs.update(geometry)
        fit_variance = None
        if variance is not None:
            if set(variance) != {
                "z",
                "rnl",
                "neff",
                "sigma8",
            }:
                raise ValueError(
                    "Shared fit variance requires exactly z/rnl/neff/sigma8.",
                )
            fit_variance = {}
            for name in (
                "z",
                "rnl",
                "neff",
                "sigma8",
            ):
                if name not in variance:
                    raise ValueError(f"Shared fit variance lacks {name}.")
                all_inputs["variance_" + name] = np.array(
                    variance[name],
                    dtype=np.float64,
                    order="C",
                    copy=True,
                )
                fit_variance[name] = all_inputs["variance_" + name]
        controls["variance_source"] = "local" if variance is None else "supplied"
        hashes = input_hashes(arrays=all_inputs, settings=controls)
        if not isinstance(native_input_hash, (bool, np.bool_)):
            raise ValueError("native_input_hash must be a boolean.")
        # A cached result owns mutable arrays and metadata. A later explicit
        # hash request must rebuild from its inputs, not hash a mutated result.
        # Both Cobaya and standalone users load the extension from this
        # package. Only an absent build selects the Python reference.
        # exc.name names the missing module. If it names a dependency
        # inside the extension, re-raise so the build error remains visible.
        fill = None
        if self.use_native_table:
            try:
                native_module = import_module("._native", package=__package__)
            except ModuleNotFoundError as exc:
                if exc.name != __package__ + "._native":
                    raise
            else:
                fill = native_module.bihalofit_fill_baseline_table
        key = (json.dumps(hashes, sort_keys=True), bool(native_input_hash),
               fill is not None)
        latest = self._latest_cache
        if latest is not None and key == latest[0]:
            return latest[1]
        arrays["z"] = _axis(values=arrays["z"], name="background z")
        if self.z[-1] > arrays["z"][-1]:
            raise ValueError("Baseline table extends beyond the background.")
        model = BiHalofit(
            **arrays,
            ns=controls["ns"],
            sigma8=controls["sigma8"],
            **settings,
            variance=fit_variance,
        )
        if fill is None:
            logarithm = self._python_table(model)
        else:
            logarithm = self._native_table(model, fill)
        record = {
            "model": "Takahashi et al. BiHalofit, DMO",
            "table_builder": "native" if fill is not None else "python",
            "reference": "https://arxiv.org/abs/1911.07886",
            "source_url": "https://github.com/git-sunao/fastnc/tree/tatt",
            "fastnc_revision": "7b2336ce37a909bed51f07f32a2a4f096e71b6ce",
            "ported_c_source_sha256": C_SOURCE_SHA256,
            "matter_field": "total",
            "growth_convention": "P_linear(k,0) times D(z)^2",
            "normalization": "legacy sigma8 renormalization; k>=1e-3 h/Mpc",
            "power_normalization": model.power_normalization,
            "omega_m_source": "explicit supplied density-fraction array",
            "input_sha256": hashes,
            "controls": controls,
        }
        if variance is not None:
            record["normalization"] = (
                "supplied power amplitude; no scalar sigma8 rescaling"
            )
            record["variance_source"] = "supplied owned fit arrays"
            record["growth_convention"] = (
                "factorized tree power; fit variances supplied separately"
            )
        # These are the seven arrays/settings already accepted by C. The
        # likelihood checks supplied theory tables before projection; no
        # special Python table class is required from a theory producer.
        native = {
            "z": self.z.copy(),
            "logk": self.logk.copy(),
            "logu": self.logu.copy(),
            "v": self.v.copy(),
            "log_bispectrum": logarithm.ravel(order="C"),
            "boost": self.boost,
            "clamp": int("clamp" == self.domain),
        }
        record["coordinates"] = "z, ln(middle side), ln(short/middle), gap/short"
        record["bispectrum_units"] = "(Mpc/h)^6"
        record["domain"] = self.domain
        record["boost"] = self.boost
        native_arrays = {}
        for name in (
            "z",
            "logk",
            "logu",
            "v",
            "log_bispectrum",
        ):
            native_arrays[name] = native[name]
        native_arrays["background_z"] = model.z.copy()
        native_arrays["background_omega_m_z"] = model.background_omega_m_z.copy()
        if native_input_hash:
            record["native_input_sha256"] = input_hashes(
                arrays=native_arrays,
                settings={"boost": self.boost, "clamp": native["clamp"]},
            )
        result = {
            "native": native,
            "metadata": record,
            "background_z": native_arrays["background_z"],
            "background_omega_m_z": native_arrays["background_omega_m_z"],
        }
        # Publish the key and owner together. NumPy can release Python's GIL
        # during preparation, so two callers may compute independent results.
        # A single tuple assignment cannot associate A's key with B's owner.
        # An exception leaves the last complete valid result reusable.
        self._latest_cache = (key, result)
        return result
