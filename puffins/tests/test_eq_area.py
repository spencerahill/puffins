"""Tests for eq_area module.

Known-value tests reconstruct expected outputs from raw numpy per the repo
test convention.  The equal-area residual tests are the strongest checks:
they verify that each analytical solution (cell edge, equatorial potential
temperature, meridional profile) satisfies the two defining equal-area
constraints (temperature continuity at the cell edge, zero net energy
input over the cell) rather than re-deriving any closed form.

Numerical-solver anchor values (cell edges, inner-edge temperatures) were
pinned from converged solves with residuals below 1e-8, verified 2026-07-15.

Every parameter is passed explicitly: eq_area functions default to
different tau/height/theta_ref values than sibling modules, so relying on
defaults invites silent inconsistencies.
"""

import inspect
import math
import types
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pytest
import scipy.integrate
import scipy.optimize
import xarray as xr

from puffins import constants as pc
from puffins import eq_area
from puffins.eq_area import (
    CellEdgeError,
    _eq_area_cqe_fixed_tt,
    _equal_area_model_bouss,
    _equal_area_model_cqe,
    _lh88_model,
    _lh88_model_fixed_tt,
    _theta_hat_unif_ro_bouss,
    cell_edge_lin_ro_lata0_approx,
    cell_edge_lin_ro_lata0_full,
    cell_edge_mean_ro,
    eq_pot_temp_lin_ro_lata0_small_ang,
    eq_pot_temp_mean_ro,
    equal_area_bouss,
    equal_area_cqe,
    equal_area_cqe_fixed_tt,
    equal_area_lh88,
    equal_area_lh88_fixed_temp_tropo,
    equal_area_unif_ro_bouss,
    equal_area_unif_ro_bouss_eq_ascent,
    heat_flux_mean_ro,
    mom_flux_mean_ro,
    pot_temp_lin_ro_eq_area,
    pot_temp_mean_ro,
    u_sfc_mean_ro,
)
from puffins.grad_bal import pot_temp_avg_unif_ro

# ---------------------------------------------------------------------------
# Explicit test parameters (never rely on module defaults).
# ---------------------------------------------------------------------------

THETA_REF = 330.0
DELTA_H = 1.0 / 3.0
DELTA_V = 1.0 / 8.0
RADIUS = 6.371e6
ROT_RATE = 7.292e-5
HEIGHT = 12.0e3
TAU = 30.0 * 86400.0
DRAG_COEFF = 0.008
C_P = 1003.5

HEAT_KWARGS = dict(
    theta_ref=THETA_REF, radius=RADIUS, height=HEIGHT, delta_h=DELTA_H, tau=TAU
)
MOM_KWARGS = dict(
    radius=RADIUS,
    rot_rate=ROT_RATE,
    height=HEIGHT,
    delta_h=DELTA_H,
    delta_v=DELTA_V,
    tau=TAU,
)
USFC_KWARGS = dict(MOM_KWARGS, drag_coeff=DRAG_COEFF)
# A Python list, typed Any so that mypy accepts passing it where an
# ArrayLike is declared, which is the misuse under test.
BAD_LIST: Any = [0.05, 0.1]

_IGNORE_QUAD_WARNINGS = pytest.mark.filterwarnings(
    "ignore::scipy.integrate.IntegrationWarning"
)
# The root solver's trial iterates can transiently leave |sin(lat)| <= 1
# (or drive a sqrt argument negative in the fixed-tt temperature field),
# emitting "invalid value encountered" RuntimeWarnings that CI promotes to
# errors.  The residual assertions on the final solution are what guarantee
# correctness, so these excursions are expected root-finding noise.
_IGNORE_SOLVER_WANDER = pytest.mark.filterwarnings(
    "ignore:invalid value encountered:RuntimeWarning"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rce_small_angle(
    lat_rad: np.ndarray, delta_h: float, theta_ref: float
) -> np.ndarray:
    """RCE profile, quadratic in latitude (radians): ms/HH80 forcing."""
    return theta_ref * (1 + delta_h / 3 - delta_h * lat_rad**2)


def _rce_lh88_func(
    sinlat_0: float, theta_ref: float, delta_h: float
) -> Callable[[float], float]:
    """RCE profile as a function of sin(lat), LH88 Eq. (1b) form."""

    def _rce(sinlat: float) -> float:
        return theta_ref * (1 + delta_h / 3 - delta_h * (sinlat - sinlat_0) ** 2)

    return _rce


def _edge_lin_ro_full_raw_rad(therm: float, ro_a: float, ro_d: float) -> float:
    """Cell edge (radians) from the linear-Ro quartic, via raw numpy."""
    delro = ro_a - ro_d
    c4 = ro_a**2 / 7 - ro_a * delro / 6 + 4 * delro**2 / 81
    c2 = 2 * ro_a / 5 - 2 * delro / 9
    c0 = -2 * therm / 3
    latd_sq = (-c2 + np.sqrt(c2**2 - 4 * c4 * c0)) / (2 * c4)
    return float(np.sqrt(latd_sq))


def _equal_area_residuals(
    lat_rad: np.ndarray, theta: np.ndarray, delta_h: float, theta_ref: float
) -> tuple[float, float]:
    """Continuity residual (K) at the edge and relative energy-integral residual."""
    diff = theta - _rce_small_angle(lat_rad, delta_h, theta_ref)
    scale = np.abs(diff).max() * lat_rad[-1]
    return float(diff[-1]), float(np.trapezoid(diff, lat_rad) / scale)


def _g_unif_ro_raw(sinlat: float, ro: float) -> float:
    """Shape of the full-angle uniform-Ro field with equatorial ascent.

    (theta_eq - theta) / theta_ref = Ro / (2 Bu) * G(sin(lat)), with
    G = Ro sin^4/cos^2 + 2 (1 - Ro) (-ln(cos^2) - sin^2).  Integrating the
    gradient wind balance with u = Ro u_amc, the Coriolis term f u gives Ro
    times C = 2 (-ln(cos^2) - sin^2), the metric term u^2 tan(lat) / a gives
    Ro^2 times (sin^4/cos^2 - C), and G is their sum divided by Ro.  This
    form shares no code with grad_bal.pot_temp_avg_unif_ro.
    """
    x = sinlat**2
    return float(ro * x**2 / (1 - x) + 2 * (1 - ro) * (-np.log1p(-x) - x))


def _int_g_unif_ro_raw(sinlat: float, ro: float) -> float:
    """Closed-form integral of _g_unif_ro_raw over sin(lat) from 0."""
    s = sinlat
    amc = -(s**3) / 3 - s + np.arctanh(s)
    coriolis = 2 * s - (1 + s) * np.log1p(s) + (1 - s) * np.log1p(-s) - s**3 / 3
    return float(ro * amc + 2 * (1 - ro) * coriolis)


def _edge_unif_ro_full_angle_raw(ro: float, therm: float) -> float:
    """Sine of the full-angle uniform-Ro edge under the HH80 forcing.

    With theta_rce / theta_ref = 1 + delta_h / 3 - delta_h sin^2(lat),
    continuity at the edge s eliminates theta_eq, and the energy integral
    divided by theta_ref Ro / (2 Bu) becomes
    -(4/3) (Bu delta_h / Ro) s^3 + s G(s) - int_0^s G = 0.  At Ro = 1 this
    is Eq. 17 of Held and Hou (1980).
    """

    def _resid(s: float) -> float:
        return float(
            -(4.0 / 3.0) * (therm / ro) * s**3
            + s * _g_unif_ro_raw(s, ro)
            - _int_g_unif_ro_raw(s, ro)
        )

    return float(scipy.optimize.brentq(_resid, 1e-3, 1 - 1e-9, xtol=1e-15, rtol=1e-15))


def _theta_unif_ro_raw(
    sinlat: float,
    sinlat_1: float,
    theta_1: float,
    ro: float,
    burg: float,
    theta_ref: float,
) -> float:
    """Full-angle uniform-Ro field for ascent at sinlat_1 (Hill et al. 2022),
    in sin(latitude) throughout rather than through degrees."""
    cos2 = 1 - sinlat**2
    cos2_a = 1 - sinlat_1**2
    return float(
        theta_1
        - theta_ref
        * ro
        / (2 * burg)
        * (
            (2 - ro) * cos2
            + cos2_a * (2 * (1 - ro) * np.log(cos2_a / cos2) + ro * cos2_a / cos2 - 2)
        )
    )


def _int_theta_unif_ro_raw(
    sinlat: float,
    sinlat_1: float,
    theta_1: float,
    ro: float,
    burg: float,
    theta_ref: float,
) -> float:
    """Closed-form antiderivative of _theta_unif_ro_raw over sin(latitude).

    In cos^2 the field is a sum of cos^2, ln(cos^2) and 1/cos^2 terms,
    whose integrals over s = sin(lat) are s - s^3/3,
    (1 + s) ln(1 + s) - (1 - s) ln(1 - s) - 2 s, and artanh(s).
    """
    s = sinlat
    cos2_a = 1 - sinlat_1**2
    int_log_cos2 = (1 + s) * np.log1p(s) - (1 - s) * np.log1p(-s) - 2 * s
    return float(
        theta_1 * s
        - theta_ref
        * ro
        / (2 * burg)
        * (
            (2 - ro) * (s - s**3 / 3)
            + cos2_a
            * (
                2 * (1 - ro) * (s * np.log(cos2_a) - int_log_cos2)
                + ro * cos2_a * np.arctanh(s)
                - 2 * s
            )
        )
    )


def _int_rce_lh88_raw(
    sinlat: float, sinlat_0: float, theta_ref: float, delta_h: float
) -> float:
    """Closed-form antiderivative of _rce_lh88_func over sin(latitude)."""
    return theta_ref * (
        (1 + delta_h / 3) * sinlat - delta_h * (sinlat - sinlat_0) ** 3 / 3
    )


def _unif_ro_closed_form_resid(
    x: Sequence[float] | np.ndarray, ro: float, burg: float, sinlat_0: float
) -> list[float]:
    """The four full-angle uniform-Ro equal-area residuals for the LH88 RCE
    profile peaking at sinlat_0, from the closed forms above: continuity at
    each poleward edge (K), then each cell's energy integral (K times
    sin(latitude))."""
    s_s, s_1, s_n, theta_1 = x
    rce = _rce_lh88_func(sinlat_0, THETA_REF, DELTA_H)

    def _int_diff(s: float) -> float:
        return _int_theta_unif_ro_raw(
            s, s_1, theta_1, ro, burg, THETA_REF
        ) - _int_rce_lh88_raw(s, sinlat_0, THETA_REF, DELTA_H)

    return [
        _theta_unif_ro_raw(s_s, s_1, theta_1, ro, burg, THETA_REF) - rce(s_s),
        _theta_unif_ro_raw(s_n, s_1, theta_1, ro, burg, THETA_REF) - rce(s_n),
        _int_diff(s_s) - _int_diff(s_1),
        _int_diff(s_n) - _int_diff(s_1),
    ]


def _fake_failed_root(*args: object, **kwargs: object) -> types.SimpleNamespace:
    """Stand-in for scipy.optimize.root reporting non-convergence."""
    x0 = np.asarray(args[1], dtype=float)
    return types.SimpleNamespace(success=False, x=x0, message="mocked non-convergence")


# ---------------------------------------------------------------------------
# Uniform-Ro closed forms
# ---------------------------------------------------------------------------


class TestCellEdgeMeanRo:
    """Tests for cell_edge_mean_ro."""

    def test_known_value(self) -> None:
        """Raw-numpy reconstruction of ms Eq. (13)."""
        ro, therm = 0.5, 0.1
        expected = np.rad2deg(np.sqrt(5 * therm / (3 * ro)))
        np.testing.assert_allclose(cell_edge_mean_ro(ro, therm), expected, rtol=1e-13)

    def test_reduces_to_hh80_at_unit_ro(self) -> None:
        """Ro=1 recovers the Held-Hou 1980 small-angle edge."""
        therm = 0.1
        np.testing.assert_allclose(
            cell_edge_mean_ro(1.0, therm),
            np.rad2deg(np.sqrt(5 * therm / 3)),
            rtol=1e-13,
        )

    def test_inverse_sqrt_ro_scaling(self) -> None:
        """Edge scales as Ro^(-1/2): quartering Ro doubles the edge."""
        therm = 0.1
        np.testing.assert_allclose(
            cell_edge_mean_ro(0.25, therm),
            2 * cell_edge_mean_ro(1.0, therm),
            rtol=1e-13,
        )

    def test_array_burg_delh(self) -> None:
        """An array of thermal Rossby numbers gives an array of edges."""
        ro = 0.5
        therms = np.array([0.02, 0.1, 0.3])
        result = cell_edge_mean_ro(ro, therms)
        assert isinstance(result, np.ndarray)
        np.testing.assert_allclose(
            result, np.rad2deg(np.sqrt(5 * therms / (3 * ro))), rtol=1e-13
        )

    def test_dataarrays_broadcast(self) -> None:
        """DataArrays on separate dimensions broadcast to their outer product."""
        ros = xr.DataArray([1.0, 0.5], dims=["ro"], coords={"ro": [1.0, 0.5]})
        therms = xr.DataArray(
            [0.05, 0.1, 0.2], dims=["therm"], coords={"therm": [0.05, 0.1, 0.2]}
        )
        result = cell_edge_mean_ro(ros, therms)
        assert isinstance(result, xr.DataArray)
        expected = np.rad2deg(
            np.sqrt(5 * therms.values[None, :] / (3 * ros.values[:, None]))
        )
        np.testing.assert_allclose(
            result.transpose("ro", "therm").values, expected, rtol=1e-13
        )
        np.testing.assert_array_equal(result["therm"].values, therms["therm"].values)

    def test_dataarrays_keep_both_coords(self) -> None:
        """Both inputs' coordinates survive the broadcast."""
        ros = xr.DataArray([1.0, 0.5], dims=["ro"], coords={"ro": [1.0, 0.5]})
        therms = xr.DataArray(
            [0.05, 0.1, 0.2], dims=["therm"], coords={"therm": [0.05, 0.1, 0.2]}
        )
        result = cell_edge_mean_ro(ros, therms)
        assert isinstance(result, xr.DataArray)
        np.testing.assert_array_equal(result["ro"].values, ros["ro"].values)
        np.testing.assert_array_equal(result["therm"].values, therms["therm"].values)

    def test_scalar_inputs_return_float(self) -> None:
        """Scalar Rossby numbers still give a 0-d float scalar."""
        result = cell_edge_mean_ro(0.5, 0.1)
        assert isinstance(result, float)
        assert np.ndim(result) == 0

    def test_list_with_numpy_scalar_raises(self) -> None:
        """A list raises, where integer literals would have repeated it."""
        with pytest.raises(TypeError):
            cell_edge_mean_ro(np.float64(0.5), BAD_LIST)

    @pytest.mark.parametrize(
        "ro", [-0.5, np.float64(-0.5), np.array([-0.5, 0.5])], ids=str
    )
    def test_negative_ratio_gives_nan(self, ro: Any) -> None:
        """A negative Rossby number gives NaN with numpy's warning."""
        with pytest.warns(RuntimeWarning, match="invalid value"):
            result = np.atleast_1d(cell_edge_mean_ro(ro, 0.1))
        assert np.isnan(result[0])
        if result.size == 2:
            np.testing.assert_allclose(
                result[1], np.rad2deg(np.sqrt(5 * 0.1 / (3 * 0.5))), rtol=1e-13
            )


class TestEqPotTempMeanRo:
    """Tests for eq_pot_temp_mean_ro."""

    def test_known_value(self) -> None:
        """Raw-numpy reconstruction of ms Eq. (15)."""
        ro, therm = 0.5, 0.1
        expected = THETA_REF * (1 + DELTA_H / 3 - 5 * therm * DELTA_H / (18 * ro))
        np.testing.assert_allclose(
            eq_pot_temp_mean_ro(ro, therm, DELTA_H, theta_ref=THETA_REF),
            expected,
            rtol=1e-13,
        )

    def test_cooler_as_ro_decreases(self) -> None:
        """Equatorial temperature drops monotonically as Ro decreases."""
        therm = 0.1
        ros = np.array([1.0, 0.8, 0.5, 0.27])
        temps = np.array(
            [eq_pot_temp_mean_ro(ro, therm, DELTA_H, theta_ref=THETA_REF) for ro in ros]
        )
        assert np.all(np.diff(temps) < 0)

    def test_dataarrays_broadcast(self) -> None:
        """DataArrays of Ro and burg_delh broadcast to their outer product."""
        ro_vals = np.array([1.0, 0.5])
        therm_vals = np.array([0.05, 0.1, 0.2])
        result = eq_pot_temp_mean_ro(
            xr.DataArray(ro_vals, dims=["ro"]),
            xr.DataArray(therm_vals, dims=["therm"]),
            DELTA_H,
            theta_ref=THETA_REF,
        )
        assert isinstance(result, xr.DataArray)
        expected = THETA_REF * (
            1
            + DELTA_H / 3
            - 5 * therm_vals[None, :] * DELTA_H / (18 * ro_vals[:, None])
        )
        np.testing.assert_allclose(
            result.transpose("ro", "therm").values, expected, rtol=1e-13
        )


class TestUniformRoEqualArea:
    """The uniform-Ro solution satisfies the equal-area constraints."""

    @pytest.mark.parametrize("therm", [0.02, 0.1, 0.3])
    @pytest.mark.parametrize("ro", [1.0, 0.8, 0.5, 0.27])
    def test_continuity_and_energy_constraints(self, ro: float, therm: float) -> None:
        """Profile meets RCE at the edge; net energy over the cell is zero."""
        edge_rad = np.deg2rad(cell_edge_mean_ro(ro, therm))
        lat_rad = np.linspace(0.0, edge_rad, 4001)
        theta = pot_temp_mean_ro(
            np.rad2deg(lat_rad), ro, therm, DELTA_H, theta_ref=THETA_REF
        )
        cont, integ_rel = _equal_area_residuals(
            lat_rad, np.asarray(theta), DELTA_H, THETA_REF
        )
        np.testing.assert_allclose(cont, 0.0, atol=1e-9)
        assert abs(integ_rel) < 1e-6

    def test_profile_known_value(self) -> None:
        """Raw-numpy reconstruction of ms Eqs. (10) + (15)."""
        ro, therm = 0.8, 0.1
        lats = np.array([0.0, 8.0, 15.0])
        theta_eq = THETA_REF * (1 + DELTA_H / 3 - 5 * therm * DELTA_H / (18 * ro))
        expected = theta_eq - (
            THETA_REF * 0.5 * ro * DELTA_H / therm * np.deg2rad(lats) ** 4
        )
        actual = pot_temp_mean_ro(lats, ro, therm, DELTA_H, theta_ref=THETA_REF)
        np.testing.assert_allclose(actual, expected, rtol=1e-13)

    def test_profile_array_ross_num(self) -> None:
        """A DataArray of Rossby numbers broadcasts against latitude."""
        therm = 0.1
        ro_vals = np.array([1.0, 0.5])
        lat_vals = np.array([0.0, 8.0, 15.0])
        actual = pot_temp_mean_ro(
            xr.DataArray(lat_vals, dims=["lat"]),
            xr.DataArray(ro_vals, dims=["ro"]),
            therm,
            DELTA_H,
            theta_ref=THETA_REF,
        )
        assert isinstance(actual, xr.DataArray)
        ro = ro_vals[:, None]
        theta_eq = THETA_REF * (1 + DELTA_H / 3 - 5 * therm * DELTA_H / (18 * ro))
        expected = theta_eq - (
            THETA_REF * 0.5 * ro * DELTA_H / therm * np.deg2rad(lat_vals[None, :]) ** 4
        )
        np.testing.assert_allclose(
            actual.transpose("ro", "lat").values, expected, rtol=1e-13
        )


# ---------------------------------------------------------------------------
# Uniform-Ro flux and surface-wind fields
# ---------------------------------------------------------------------------


class TestHeatFluxMeanRo:
    """Tests for heat_flux_mean_ro."""

    def test_known_value(self) -> None:
        """Raw-numpy reconstruction of ms Eq. (16)."""
        ro, therm = 0.5, 0.1
        lats = np.array([5.0, 12.0, 20.0])
        edge_rad = np.sqrt(5 * therm / (3 * ro))
        x = np.deg2rad(lats) / edge_rad
        prefac = (
            (5 / 18)
            * (5 / 3) ** 0.5
            * RADIUS
            * HEIGHT
            * DELTA_H
            / TAU
            * (therm / ro) ** 1.5
        )
        expected = THETA_REF * prefac * (x - 2 * x**3 + x**5)
        actual = heat_flux_mean_ro(
            lats,
            therm,
            ro,
            theta_ref=THETA_REF,
            radius=RADIUS,
            height=HEIGHT,
            delta_h=DELTA_H,
            tau=TAU,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12)

    def test_vanishes_at_equator_and_edge(self) -> None:
        """Heat flux is zero at the equator and at the cell edge."""
        ro, therm = 0.5, 0.1
        edge = cell_edge_mean_ro(ro, therm)
        vals = heat_flux_mean_ro(
            np.array([0.0, edge]),
            therm,
            ro,
            theta_ref=THETA_REF,
            radius=RADIUS,
            height=HEIGHT,
            delta_h=DELTA_H,
            tau=TAU,
        )
        np.testing.assert_allclose(vals, 0.0, atol=1e-8)

    def test_positive_within_cell(self) -> None:
        """Poleward (positive) heat flux everywhere inside the cell."""
        ro, therm = 0.5, 0.1
        edge = cell_edge_mean_ro(ro, therm)
        lats = np.linspace(0.02, 0.98, 40) * edge
        vals = heat_flux_mean_ro(
            lats,
            therm,
            ro,
            theta_ref=THETA_REF,
            radius=RADIUS,
            height=HEIGHT,
            delta_h=DELTA_H,
            tau=TAU,
        )
        assert np.all(vals > 0)

    def test_increases_as_ro_decreases(self) -> None:
        """At fixed latitude within the cell, smaller Ro gives more flux."""
        therm = 0.1
        ro_hi, ro_lo = 1.0, 0.5
        lats = np.linspace(0.05, 0.9, 20) * cell_edge_mean_ro(ro_hi, therm)
        kwargs = dict(
            theta_ref=THETA_REF,
            radius=RADIUS,
            height=HEIGHT,
            delta_h=DELTA_H,
            tau=TAU,
        )
        flux_hi = heat_flux_mean_ro(lats, therm, ro_hi, **kwargs)
        flux_lo = heat_flux_mean_ro(lats, therm, ro_lo, **kwargs)
        assert np.all(flux_lo > flux_hi)

    def test_zero_outside_cell(self) -> None:
        """Zero poleward of the edge in both hemispheres; odd in latitude."""
        ro, therm = 0.5, 0.1
        edge = float(cell_edge_mean_ro(ro, therm))
        outside = np.array([-2.0, -1.5, 1.5, 2.0]) * edge
        inside = np.array([-0.5, 0.5]) * edge
        out = heat_flux_mean_ro(outside, therm, ro, **HEAT_KWARGS)
        ins = np.asarray(heat_flux_mean_ro(inside, therm, ro, **HEAT_KWARGS))
        np.testing.assert_array_equal(out, 0.0)
        assert ins[1] > 0
        np.testing.assert_allclose(ins[0], -ins[1], rtol=1e-13)

    def test_zero_outside_each_cell_for_array_ro(self) -> None:
        """With an array of Ro, each latitude is masked by its own Ro's edge.

        The edges for Ro = 1 and 0.5 at burg_delh = 0.1 are 23.4 and 33.1
        degrees, so 28 degrees is outside the first cell and inside the
        second, and 40 degrees is outside both.
        """
        therm = 0.1
        ro_vals = np.array([1.0, 0.5])
        lat_vals = np.array([10.0, 28.0, 40.0])
        result = heat_flux_mean_ro(
            xr.DataArray(lat_vals, dims=["lat"]),
            therm,
            xr.DataArray(ro_vals, dims=["ro"]),
            **HEAT_KWARGS,
        )
        assert isinstance(result, xr.DataArray)
        ro = ro_vals[:, None]
        edge_rad = np.sqrt(5 * therm / (3 * ro))
        x = np.deg2rad(lat_vals[None, :]) / edge_rad
        prefac = (
            (5 / 18)
            * (5 / 3) ** 0.5
            * RADIUS
            * HEIGHT
            * DELTA_H
            / TAU
            * (therm / ro) ** 1.5
        )
        expected = np.where(
            np.abs(x) <= 1, THETA_REF * prefac * (x - 2 * x**3 + x**5), 0.0
        )
        assert np.count_nonzero(expected) == 3
        np.testing.assert_allclose(
            result.transpose("ro", "lat").values, expected, rtol=1e-12, atol=0.0
        )

    def test_scalar_inputs_return_float(self) -> None:
        """Scalar latitude and Rossby numbers give a 0-d float scalar."""
        result = heat_flux_mean_ro(10.0, 0.1, 0.5, **HEAT_KWARGS)
        assert isinstance(result, float)
        assert np.ndim(result) == 0

    def test_array_burg_delh(self) -> None:
        """A DataArray of thermal Rossby numbers broadcasts against latitude."""
        ro = 0.5
        therm_vals = np.array([0.05, 0.1, 0.2])
        lat_vals = np.array([5.0, 12.0])
        therms = xr.DataArray(therm_vals, dims=["therm"])
        lats = xr.DataArray(lat_vals, dims=["lat"], coords={"lat": lat_vals})
        result = heat_flux_mean_ro(lats, therms, ro, **HEAT_KWARGS)
        assert isinstance(result, xr.DataArray)
        np.testing.assert_array_equal(result["lat"].values, lat_vals)
        therm = therm_vals[:, None]
        x = np.deg2rad(lat_vals[None, :]) / np.sqrt(5 * therm / (3 * ro))
        prefac = (
            (5 / 18)
            * (5 / 3) ** 0.5
            * RADIUS
            * HEIGHT
            * DELTA_H
            / TAU
            * (therm / ro) ** 1.5
        )
        expected = THETA_REF * prefac * (x - 2 * x**3 + x**5)
        np.testing.assert_allclose(
            result.transpose("therm", "lat").values, expected, rtol=1e-12
        )

    def test_numpy_positional_broadcast(self) -> None:
        """Plain arrays broadcast by position: column j is the scalar-Ro field."""
        therm = 0.1
        lat_vals = np.array([5.0, 12.0, 20.0])
        ro_vals = np.array([1.0, 0.5])
        result = np.asarray(
            heat_flux_mean_ro(lat_vals[:, None], therm, ro_vals[None, :], **HEAT_KWARGS)
        )
        assert result.shape == (3, 2)
        for j, ro in enumerate(ro_vals):
            np.testing.assert_allclose(
                result[:, j],
                heat_flux_mean_ro(lat_vals, therm, float(ro), **HEAT_KWARGS),
                rtol=1e-13,
            )

    def test_array_ross_num(self) -> None:
        """A DataArray of Rossby numbers broadcasts against the latitudes."""
        therm = 0.1
        ro_vals = np.array([1.0, 0.5])
        lat_vals = np.array([5.0, 12.0, 20.0])
        ros = xr.DataArray(ro_vals, dims=["ro"])
        lats = xr.DataArray(lat_vals, dims=["lat"])
        result = heat_flux_mean_ro(
            lats,
            therm,
            ros,
            theta_ref=THETA_REF,
            radius=RADIUS,
            height=HEIGHT,
            delta_h=DELTA_H,
            tau=TAU,
        )
        assert isinstance(result, xr.DataArray)
        ro = ro_vals[:, None]
        x = np.deg2rad(lat_vals[None, :]) / np.sqrt(5 * therm / (3 * ro))
        prefac = (
            (5 / 18)
            * (5 / 3) ** 0.5
            * RADIUS
            * HEIGHT
            * DELTA_H
            / TAU
            * (therm / ro) ** 1.5
        )
        expected = THETA_REF * prefac * (x - 2 * x**3 + x**5)
        np.testing.assert_allclose(
            result.transpose("ro", "lat").values, expected, rtol=1e-12
        )


class TestMomFluxMeanRo:
    """Tests for mom_flux_mean_ro."""

    def test_known_value(self) -> None:
        """Raw-numpy reconstruction of the expanded ms Eq. (17)."""
        ro, therm = 0.5, 0.1
        lats = np.array([5.0, 12.0, 20.0])
        latrad = np.deg2rad(lats)
        prefac = ROT_RATE * RADIUS**2 * HEIGHT * DELTA_H / (6 * TAU * DELTA_V)
        expected = (
            prefac
            * latrad**3
            * (5 * therm / 3 - ro * latrad**2 * (2 - 3 * ro * latrad**2 / (5 * therm)))
        )
        actual = mom_flux_mean_ro(
            lats,
            therm,
            ro,
            radius=RADIUS,
            rot_rate=ROT_RATE,
            height=HEIGHT,
            delta_h=DELTA_H,
            delta_v=DELTA_V,
            tau=TAU,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12)

    def test_consistent_with_heat_flux(self) -> None:
        """ms Eq. (17): mom flux = Ro*Omega*a*lat^2/Delta_v * heat flux/theta0.

        This is the self-similarity identity relating the two fluxes, so it
        cross-checks the two implementations against each other through an
        independent algebraic route.
        """
        ro, therm = 0.5, 0.1
        lats = np.linspace(0.5, 0.95, 7) * cell_edge_mean_ro(ro, therm)
        heat = heat_flux_mean_ro(
            lats,
            therm,
            ro,
            theta_ref=THETA_REF,
            radius=RADIUS,
            height=HEIGHT,
            delta_h=DELTA_H,
            tau=TAU,
        )
        mom = mom_flux_mean_ro(
            lats,
            therm,
            ro,
            radius=RADIUS,
            rot_rate=ROT_RATE,
            height=HEIGHT,
            delta_h=DELTA_H,
            delta_v=DELTA_V,
            tau=TAU,
        )
        identity = (
            ro * ROT_RATE * RADIUS * np.deg2rad(lats) ** 2 / DELTA_V * heat / THETA_REF
        )
        np.testing.assert_allclose(mom, identity, rtol=1e-12)

    def test_increases_as_ro_decreases(self) -> None:
        """At fixed latitude within the cell, smaller Ro gives more momentum flux.

        The counterintuitive prediction discussed in the fixed-Ro manuscript:
        d(flux)/d(Ro) = -2*prefac*lat^5*(1 - (lat/edge)^2) < 0 inside the cell.
        """
        therm = 0.1
        ro_hi, ro_lo = 1.0, 0.5
        lats = np.linspace(0.05, 0.9, 20) * cell_edge_mean_ro(ro_hi, therm)
        kwargs = dict(
            radius=RADIUS,
            rot_rate=ROT_RATE,
            height=HEIGHT,
            delta_h=DELTA_H,
            delta_v=DELTA_V,
            tau=TAU,
        )
        flux_hi = mom_flux_mean_ro(lats, therm, ro_hi, **kwargs)
        flux_lo = mom_flux_mean_ro(lats, therm, ro_lo, **kwargs)
        assert np.all(flux_lo > flux_hi)

    def test_zero_outside_cell(self) -> None:
        """Zero poleward of the edge in both hemispheres; odd in latitude."""
        ro, therm = 0.5, 0.1
        edge = float(cell_edge_mean_ro(ro, therm))
        outside = np.array([-2.0, -1.5, 1.5, 2.0]) * edge
        inside = np.array([-0.5, 0.5]) * edge
        out = mom_flux_mean_ro(outside, therm, ro, **MOM_KWARGS)
        ins = np.asarray(mom_flux_mean_ro(inside, therm, ro, **MOM_KWARGS))
        np.testing.assert_array_equal(out, 0.0)
        assert ins[1] > 0
        np.testing.assert_allclose(ins[0], -ins[1], rtol=1e-13)

    def test_consistent_with_heat_flux_beyond_edge(self) -> None:
        """The ms Eq. (17) identity holds across and beyond the cell edge,
        where both fluxes are zero, in both hemispheres."""
        ro, therm = 0.5, 0.1
        x = np.array([-1.5, -1.2, -0.9, -0.6, -0.3, 0.3, 0.6, 0.9, 1.2, 1.5])
        lats = x * float(cell_edge_mean_ro(ro, therm))
        heat = heat_flux_mean_ro(lats, therm, ro, **HEAT_KWARGS)
        mom = np.asarray(mom_flux_mean_ro(lats, therm, ro, **MOM_KWARGS))
        identity = (
            ro * ROT_RATE * RADIUS * np.deg2rad(lats) ** 2 / DELTA_V * heat / THETA_REF
        )
        assert np.count_nonzero(mom) == 6
        np.testing.assert_allclose(mom, identity, rtol=1e-12, atol=0.0)

    def test_dataarray_ross_num(self) -> None:
        """A DataArray of Rossby numbers broadcasts against latitude."""
        therm = 0.1
        ro_vals = np.array([1.0, 0.5])
        lat_vals = np.array([5.0, 12.0, 20.0])
        result = mom_flux_mean_ro(
            xr.DataArray(lat_vals, dims=["lat"]),
            therm,
            xr.DataArray(ro_vals, dims=["ro"]),
            **MOM_KWARGS,
        )
        assert isinstance(result, xr.DataArray)
        ro = ro_vals[:, None]
        latrad = np.deg2rad(lat_vals[None, :])
        prefac = ROT_RATE * RADIUS**2 * HEIGHT * DELTA_H / (6 * TAU * DELTA_V)
        expected = (
            prefac
            * latrad**3
            * (5 * therm / 3 - ro * latrad**2 * (2 - 3 * ro * latrad**2 / (5 * therm)))
        )
        np.testing.assert_allclose(
            result.transpose("ro", "lat").values, expected, rtol=1e-12
        )


class TestUSfcMeanRo:
    """Tests for u_sfc_mean_ro."""

    def test_known_value(self) -> None:
        """Raw-numpy reconstruction of ms Eq. (18)."""
        ro, therm = 0.5, 0.1
        lats = np.array([5.0, 12.0, 20.0])
        edge = np.rad2deg(np.sqrt(5 * therm / (3 * ro)))
        x = lats / edge
        prefac = (
            -25
            * ROT_RATE
            * RADIUS
            * HEIGHT
            * DELTA_H
            / (18 * DRAG_COEFF * TAU * DELTA_V)
        )
        expected = (
            prefac * (therm / ro) ** 2 * (x**2 - (10 / 3) * x**4 + (7 / 3) * x**6)
        )
        actual = u_sfc_mean_ro(
            lats,
            therm,
            ro,
            radius=RADIUS,
            rot_rate=ROT_RATE,
            height=HEIGHT,
            delta_h=DELTA_H,
            delta_v=DELTA_V,
            tau=TAU,
            drag_coeff=DRAG_COEFF,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-12)

    def test_easterly_westerly_transition(self) -> None:
        """Easterlies for lat < sqrt(3/7)*edge, westerlies poleward to the edge.

        The bracket factors as x^2*(1 - x^2)*(1 - 7x^2/3), giving interior
        zeros at x = sqrt(3/7) and x = 1.
        """
        ro, therm = 0.5, 0.1
        edge = cell_edge_mean_ro(ro, therm)
        x_zero = np.sqrt(3 / 7)
        kwargs = dict(
            radius=RADIUS,
            rot_rate=ROT_RATE,
            height=HEIGHT,
            delta_h=DELTA_H,
            delta_v=DELTA_V,
            tau=TAU,
            drag_coeff=DRAG_COEFF,
        )
        easterly = u_sfc_mean_ro(
            np.linspace(0.05, 0.95, 20) * x_zero * edge, therm, ro, **kwargs
        )
        westerly = u_sfc_mean_ro(
            np.linspace(1.05 * x_zero, 0.98, 20) * edge, therm, ro, **kwargs
        )
        at_zero = u_sfc_mean_ro(np.array([x_zero * edge]), therm, ro, **kwargs)
        typical = np.abs(easterly).max()
        assert np.all(easterly < 0)
        assert np.all(westerly > 0)
        np.testing.assert_allclose(at_zero, 0.0, atol=1e-10 * typical)

    def test_zero_outside_cell(self) -> None:
        """Zero poleward of the edge in both hemispheres; even in latitude."""
        ro, therm = 0.5, 0.1
        edge = float(cell_edge_mean_ro(ro, therm))
        outside = np.array([-2.0, -1.5, 1.5, 2.0]) * edge
        inside = np.array([-0.5, 0.5]) * edge
        out = u_sfc_mean_ro(outside, therm, ro, **USFC_KWARGS)
        ins = np.asarray(u_sfc_mean_ro(inside, therm, ro, **USFC_KWARGS))
        np.testing.assert_array_equal(out, 0.0)
        assert ins[1] < 0
        np.testing.assert_allclose(ins[0], ins[1], rtol=1e-13)

    def test_scalar_inputs_return_float(self) -> None:
        """Scalar latitude and Rossby numbers give a 0-d float scalar."""
        result = u_sfc_mean_ro(10.0, 0.1, 0.5, **USFC_KWARGS)
        assert isinstance(result, float)
        assert np.ndim(result) == 0

    def test_array_ross_num(self) -> None:
        """A DataArray of Rossby numbers broadcasts against latitude."""
        therm = 0.1
        ro_vals = np.array([1.0, 0.5])
        lat_vals = np.array([5.0, 12.0, 20.0])
        ros = xr.DataArray(ro_vals, dims=["ro"])
        lats = xr.DataArray(lat_vals, dims=["lat"], coords={"lat": lat_vals})
        result = u_sfc_mean_ro(lats, therm, ros, **USFC_KWARGS)
        assert isinstance(result, xr.DataArray)
        np.testing.assert_array_equal(result["lat"].values, lat_vals)
        ro = ro_vals[:, None]
        x = lat_vals[None, :] / np.rad2deg(np.sqrt(5 * therm / (3 * ro)))
        prefac = (
            -25
            * ROT_RATE
            * RADIUS
            * HEIGHT
            * DELTA_H
            / (18 * DRAG_COEFF * TAU * DELTA_V)
        )
        expected = (
            prefac * (therm / ro) ** 2 * (x**2 - (10 / 3) * x**4 + (7 / 3) * x**6)
        )
        np.testing.assert_allclose(
            result.transpose("ro", "lat").values, expected, rtol=1e-12
        )

    def test_numpy_positional_broadcast(self) -> None:
        """Plain arrays broadcast by position: column j is the scalar-Ro field."""
        therm = 0.1
        lat_vals = np.array([5.0, 12.0, 20.0])
        ro_vals = np.array([1.0, 0.5])
        result = np.asarray(
            u_sfc_mean_ro(lat_vals[:, None], therm, ro_vals[None, :], **USFC_KWARGS)
        )
        assert result.shape == (3, 2)
        for j, ro in enumerate(ro_vals):
            np.testing.assert_allclose(
                result[:, j],
                u_sfc_mean_ro(lat_vals, therm, float(ro), **USFC_KWARGS),
                rtol=1e-13,
            )

    def test_array_burg_delh(self) -> None:
        """A DataArray of thermal Rossby numbers broadcasts against latitude."""
        ro = 0.5
        therm_vals = np.array([0.05, 0.1, 0.2])
        lat_vals = np.array([5.0, 12.0])
        therms = xr.DataArray(therm_vals, dims=["therm"])
        lats = xr.DataArray(lat_vals, dims=["lat"])
        result = u_sfc_mean_ro(
            lats,
            therms,
            ro,
            radius=RADIUS,
            rot_rate=ROT_RATE,
            height=HEIGHT,
            delta_h=DELTA_H,
            delta_v=DELTA_V,
            tau=TAU,
            drag_coeff=DRAG_COEFF,
        )
        assert isinstance(result, xr.DataArray)
        therm = therm_vals[:, None]
        x = lat_vals[None, :] / np.rad2deg(np.sqrt(5 * therm / (3 * ro)))
        prefac = (
            -25
            * ROT_RATE
            * RADIUS
            * HEIGHT
            * DELTA_H
            / (18 * DRAG_COEFF * TAU * DELTA_V)
        )
        expected = (
            prefac * (therm / ro) ** 2 * (x**2 - (10 / 3) * x**4 + (7 / 3) * x**6)
        )
        np.testing.assert_allclose(
            result.transpose("therm", "lat").values, expected, rtol=1e-12
        )


# ---------------------------------------------------------------------------
# Linear-Ro closed forms
# ---------------------------------------------------------------------------


class TestCellEdgeLinRo:
    """Tests for cell_edge_lin_ro_lata0_full and _approx."""

    def test_full_known_value(self) -> None:
        """Raw-numpy quadratic-formula reconstruction of ms Eq. (7)."""
        therm, ro_a, ro_d = 0.1, 0.7, 0.3
        expected = np.rad2deg(_edge_lin_ro_full_raw_rad(therm, ro_a, ro_d))
        np.testing.assert_allclose(
            cell_edge_lin_ro_lata0_full(therm, ro_a, ro_d),
            expected,
            rtol=1e-12,
        )

    def test_approx_known_value(self) -> None:
        """Raw-numpy reconstruction of ms Eq. (8)."""
        therm, ro_a, ro_d = 0.1, 0.7, 0.3
        expected = np.rad2deg(np.sqrt(15 * therm / (4 * ro_a + 5 * ro_d)))
        np.testing.assert_allclose(
            cell_edge_lin_ro_lata0_approx(therm, ro_a, ro_d),
            expected,
            rtol=1e-12,
        )

    def test_approx_array_inputs(self) -> None:
        """Arrays of the thermal or the descent Rossby number give arrays of edges."""
        therms = np.array([0.02, 0.1, 0.3])
        ro_ds = np.array([0.0, 0.3, 0.6])
        ro_a = 0.7
        np.testing.assert_allclose(
            cell_edge_lin_ro_lata0_approx(therms, ro_a, 0.3),
            np.rad2deg(np.sqrt(15 * therms / (4 * ro_a + 5 * 0.3))),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            cell_edge_lin_ro_lata0_approx(0.1, ro_a, ro_ds),
            np.rad2deg(np.sqrt(15 * 0.1 / (4 * ro_a + 5 * ro_ds))),
            rtol=1e-12,
        )

    def test_approx_array_ross_ascent(self) -> None:
        """An array of ascent Rossby numbers gives an array of edges."""
        ro_as = np.array([0.4, 0.7, 1.0])
        np.testing.assert_allclose(
            cell_edge_lin_ro_lata0_approx(0.1, ro_as, 0.3),
            np.rad2deg(np.sqrt(15 * 0.1 / (4 * ro_as + 5 * 0.3))),
            rtol=1e-12,
        )

    def test_approx_dataarrays_broadcast(self) -> None:
        """DataArrays of Ro_a and Ro_d broadcast to their outer product."""
        ro_a_vals = np.array([0.4, 0.7, 1.0])
        ro_d_vals = np.array([0.0, 0.3])
        ro_as = xr.DataArray(ro_a_vals, dims=["ro_a"], coords={"ro_a": ro_a_vals})
        ro_ds = xr.DataArray(ro_d_vals, dims=["ro_d"], coords={"ro_d": ro_d_vals})
        result = cell_edge_lin_ro_lata0_approx(0.1, ro_as, ro_ds)
        assert isinstance(result, xr.DataArray)
        expected = np.rad2deg(
            np.sqrt(15 * 0.1 / (4 * ro_a_vals[:, None] + 5 * ro_d_vals[None, :]))
        )
        np.testing.assert_allclose(
            result.transpose("ro_a", "ro_d").values, expected, rtol=1e-12
        )
        np.testing.assert_array_equal(result["ro_a"].values, ro_a_vals)

    def test_approx_scalar_inputs_return_float(self) -> None:
        """Scalar Rossby numbers still give a 0-d float scalar."""
        result = cell_edge_lin_ro_lata0_approx(0.1, 0.7, 0.3)
        assert isinstance(result, float)
        assert np.ndim(result) == 0

    def test_approx_list_with_numpy_scalar_raises(self) -> None:
        """A list raises, where integer literals would have repeated it."""
        with pytest.raises(TypeError):
            cell_edge_lin_ro_lata0_approx(BAD_LIST, np.float64(0.7), 0.3)

    def test_approx_negative_gives_nan(self) -> None:
        """A negative thermal Rossby number gives NaN with numpy's warning."""
        with pytest.warns(RuntimeWarning, match="invalid value"):
            result = cell_edge_lin_ro_lata0_approx(-0.1, 0.7, 0.3)
        assert np.isnan(result)

    def test_approx_reduces_to_uniform_when_flat(self) -> None:
        """delta_Ro = 0 recovers the uniform-Ro edge exactly."""
        therm, ro = 0.1, 0.5
        np.testing.assert_allclose(
            cell_edge_lin_ro_lata0_approx(therm, ro, ro),
            cell_edge_mean_ro(ro, therm),
            rtol=1e-13,
        )

    def test_full_close_to_uniform_when_flat(self) -> None:
        """delta_Ro = 0 full solution is near (but poleward-truncated from)
        the uniform-Ro edge, which drops the quartic term."""
        therm, ro = 0.02, 0.5
        full = cell_edge_lin_ro_lata0_full(therm, ro, ro)
        unif = cell_edge_mean_ro(ro, therm)
        assert full < unif
        np.testing.assert_allclose(full, unif, rtol=0.02)

    def test_full_equatorward_of_approx(self) -> None:
        """Retaining the (positive-coefficient) quartic term pulls the edge
        equatorward, by under 1 degree for manuscript-typical parameters."""
        for therm, ro_a, ro_d in [(0.02, 1.0, 0.0), (0.1, 1.0, 0.0), (0.1, 0.7, 0.3)]:
            full = cell_edge_lin_ro_lata0_full(therm, ro_a, ro_d)
            approx = cell_edge_lin_ro_lata0_approx(therm, ro_a, ro_d)
            assert full < approx
            assert approx - full < 1.0

    def test_edge_moves_poleward_with_delta_ro(self) -> None:
        """At fixed Ro_a, increasing delta_Ro moves the edge poleward."""
        therm, ro_a = 0.1, 1.0
        edges_full = [
            cell_edge_lin_ro_lata0_full(therm, ro_a, ro_a - delro)
            for delro in (0.0, 0.3, 0.6, 1.0)
        ]
        edges_approx = [
            float(cell_edge_lin_ro_lata0_approx(therm, ro_a, ro_a - delro))
            for delro in (0.0, 0.3, 0.6, 1.0)
        ]
        assert np.all(np.diff(edges_full) > 0)
        assert np.all(np.diff(edges_approx) > 0)

    def test_full_returns_real_scalar(self) -> None:
        """The full solution is a real (not complex) scalar."""
        edge = cell_edge_lin_ro_lata0_full(0.1, 0.7, 0.3)
        assert np.isrealobj(edge)

    def test_zero_burg_delh_gives_zero_edge(self) -> None:
        """No thermal forcing means no cell."""
        np.testing.assert_allclose(
            cell_edge_lin_ro_lata0_full(0.0, 0.7, 0.3), 0.0, atol=1e-13
        )

    def test_full_raises_when_no_root(self) -> None:
        """Ro_a = Ro_d = 0 with nonzero forcing leaves the cell-edge
        polynomial with no non-negative real root."""
        with pytest.raises(ValueError, match="non-negative real root"):
            cell_edge_lin_ro_lata0_full(0.1, 0.0, 0.0)


class TestEqPotTempLinRo:
    """Tests for eq_pot_temp_lin_ro_lata0_small_ang."""

    def test_known_value_via_edge_continuity(self) -> None:
        """Independent reconstruction: RCE at the (raw-numpy) edge plus the
        gradient-balance drop from ms Eq. (6) evaluated at the edge."""
        therm, ro_a, ro_d = 0.1, 1.0, 0.5
        delro = ro_a - ro_d
        burg = therm / DELTA_H
        latd = _edge_lin_ro_full_raw_rad(therm, ro_a, ro_d)
        latd2 = latd**2
        bracket = (
            ro_a / 2
            - 4 * delro / 15
            + ro_a**2 * latd2 / 6
            - 4 * ro_a * delro * latd2 / 21
            + delro**2 * latd2 / 18
        )
        rce_at_edge = THETA_REF * (1 + DELTA_H / 3 - DELTA_H * latd2)
        expected = rce_at_edge + THETA_REF * latd2**2 / burg * bracket
        actual = eq_pot_temp_lin_ro_lata0_small_ang(
            therm, ro_a, ro_d, DELTA_H, theta_ref=THETA_REF
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-13)


class TestLinRoEqualArea:
    """The linear-Ro solution satisfies the equal-area constraints.

    This exercises the full chain: quartic cell edge (ms Eq. 7),
    edge-continuity equatorial temperature, and the Eq. (6) profile,
    all of which must use the same Burger number burg_delh/delta_h.
    """

    @pytest.mark.parametrize("therm", [0.02, 0.1])
    @pytest.mark.parametrize(
        "ro_a,ro_d", [(1.0, 0.0), (0.7, 0.3), (0.5, 0.5), (1.0, 0.5)]
    )
    def test_continuity_and_energy_constraints(
        self, ro_a: float, ro_d: float, therm: float
    ) -> None:
        """Profile meets RCE at the edge; net energy over the cell is zero."""
        edge_rad = np.deg2rad(cell_edge_lin_ro_lata0_full(therm, ro_a, ro_d))
        lat_rad = np.linspace(0.0, edge_rad, 4001)
        theta = pot_temp_lin_ro_eq_area(
            np.rad2deg(lat_rad),
            therm,
            ro_a,
            ro_d,
            delta_h=DELTA_H,
            theta_ref=THETA_REF,
        )
        cont, integ_rel = _equal_area_residuals(
            lat_rad, np.asarray(theta), DELTA_H, THETA_REF
        )
        np.testing.assert_allclose(cont, 0.0, atol=1e-9)
        assert abs(integ_rel) < 1e-6


# ---------------------------------------------------------------------------
# Numerical equal-area solvers
# ---------------------------------------------------------------------------


@_IGNORE_QUAD_WARNINGS
@_IGNORE_SOLVER_WANDER
class TestEqualAreaLh88:
    """Tests for equal_area_lh88."""

    def test_equinoctial_symmetric(self) -> None:
        """Equatorial forcing gives a mirror-symmetric two-cell solution
        whose edges match the HH80 small-angle prediction."""
        therm = 0.02
        guess_edge = np.sin(np.sqrt(5 * therm / 3))
        init = [-guess_edge, 0.0, guess_edge, THETA_REF * (1 + DELTA_H / 3)]
        sol = equal_area_lh88(init, 0.0, THETA_REF, DELTA_H, therm)
        resid = _lh88_model(sol, 0.0, THETA_REF, DELTA_H, therm)
        np.testing.assert_allclose(np.abs(resid).max(), 0.0, atol=1e-6)
        np.testing.assert_allclose(sol[0], -sol[2], atol=1e-9)
        np.testing.assert_allclose(sol[1], 0.0, atol=1e-6)
        edge_deg = np.rad2deg(np.arcsin(sol[2]))
        hh80 = np.rad2deg(np.sqrt(5 * therm / 3))
        np.testing.assert_allclose(edge_deg, hh80, rtol=0.02)

    def test_solstitial_asymmetric(self) -> None:
        """Off-equatorial forcing: the cells' shared edge lies well poleward
        of the forcing maximum (LH88's nonlinear amplification), and the
        winter cell is far wider than the summer cell."""
        therm = 0.1
        sinlat_0 = np.sin(np.deg2rad(6.0))
        init = [-0.5, 0.25, 0.55, THETA_REF * (1 + DELTA_H / 3)]
        sol = equal_area_lh88(init, sinlat_0, THETA_REF, DELTA_H, therm)
        resid = _lh88_model(sol, sinlat_0, THETA_REF, DELTA_H, therm)
        np.testing.assert_allclose(np.abs(resid).max(), 0.0, atol=1e-6)
        assert sol[1] > sinlat_0
        winter_width = abs(sol[0] - sol[1])
        summer_width = abs(sol[2] - sol[1])
        assert winter_width > 2 * summer_width
        # Anchor from a converged solve (residuals ~1e-9), 2026-07-15.
        np.testing.assert_allclose(np.rad2deg(np.arcsin(sol[1])), 19.63, atol=0.2)


@_IGNORE_QUAD_WARNINGS
@_IGNORE_SOLVER_WANDER
class TestEqualAreaBouss:
    """Tests for equal_area_bouss."""

    def test_matches_lh88_solver(self) -> None:
        """With the LH88 RCE profile it reproduces equal_area_lh88."""
        therm = 0.02
        sinlat_0 = 0.0
        guess_edge = np.sin(np.sqrt(5 * therm / 3))
        init = [-guess_edge, 0.0, guess_edge, THETA_REF * (1 + DELTA_H / 3)]
        sol_lh88 = equal_area_lh88(init, sinlat_0, THETA_REF, DELTA_H, therm)
        sol_bouss = equal_area_bouss(
            init,
            THETA_REF,
            DELTA_H / therm,
            _rce_lh88_func(sinlat_0, THETA_REF, DELTA_H),
        )
        np.testing.assert_allclose(sol_bouss, sol_lh88, atol=1e-7)

    @pytest.mark.parametrize("ro", [1.0, 0.5])
    def test_ro_scaled_matches_small_angle_analytics(self, ro: float) -> None:
        """Scaling del_h_over_ro by Ro solves the fixed-Ro equal-area model;
        at small burg_delh it must agree with the small-angle closed forms for
        the cell edge and equatorial temperature."""
        therm = 0.005
        edge_analytic = float(cell_edge_mean_ro(ro, therm))
        theta_eq_analytic = eq_pot_temp_mean_ro(ro, therm, DELTA_H, theta_ref=THETA_REF)
        guess_edge = np.sin(np.deg2rad(edge_analytic))
        init = [-guess_edge, 0.0, guess_edge, THETA_REF * (1 + DELTA_H / 3)]
        sol = equal_area_bouss(
            init,
            THETA_REF,
            ro * DELTA_H / therm,
            _rce_lh88_func(0.0, THETA_REF, DELTA_H),
        )
        resid = _equal_area_model_bouss(
            sol,
            THETA_REF,
            ro * DELTA_H / therm,
            _rce_lh88_func(0.0, THETA_REF, DELTA_H),
        )
        np.testing.assert_allclose(np.abs(resid).max(), 0.0, atol=1e-6)
        edge_num = np.rad2deg(np.arcsin(sol[2]))
        np.testing.assert_allclose(edge_num, edge_analytic, rtol=0.02)
        np.testing.assert_allclose(sol[3], theta_eq_analytic, atol=0.01)


class TestEqualAreaUnifRoBoussEqAscent:
    """Tests for equal_area_unif_ro_bouss_eq_ascent.

    Over the nine closed-form cases below, the solver agreed with the
    closed-form edge equation to 1.4e-12 relative in sin(edge) and to
    2.1e-11 K in theta_eq (measured 2026-11-07), hence the tolerances.
    """

    @pytest.mark.parametrize("ro", [1.0, 0.6, 0.27])
    @pytest.mark.parametrize("therm", [0.02, 0.05, 0.15])
    def test_matches_closed_form_edge_equation(self, ro: float, therm: float) -> None:
        """Edge and equatorial temperature match the closed-form edge
        equation under the HH80 full-angle forcing."""
        burg = therm / DELTA_H
        rce = _rce_lh88_func(0.0, THETA_REF, DELTA_H)
        sinlat_edge, theta_eq = equal_area_unif_ro_bouss_eq_ascent(
            ro, burg, rce, theta_ref=THETA_REF
        )
        sinlat_expected = _edge_unif_ro_full_angle_raw(ro, therm)
        theta_eq_expected = THETA_REF * (
            1
            + DELTA_H / 3
            - DELTA_H * sinlat_expected**2
            + ro / (2 * burg) * _g_unif_ro_raw(sinlat_expected, ro)
        )
        np.testing.assert_allclose(sinlat_edge, sinlat_expected, rtol=1e-10)
        np.testing.assert_allclose(theta_eq, theta_eq_expected, rtol=0, atol=1e-9)

    @pytest.mark.parametrize("therm", [0.02, 0.15])
    def test_unit_ro_matches_hh80_eq17(self, therm: float) -> None:
        """At Ro = 1 the edge solves Eq. 17 of Held and Hou (1980)."""

        def _eq17(s: float) -> float:
            return float(
                (1 / 3) * (4 * therm - 1) * s**3
                - s**5 / (1 - s**2)
                - s
                + 0.5 * np.log((1 + s) / (1 - s))
            )

        expected = scipy.optimize.brentq(_eq17, 1e-3, 0.999, xtol=1e-15, rtol=1e-15)
        sinlat_edge = equal_area_unif_ro_bouss_eq_ascent(
            1.0,
            therm / DELTA_H,
            _rce_lh88_func(0.0, THETA_REF, DELTA_H),
            theta_ref=THETA_REF,
        )[0]
        np.testing.assert_allclose(sinlat_edge, expected, rtol=1e-10)

    @pytest.mark.parametrize("ro", [1.0, 0.5])
    def test_approaches_small_angle_closed_forms(self, ro: float) -> None:
        """As the cell narrows, the edge and equatorial temperature approach
        cell_edge_mean_ro and eq_pot_temp_mean_ro, with the relative edge
        departure falling like the edge latitude squared: a fourfold drop in
        burg_delh cuts it by four (measured 3.98 to 4.00, 2026-11-07)."""
        rce = _rce_lh88_func(0.0, THETA_REF, DELTA_H)
        rel = []
        for therm in (1e-3, 2.5e-4):
            sinlat_edge, theta_eq = equal_area_unif_ro_bouss_eq_ascent(
                ro, therm / DELTA_H, rce, theta_ref=THETA_REF
            )
            edge_small = float(cell_edge_mean_ro(ro, therm))
            rel.append(np.rad2deg(np.arcsin(sinlat_edge)) / edge_small - 1)
            depression = THETA_REF * 5 * therm * DELTA_H / (18 * ro)
            theta_eq_small = eq_pot_temp_mean_ro(
                ro, therm, DELTA_H, theta_ref=THETA_REF
            )
            assert abs(theta_eq - theta_eq_small) < 2e-3 * depression
        assert rel[0] < 0 and rel[1] < 0
        assert abs(rel[1]) < 3e-4
        np.testing.assert_allclose(rel[0] / rel[1], 4.0, rtol=0.01)

    def test_full_angle_field_differs_from_scaled_amc(self) -> None:
        """At Ro < 1 the edge differs from that of the AMC field scaled by
        Ro (equal_area_bouss with del_h_over_ro times Ro), which omits the
        Ro**2 scaling of the metric term; at Ro = 1 the two coincide."""
        therm = 0.15
        rce = _rce_lh88_func(0.0, THETA_REF, DELTA_H)
        for ro, expect_equal in ((1.0, True), (0.27, False)):
            sinlat_exact, theta_eq_exact = equal_area_unif_ro_bouss_eq_ascent(
                ro, therm / DELTA_H, rce, theta_ref=THETA_REF
            )
            guess = [-sinlat_exact, 0.0, sinlat_exact, theta_eq_exact]
            sinlat_scaled = equal_area_bouss(
                guess, THETA_REF, ro * DELTA_H / therm, rce
            )[2]
            if expect_equal:
                np.testing.assert_allclose(sinlat_scaled, sinlat_exact, rtol=1e-8)
            else:
                # Scaled AMC: 43.25 degrees; exact: 46.08 (2026-11-07).
                assert np.rad2deg(np.arcsin(sinlat_exact)) - np.rad2deg(
                    np.arcsin(sinlat_scaled)
                ) == pytest.approx(2.83, abs=0.01)

    def test_sinlat_bounds_bracket_the_edge(self) -> None:
        """Bounds that bracket the edge give the same solution; bounds that
        exclude it raise."""
        burg = 0.05 / DELTA_H
        rce = _rce_lh88_func(0.0, THETA_REF, DELTA_H)
        default = equal_area_unif_ro_bouss_eq_ascent(
            0.6, burg, rce, theta_ref=THETA_REF
        )
        narrow = equal_area_unif_ro_bouss_eq_ascent(
            0.6,
            burg,
            rce,
            theta_ref=THETA_REF,
            sinlat_bounds=(0.9 * default[0], 1.1 * default[0]),
        )
        np.testing.assert_allclose(narrow, default, rtol=1e-11)
        with pytest.raises(ValueError, match="does not change sign"):
            equal_area_unif_ro_bouss_eq_ascent(
                0.6,
                burg,
                rce,
                theta_ref=THETA_REF,
                sinlat_bounds=(1.1 * default[0], 0.999),
            )

    @pytest.mark.parametrize(("ro", "therm"), [(0.3, 100.0), (0.05, 2.0)])
    def test_finds_edges_within_three_degrees_of_the_pole(
        self, ro: float, therm: float
    ) -> None:
        """With the default sinlat_bounds the edge is found poleward of
        sin(lat) = 0.999, about 87.4 degrees, here at 88.5 and 88.05
        degrees, and matches the closed-form edge equation."""
        sinlat_edge = equal_area_unif_ro_bouss_eq_ascent(
            ro,
            therm / DELTA_H,
            _rce_lh88_func(0.0, THETA_REF, DELTA_H),
            theta_ref=THETA_REF,
        )[0]
        assert sinlat_edge > 0.999
        np.testing.assert_allclose(
            sinlat_edge, _edge_unif_ro_full_angle_raw(ro, therm), rtol=1e-10
        )

    @_IGNORE_QUAD_WARNINGS
    def test_nan_rce_raises(self) -> None:
        """A NaN energy integral fails the bracket check itself."""
        with pytest.raises(ValueError, match="does not change sign"):
            equal_area_unif_ro_bouss_eq_ascent(
                0.5, 0.05 / DELTA_H, lambda sinlat: np.nan, theta_ref=THETA_REF
            )

    @pytest.mark.parametrize(
        ("case", "amp", "raises"),
        [
            ("peak at 6 S", None, True),
            ("continuity only", 1e-2, True),
            ("energy only", 1e-2, True),
            ("continuity only", 1e-4, False),
        ],
    )
    def test_asymmetric_rce(self, case: str, amp: float | None, raises: bool) -> None:
        """Forcing not symmetric about the equator raises when the mirrored
        southern cell misses either of its two equations by more than 1e-3
        K, and passes below that.  Each bump of amplitude amp (K) is applied
        south of the equator only, so the northern solution is unchanged.
        The continuity-only bump, amp x (2 + 3 x) with x = sin(lat) /
        sin(edge), equals amp at the mirrored edge and integrates to zero
        over the southern cell; the energy-only bump, amp (x**2 - 1),
        vanishes at that edge and averages -2 amp / 3 over the cell."""
        ro, burg = 0.5, 0.05 / DELTA_H
        rce_sym = _rce_lh88_func(0.0, THETA_REF, DELTA_H)
        edge = equal_area_unif_ro_bouss_eq_ascent(
            ro, burg, rce_sym, theta_ref=THETA_REF
        )[0]

        def _rce_bumped(sinlat: float) -> float:
            x = sinlat / edge
            bump = 0.0
            if sinlat < 0 and amp is not None:
                bump = amp * (
                    x * (2 + 3 * x) if case == "continuity only" else x**2 - 1
                )
            return rce_sym(sinlat) + bump

        rce = (
            _rce_lh88_func(-np.sin(np.deg2rad(6.0)), THETA_REF, DELTA_H)
            if case == "peak at 6 S"
            else _rce_bumped
        )
        if raises:
            with pytest.raises(ValueError, match="not symmetric"):
                equal_area_unif_ro_bouss_eq_ascent(ro, burg, rce, theta_ref=THETA_REF)
        else:
            np.testing.assert_allclose(
                equal_area_unif_ro_bouss_eq_ascent(ro, burg, rce, theta_ref=THETA_REF)[
                    0
                ],
                edge,
                rtol=1e-12,
            )

    def test_raises_for_rce_increasing_poleward(self) -> None:
        """A forcing warmer at the poles than at the equator has no cell."""

        def _rce_inverted(sinlat: float) -> float:
            return THETA_REF * (1 + DELTA_H * sinlat**2)

        with pytest.raises(ValueError, match="no cell edge"):
            equal_area_unif_ro_bouss_eq_ascent(
                0.5, 0.05 / DELTA_H, _rce_inverted, theta_ref=THETA_REF
            )


@_IGNORE_QUAD_WARNINGS
@_IGNORE_SOLVER_WANDER
class TestEqualAreaUnifRoBouss:
    """Tests for equal_area_unif_ro_bouss."""

    def test_symmetric_forcing_matches_eq_ascent(self) -> None:
        """Equatorial forcing gives mirror-image cells sharing the equator
        as their inner edge, matching the equatorial-ascent solver.

        The general solver stops at scipy's default relative step, 1.5e-8,
        so the tolerances allow for it: from guesses near this one the
        agreement measured up to 6.2e-8 (2026-11-30).  Here a 1% error in
        burg_num moves the edges by 1.7e-3 in sin(latitude) and theta_eq
        by 0.025 K."""
        ro, burg = 0.5, 0.05 / DELTA_H
        rce = _rce_lh88_func(0.0, THETA_REF, DELTA_H)
        sinlat_edge, theta_eq = equal_area_unif_ro_bouss_eq_ascent(
            ro, burg, rce, theta_ref=THETA_REF
        )
        init = [-0.9 * sinlat_edge, 0.02, 1.1 * sinlat_edge, theta_eq + 1.0]
        sol = equal_area_unif_ro_bouss(init, ro, burg, rce, theta_ref=THETA_REF)
        np.testing.assert_allclose(
            sol[:3], [-sinlat_edge, 0.0, sinlat_edge], rtol=0, atol=1e-7
        )
        np.testing.assert_allclose(sol[3], theta_eq, rtol=0, atol=1e-6)

    def test_southern_ascent_mirrors_northern(self) -> None:
        """Forcing peaking at 6 S gives the mirror image of the solution for
        forcing peaking at 6 N, with ascent south of the equator."""
        ro, burg = 0.8, 0.1 / DELTA_H
        sinlat_0 = np.sin(np.deg2rad(6.0))
        init = [-0.5, 0.25, 0.55, THETA_REF * (1 + DELTA_H / 3)]
        rce_n = _rce_lh88_func(sinlat_0, THETA_REF, DELTA_H)
        rce_s = _rce_lh88_func(-sinlat_0, THETA_REF, DELTA_H)
        amc = equal_area_bouss(init, THETA_REF, 1 / burg, rce_n)
        sol_n = equal_area_unif_ro_bouss(amc, ro, burg, rce_n, theta_ref=THETA_REF)
        guess_s = [-amc[2], -amc[1], -amc[0], amc[3]]
        sol_s = equal_area_unif_ro_bouss(guess_s, ro, burg, rce_s, theta_ref=THETA_REF)
        assert sol_s[1] < 0
        np.testing.assert_allclose(
            sol_s, [-sol_n[2], -sol_n[1], -sol_n[0], sol_n[3]], rtol=0, atol=1e-7
        )

    def test_unit_ro_matches_equal_area_bouss_off_equator(self) -> None:
        """At Ro = 1 it reproduces the AMC solver for off-equatorial forcing."""
        burg = 0.1 / DELTA_H
        rce = _rce_lh88_func(np.sin(np.deg2rad(6.0)), THETA_REF, DELTA_H)
        init = [-0.5, 0.25, 0.55, THETA_REF * (1 + DELTA_H / 3)]
        sol_amc = equal_area_bouss(init, THETA_REF, 1 / burg, rce)
        sol = equal_area_unif_ro_bouss(init, 1.0, burg, rce, theta_ref=THETA_REF)
        np.testing.assert_allclose(sol, sol_amc, rtol=0, atol=1e-9)

    def test_off_equator_matches_closed_form_system(self) -> None:
        """At Ro = 0.8 and forcing peaking at 6 degrees, the solution is the
        root of the four equal-area equations written in closed form, with
        the field and both energy integrals built in raw numpy and solved
        by Levenberg-Marquardt, and it lies poleward of the AMC solution at
        every edge.  The two roots agreed to 5.7e-10 in sin(latitude) and
        2.0e-9 K (2026-11-30)."""
        ro, burg = 0.8, 0.1 / DELTA_H
        sinlat_0 = np.sin(np.deg2rad(6.0))
        rce = _rce_lh88_func(sinlat_0, THETA_REF, DELTA_H)
        init = [-0.5, 0.25, 0.55, THETA_REF * (1 + DELTA_H / 3)]
        sol_amc = equal_area_bouss(init, THETA_REF, 1 / burg, rce)
        sol = equal_area_unif_ro_bouss(sol_amc, ro, burg, rce, theta_ref=THETA_REF)
        ref = scipy.optimize.root(
            _unif_ro_closed_form_resid,
            sol_amc,
            args=(ro, burg, sinlat_0),
            method="lm",
            options={"xtol": 1e-15},
        )
        assert np.abs(ref.fun).max() < 1e-10
        np.testing.assert_allclose(sol, ref.x, rtol=0, atol=1e-6)
        assert sol[0] < sol_amc[0]
        assert sol[1] > sol_amc[1]
        assert sol[2] > sol_amc[2]

    def test_stepping_ro_down_reaches_low_ro(self) -> None:
        """Lowering Ro from the AMC root in steps of 0.05, each guess
        extrapolated linearly from the two previous roots, as the docstring
        advises, reaches Ro = 0.3 for forcing peaking at 6 degrees, and the
        root there solves the closed-form equations.  Its residuals were at
        most 1.6e-9 K for continuity and 4.3e-10 K for the area-weighted
        means (2026-11-30)."""
        burg = 0.1 / DELTA_H
        sinlat_0 = np.sin(np.deg2rad(6.0))
        rce = _rce_lh88_func(sinlat_0, THETA_REF, DELTA_H)
        init = [-0.5, 0.25, 0.55, THETA_REF * (1 + DELTA_H / 3)]
        roots = [(1.0, equal_area_bouss(init, THETA_REF, 1 / burg, rce))]
        for ro in np.round(np.arange(0.95, 0.29, -0.05), 2):
            guess = roots[-1][1]
            if len(roots) > 1:
                (ro_1, x_1), (ro_2, x_2) = roots[-2:]
                guess = x_2 + (x_2 - x_1) * (ro - ro_2) / (ro_2 - ro_1)
            roots.append(
                (
                    ro,
                    equal_area_unif_ro_bouss(guess, ro, burg, rce, theta_ref=THETA_REF),
                )
            )
        ro, sol = roots[-1]
        assert ro == 0.3
        resid = _unif_ro_closed_form_resid(sol, ro, burg, sinlat_0)
        widths = np.abs(sol[[0, 2]] - sol[1])
        assert np.abs(resid[:2]).max() < 1e-6
        assert (np.abs(resid[2:]) / widths).max() < 1e-6


class TestThetaHatUnifRoBouss:
    """The full-angle uniform-Ro field the general solver uses, computed
    from sin(latitude)."""

    @pytest.mark.parametrize("ro", [1.0, 0.5, 0.2])
    @pytest.mark.parametrize("lat_1", [0.0, 15.0, -20.0])
    def test_matches_grad_bal_field(self, ro: float, lat_1: float) -> None:
        """It equals grad_bal.pot_temp_avg_unif_ro, which computes the same
        field through degrees, at latitudes from 80 S to 80 N."""
        lats = np.array([-80.0, -45.0, -10.0, 5.0, 30.0, 60.0, 80.0])
        burg = 0.3
        expected = pot_temp_avg_unif_ro(
            lats, lat_1, 300.0, ro, theta_ref=THETA_REF, burg_num=burg
        )
        actual = [
            _theta_hat_unif_ro_bouss(
                np.sin(np.deg2rad(lat)),
                np.sin(np.deg2rad(lat_1)),
                300.0,
                THETA_REF,
                ro,
                burg,
            )
            for lat in lats
        ]
        np.testing.assert_allclose(actual, expected, rtol=1e-12)

    @pytest.mark.parametrize("sinlat", [1.05, -1.05, 1.5])
    def test_finite_past_the_poles(self, sinlat: float) -> None:
        """Beyond a pole, where a trial step of the root solver can land,
        the field stays finite."""
        assert np.isfinite(
            _theta_hat_unif_ro_bouss(sinlat, 0.2, 300.0, THETA_REF, 0.6, 0.3)
        )


@_IGNORE_QUAD_WARNINGS
@_IGNORE_SOLVER_WANDER
class TestEqualAreaCqe:
    """Tests for equal_area_cqe."""

    def test_equinoctial_symmetric(self) -> None:
        """Equatorial forcing gives a converged, mirror-symmetric solution."""
        theta_b_ref = 345.0
        delta_h_b = 1.0 / 6.0
        vert_diff = 100.0
        rce_b = _rce_lh88_func(0.0, theta_b_ref, delta_h_b)
        guess_edge = np.sin(np.deg2rad(20.0))
        init = [-guess_edge, 0.0, guess_edge, theta_b_ref * (1 + delta_h_b / 3)]
        sol = equal_area_cqe(init, vert_diff, C_P, RADIUS, ROT_RATE, rce_b)
        resid = _equal_area_model_cqe(sol, vert_diff, C_P, RADIUS, ROT_RATE, rce_b)
        np.testing.assert_allclose(np.abs(resid).max(), 0.0, atol=1e-6)
        np.testing.assert_allclose(sol[0], -sol[2], atol=1e-8)
        np.testing.assert_allclose(sol[1], 0.0, atol=1e-8)
        # Anchor from a converged solve (residuals ~2e-9), 2026-07-15.
        np.testing.assert_allclose(np.rad2deg(np.arcsin(sol[2])), 19.31, atol=0.1)


@_IGNORE_QUAD_WARNINGS
@_IGNORE_SOLVER_WANDER
class TestEqualAreaLh88FixedTempTropo:
    """Tests for equal_area_lh88_fixed_temp_tropo."""

    def test_equinoctial_symmetric_nontrivial(self) -> None:
        """Converges to the nontrivial symmetric solution from a reasonable
        initial guess (poor guesses can land on the degenerate zero-width
        fixed point, which also satisfies the constraints)."""
        theta_ref, delta_h = 290.0, 1.0 / 6.0
        guess_edge = np.sin(np.deg2rad(20.0))
        init = [-guess_edge, 0.0, guess_edge, 302.0]
        sol = equal_area_lh88_fixed_temp_tropo(
            init,
            0.0,
            theta_ref=theta_ref,
            delta_h=delta_h,
            gamma=1.0,
            dtheta_dts=1.0,
            temp_tropo=200.0,
            rot_rate=ROT_RATE,
            radius=RADIUS,
            c_p=C_P,
        )
        resid = _lh88_model_fixed_tt(
            sol,
            0.0,
            theta_ref,
            delta_h,
            1.0,
            1.0,
            200.0,
            ROT_RATE,
            RADIUS,
            C_P,
        )
        np.testing.assert_allclose(np.abs(resid).max(), 0.0, atol=1e-6)
        np.testing.assert_allclose(sol[0], -sol[2], atol=1e-8)
        edge_deg = np.rad2deg(np.arcsin(sol[2]))
        assert edge_deg > 5.0
        # Anchors from a converged solve (residuals ~1e-9), 2026-07-15.
        np.testing.assert_allclose(edge_deg, 19.92, atol=0.1)
        np.testing.assert_allclose(sol[3], 305.12, atol=0.1)


@_IGNORE_QUAD_WARNINGS
@_IGNORE_SOLVER_WANDER
class TestEqualAreaCqeFixedTt:
    """Tests for equal_area_cqe_fixed_tt."""

    def test_equinoctial_converges_symmetric(self) -> None:
        """Converges to a symmetric, non-degenerate solution with small
        residuals (regression test for the numpy>=2.0 float() failure on
        1-element DataArrays inside the energy integrand)."""
        theta_b_ref = 345.0
        delta_h_b = 1.0 / 6.0
        rce_b = _rce_lh88_func(0.0, theta_b_ref, delta_h_b)
        theta_guesses = np.linspace(260.0, 420.0, 33)
        # A theta_1 guess at the RCE equatorial value lands on the
        # degenerate zero-width fixed point; start slightly below it.
        guess_edge = np.sin(np.deg2rad(25.0))
        init = [-guess_edge, 0.0, guess_edge, 362.0]
        sol = equal_area_cqe_fixed_tt(
            init,
            rce_b,
            theta_guesses,
            temp_tropo=200.0,
            rel_hum=0.7,
            pressure=1.0e5,
            c_p=C_P,
            radius=RADIUS,
            rot_rate=ROT_RATE,
        )
        resid = _eq_area_cqe_fixed_tt(
            sol,
            rce_b,
            theta_guesses,
            200.0,
            0.7,
            1.0e5,
            C_P,
            RADIUS,
            ROT_RATE,
        )
        np.testing.assert_allclose(
            np.abs(np.asarray(resid, dtype=float)).max(), 0.0, atol=1e-6
        )
        np.testing.assert_allclose(sol[0], -sol[2], atol=1e-6)
        edge_deg = np.rad2deg(np.arcsin(sol[2]))
        assert edge_deg > 5.0
        # Anchors from a converged solve (residuals ~6e-10), 2026-07-15.
        np.testing.assert_allclose(edge_deg, 23.79, atol=0.1)
        np.testing.assert_allclose(sol[3], 362.50, atol=0.1)


class TestSolverConvergenceChecks:
    """All equal-area solvers raise on scipy non-convergence."""

    @pytest.mark.parametrize(
        "caller",
        [
            pytest.param(
                lambda: equal_area_lh88(
                    [-0.3, 0.0, 0.3, 360.0], 0.0, THETA_REF, DELTA_H, 0.02
                ),
                id="lh88",
            ),
            pytest.param(
                lambda: equal_area_bouss(
                    [-0.3, 0.0, 0.3, 360.0],
                    THETA_REF,
                    DELTA_H / 0.02,
                    _rce_lh88_func(0.0, THETA_REF, DELTA_H),
                ),
                id="bouss",
            ),
            pytest.param(
                lambda: equal_area_unif_ro_bouss(
                    [-0.3, 0.0, 0.3, 360.0],
                    0.5,
                    0.02 / DELTA_H,
                    _rce_lh88_func(0.0, THETA_REF, DELTA_H),
                    theta_ref=THETA_REF,
                ),
                id="unif-ro-bouss",
            ),
            pytest.param(
                lambda: equal_area_cqe(
                    [-0.3, 0.0, 0.3, 360.0],
                    100.0,
                    C_P,
                    RADIUS,
                    ROT_RATE,
                    _rce_lh88_func(0.0, 345.0, 1.0 / 6.0),
                ),
                id="cqe",
            ),
            pytest.param(
                lambda: equal_area_lh88_fixed_temp_tropo(
                    [-0.3, 0.0, 0.3, 302.0],
                    0.0,
                    theta_ref=290.0,
                    delta_h=1.0 / 6.0,
                    gamma=1.0,
                    dtheta_dts=1.0,
                    temp_tropo=200.0,
                    rot_rate=ROT_RATE,
                    radius=RADIUS,
                    c_p=C_P,
                ),
                id="lh88-fixed-tt",
            ),
            pytest.param(
                lambda: equal_area_cqe_fixed_tt(
                    [-0.3, 0.0, 0.3, 364.0],
                    _rce_lh88_func(0.0, 345.0, 1.0 / 6.0),
                    np.linspace(250.0, 420.0, 10),
                    temp_tropo=200.0,
                    rel_hum=0.7,
                    pressure=1.0e5,
                    c_p=C_P,
                    radius=RADIUS,
                    rot_rate=ROT_RATE,
                ),
                id="cqe-fixed-tt",
            ),
        ],
    )
    def test_raises_runtime_error(
        self,
        caller: Callable[[], np.ndarray],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A failed scipy root solve raises instead of returning garbage."""
        monkeypatch.setattr(scipy.optimize, "root", _fake_failed_root)
        with pytest.raises(RuntimeError, match="mocked non-convergence"):
            caller()

    @_IGNORE_QUAD_WARNINGS
    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    def test_fixed_tt_bad_guess_raises(self) -> None:
        """A guess that drives the AMC temperature field complex (NaN
        residuals) must raise rather than silently return the guess."""
        init = [-np.sin(np.deg2rad(40.0)), 0.0, np.sin(np.deg2rad(40.0)), 295.0]
        with pytest.raises(RuntimeError):
            equal_area_lh88_fixed_temp_tropo(
                init,
                0.0,
                theta_ref=290.0,
                delta_h=1.0 / 6.0,
                gamma=1.0,
                dtheta_dts=1.0,
                temp_tropo=200.0,
                rot_rate=ROT_RATE,
                radius=RADIUS,
                c_p=C_P,
            )


# ---------------------------------------------------------------------------
# Checks on the root of a solve that scipy reports converged (#120)
# ---------------------------------------------------------------------------

# A two-cell root, edges at 30 S, 5 N and 25 N, and a guess near it.
GOOD_ROOT = [*np.sin(np.deg2rad([-30.0, 5.0, 25.0])), 300.0]
GOOD_GUESS = [-0.5, 0.1, 0.4, 300.0]

# Earth parameters of issue #120.
ISSUE_THETA_REF = 290.0
ISSUE_DELTA_H = 1.0 / 6.0
ISSUE_BURG_DELH = (
    pc.GRAV_EARTH * 10e3 * ISSUE_DELTA_H / (pc.ROT_RATE_EARTH * pc.RAD_EARTH) ** 2
)
ISSUE_THETA_1 = ISSUE_THETA_REF * (1 + ISSUE_DELTA_H / 3)
SINLAT_6 = float(np.sin(np.deg2rad(6.0)))

# The six solvers from GOOD_GUESS, taking the two tolerance keywords.
_SOLVER_CALLS = [
    pytest.param(
        lambda **kw: equal_area_lh88(GOOD_GUESS, 0.0, THETA_REF, DELTA_H, 0.02, **kw),
        id="lh88",
    ),
    pytest.param(
        lambda **kw: equal_area_bouss(
            GOOD_GUESS,
            THETA_REF,
            DELTA_H / 0.02,
            _rce_lh88_func(0.0, THETA_REF, DELTA_H),
            **kw,
        ),
        id="bouss",
    ),
    pytest.param(
        lambda **kw: equal_area_unif_ro_bouss(
            GOOD_GUESS,
            0.5,
            0.02 / DELTA_H,
            _rce_lh88_func(0.0, THETA_REF, DELTA_H),
            theta_ref=THETA_REF,
            **kw,
        ),
        id="unif-ro-bouss",
    ),
    pytest.param(
        lambda **kw: equal_area_cqe(
            GOOD_GUESS,
            100.0,
            C_P,
            RADIUS,
            ROT_RATE,
            _rce_lh88_func(0.0, 345.0, 1.0 / 6.0),
            **kw,
        ),
        id="cqe",
    ),
    pytest.param(
        lambda **kw: equal_area_lh88_fixed_temp_tropo(
            GOOD_GUESS,
            0.0,
            theta_ref=290.0,
            delta_h=1.0 / 6.0,
            gamma=1.0,
            dtheta_dts=1.0,
            temp_tropo=200.0,
            rot_rate=ROT_RATE,
            radius=RADIUS,
            c_p=C_P,
            **kw,
        ),
        id="lh88-fixed-tt",
    ),
    pytest.param(
        lambda **kw: equal_area_cqe_fixed_tt(
            GOOD_GUESS,
            _rce_lh88_func(0.0, 345.0, 1.0 / 6.0),
            np.linspace(250.0, 420.0, 10),
            temp_tropo=200.0,
            rel_hum=0.7,
            pressure=1.0e5,
            c_p=C_P,
            radius=RADIUS,
            rot_rate=ROT_RATE,
            **kw,
        ),
        id="cqe-fixed-tt",
    ),
]


def _fake_converged_root(
    x: Sequence[float] | np.ndarray,
    fun: Sequence[float] | np.ndarray,
    resolved: Sequence[float] | np.ndarray | None = None,
    resolved_fun: Sequence[float] | np.ndarray | None = None,
    calls: list[tuple[np.ndarray, dict[str, object]]] | None = None,
) -> Callable[..., types.SimpleNamespace]:
    """Stand-in for scipy.optimize.root reporting success.

    The first call returns root ``x`` with residuals ``fun``; any later
    call, the re-solve of a narrow cell, returns ``resolved`` (default
    ``x``) with ``resolved_fun`` (default ``fun``).  Each call's starting
    point and keyword arguments are appended to ``calls``.
    """
    seen: list[tuple[np.ndarray, dict[str, object]]] = [] if calls is None else calls

    def _root(*args: object, **kwargs: object) -> types.SimpleNamespace:
        later = bool(seen)
        seen.append((np.array(args[1], dtype=float), kwargs))
        root, res = (x, fun)
        if later:
            root = x if resolved is None else resolved
            res = fun if resolved_fun is None else resolved_fun
        return types.SimpleNamespace(
            success=True,
            x=np.array(root, dtype=float),
            fun=np.array(res, dtype=float),
            message="mocked success",
        )

    return _root


def _root_at(lat_deg: Sequence[float], temp: float = 300.0) -> list[float]:
    """Root vector with edges at the given latitudes (degrees)."""
    return [*np.sin(np.deg2rad(lat_deg)), temp]


class TestRootChecks:
    """The checks on a root that scipy reports converged, through
    equal_area_lh88 with scipy.optimize.root mocked, so that each check
    sees exactly the root and residuals given."""

    @staticmethod
    def _solve(
        monkeypatch: pytest.MonkeyPatch,
        x: Sequence[float] | np.ndarray,
        fun: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0, 0.0),
        guess: Sequence[float] | np.ndarray = GOOD_GUESS,
        resolved: Sequence[float] | np.ndarray | None = None,
        resolved_fun: Sequence[float] | np.ndarray | None = None,
        calls: list[tuple[np.ndarray, dict[str, object]]] | None = None,
        **kwargs: float,
    ) -> np.ndarray:
        monkeypatch.setattr(
            scipy.optimize,
            "root",
            _fake_converged_root(x, fun, resolved, resolved_fun, calls),
        )
        return equal_area_lh88(guess, 0.0, THETA_REF, DELTA_H, 0.02, **kwargs)

    def test_two_cell_root_returned_unchanged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A root with both cells wider than min_cell_width is not re-solved."""
        calls: list[tuple[np.ndarray, dict[str, object]]] = []
        sol = self._solve(monkeypatch, GOOD_ROOT, calls=calls)
        np.testing.assert_array_equal(sol, GOOD_ROOT)
        assert len(calls) == 1

    def test_continuity_residual_exactly_at_tol_accepted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """resid_tol is the largest accepted residual."""
        sol = self._solve(monkeypatch, GOOD_ROOT, [1e-3, 0.0, 0.0, 0.0])
        np.testing.assert_array_equal(sol, GOOD_ROOT)

    def test_edge_error_is_a_runtime_error(self) -> None:
        assert issubclass(CellEdgeError, RuntimeError)

    @pytest.mark.parametrize("index", [0, 1])
    def test_continuity_residual_against_tol_in_kelvin(
        self, monkeypatch: pytest.MonkeyPatch, index: int
    ) -> None:
        fun = np.zeros(4)
        fun[index] = 0.9e-3
        self._solve(monkeypatch, GOOD_ROOT, fun)
        fun[index] = -1.1e-3
        with pytest.raises(RuntimeError, match="resid_tol") as excinfo:
            self._solve(monkeypatch, GOOD_ROOT, fun)
        assert not isinstance(excinfo.value, CellEdgeError)

    @pytest.mark.parametrize("index", [2, 3])
    def test_integral_residual_against_tol_times_its_cell_width(
        self, monkeypatch: pytest.MonkeyPatch, index: int
    ) -> None:
        """The energy integral over the cell from 30 S to 5 N (index 2), and
        over the one from 5 N to 25 N (index 3), each against resid_tol times
        that cell's width in sin(latitude): its area-weighted mean
        temperature difference against resid_tol."""
        sinlat = np.sin(np.deg2rad([-30.0, 5.0, 25.0]))
        width = {2: sinlat[1] - sinlat[0], 3: sinlat[2] - sinlat[1]}[index]
        fun = np.zeros(4)
        fun[index] = 0.9e-3 * width
        self._solve(monkeypatch, GOOD_ROOT, fun)
        fun[index] = -1.1e-3 * width
        with pytest.raises(RuntimeError, match="resid_tol"):
            self._solve(monkeypatch, GOOD_ROOT, fun)

    def test_resid_tol_sets_the_tolerance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fun = [2e-3, 0.0, 0.0, 0.0]
        with pytest.raises(RuntimeError, match="resid_tol"):
            self._solve(monkeypatch, GOOD_ROOT, fun)
        sol = self._solve(monkeypatch, GOOD_ROOT, fun, resid_tol=3e-3)
        np.testing.assert_array_equal(sol, GOOD_ROOT)

    @pytest.mark.parametrize(
        "lat_1, cell, min_cell_width",
        [(85.0, 1, 0.5), (-85.0, 0, 0.5), (20.0, 1, 2.0)],
        ids=["summer-85N", "winter-85S", "summer-20N-wider-minimum"],
    )
    def test_width_floor_keeps_a_vanished_cell_an_edge_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
        lat_1: float,
        cell: int,
        min_cell_width: float,
    ) -> None:
        """A cell 1e-9 wide in sin(latitude) has its integral residual
        compared with resid_tol times the width in sin(latitude) of a cell
        min_cell_width wide at the shared edge, extending toward the cell,
        so the rounding error of a converged vanished cell does not fail
        the residual check.  At 85 degrees that floor is 9.5 percent narrower
        than the one extending away from the cell, and 12 times narrower
        than sin(min_cell_width), the floor at the equator."""
        s1 = float(np.sin(np.deg2rad(lat_1)))
        toward = 1.0 if cell == 1 else -1.0
        x = [s1 - 1e-9, s1, s1 + 1e-9, 300.0]
        # The other cell is 60 degrees wide.
        x[2 - 2 * cell] = float(np.sin(np.deg2rad(lat_1 - toward * 60.0)))
        floor = abs(float(np.sin(np.deg2rad(lat_1 + toward * min_cell_width))) - s1)
        guess = [-0.5, 0.0, 0.5, 300.0]
        fun = np.zeros(4)
        fun[2 + cell] = 0.95e-3 * floor
        with pytest.raises(CellEdgeError):
            self._solve(monkeypatch, x, fun, guess, min_cell_width=min_cell_width)
        fun[2 + cell] = 1.05e-3 * floor
        with pytest.raises(RuntimeError, match="resid_tol") as excinfo:
            self._solve(monkeypatch, x, fun, guess, min_cell_width=min_cell_width)
        assert not isinstance(excinfo.value, CellEdgeError)

    def test_floor_does_not_loosen_a_high_latitude_cell(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A summer cell 0.6 degrees wide at 80 N is 4.9 times narrower in
        sin(latitude) than sin(0.5 degrees), the floor at the equator.  Its
        energy-integral residual is held to resid_tol times its own width:
        an area-weighted mean temperature error of 3 mK fails, 0.9 mK
        passes."""
        x = _root_at([-40.0, 80.0, 80.6])
        dsin = x[2] - x[1]
        np.testing.assert_array_equal(
            self._solve(monkeypatch, x, [0, 0, 0, 0.9e-3 * dsin]), x
        )
        with pytest.raises(RuntimeError, match="resid_tol"):
            self._solve(monkeypatch, x, [0, 0, 0, 3e-3 * dsin])

    @pytest.mark.parametrize(
        "x",
        [
            [np.nan, *GOOD_ROOT[1:]],
            [*GOOD_ROOT[:3], np.nan],
        ],
        ids=["edge", "temperature"],
    )
    def test_nonfinite_root_raises_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch, x: list[float]
    ) -> None:
        with pytest.raises(RuntimeError, match="resid_tol") as excinfo:
            self._solve(monkeypatch, x)
        assert not isinstance(excinfo.value, CellEdgeError)

    @pytest.mark.parametrize("index", [0, 3])
    def test_nonfinite_residual_raises_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch, index: int
    ) -> None:
        fun = np.zeros(4)
        fun[index] = np.nan
        with pytest.raises(RuntimeError, match="resid_tol") as excinfo:
            self._solve(monkeypatch, GOOD_ROOT, fun)
        assert not isinstance(excinfo.value, CellEdgeError)

    @pytest.mark.parametrize(
        "index, value", [(0, -1.0), (0, -1.01), (1, 1.2), (2, 1.0)]
    )
    def test_edge_at_or_beyond_a_pole(
        self, monkeypatch: pytest.MonkeyPatch, index: int, value: float
    ) -> None:
        x = list(GOOD_ROOT)
        x[index] = value
        with pytest.raises(CellEdgeError, match="pole") as excinfo:
            self._solve(monkeypatch, x)
        np.testing.assert_array_equal(excinfo.value.x, x)

    @pytest.mark.parametrize("index, value", [(0, -np.inf), (1, np.inf), (2, np.inf)])
    def test_infinite_edge_raises_runtime_error(
        self, monkeypatch: pytest.MonkeyPatch, index: int, value: float
    ) -> None:
        """An infinite edge is a numerical failure, caught by the finiteness
        check before the pole check."""
        x = list(GOOD_ROOT)
        x[index] = value
        with pytest.raises(RuntimeError, match="resid_tol") as excinfo:
            self._solve(monkeypatch, x)
        assert not isinstance(excinfo.value, CellEdgeError)

    def test_shared_edge_outside_the_poleward_edges(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(CellEdgeError, match="two cells"):
            self._solve(monkeypatch, _root_at([-30.0, 30.0, 25.0]))

    @pytest.mark.parametrize(
        "lat_deg",
        [[-30.0, 20.0, 20.5 + 1e-6], [20.0 - 0.5 - 1e-6, 20.0, 40.0]],
        ids=["summer", "winter"],
    )
    def test_cell_just_wider_than_the_default_minimum_passes(
        self, monkeypatch: pytest.MonkeyPatch, lat_deg: list[float]
    ) -> None:
        x = _root_at(lat_deg)
        np.testing.assert_array_equal(self._solve(monkeypatch, x), x)

    @pytest.mark.parametrize(
        "lat_deg, moved",
        [
            ([-30.0, 20.0, 20.5 - 1e-6], [-30.0, 20.0, 20.2]),
            ([20.0 - 0.5 + 1e-6, 20.0, 40.0], [19.8, 20.0, 40.0]),
        ],
        ids=["summer", "winter"],
    )
    def test_cell_just_narrower_than_the_default_minimum_is_re_solved(
        self, monkeypatch: pytest.MonkeyPatch, lat_deg: list[float], moved: list[float]
    ) -> None:
        """A cell just narrower than 0.5 degrees is re-solved from the root,
        with xtol _RESOLVE_XTOL.  A re-solve that leaves it in place
        confirms it, and the re-solved root is returned; one that moves an
        edge by 0.3 degrees, 0.6 of the cell's width, raises."""
        x = _root_at(lat_deg)
        still = _root_at(lat_deg, temp=300.5)
        calls: list[tuple[np.ndarray, dict[str, object]]] = []
        sol = self._solve(monkeypatch, x, resolved=still, calls=calls)
        np.testing.assert_array_equal(sol, still)
        assert len(calls) == 2
        np.testing.assert_array_equal(calls[1][0], x)
        assert calls[1][1] == {"args": calls[0][1]["args"], "options": {"xtol": 1e-14}}
        with pytest.raises(CellEdgeError, match="0.5 degrees wide") as excinfo:
            self._solve(monkeypatch, x, resolved=_root_at(moved))
        np.testing.assert_array_equal(excinfo.value.x, _root_at(moved))

    def test_min_cell_width_sets_the_minimum(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The summer cell is 0.4 degrees wide, and the re-solve moves its
        edge by 0.2 degrees.  With min_cell_width 0.3 it is not re-solved."""
        x = _root_at([-30.0, 20.0, 20.4])
        moved = _root_at([-30.0, 20.0, 20.2])
        with pytest.raises(CellEdgeError):
            self._solve(monkeypatch, x, resolved=moved)
        calls: list[tuple[np.ndarray, dict[str, object]]] = []
        np.testing.assert_array_equal(
            self._solve(
                monkeypatch, x, resolved=moved, calls=calls, min_cell_width=0.3
            ),
            x,
        )
        assert len(calls) == 1

    @pytest.mark.parametrize("factor, kept", [(0.9, True), (1.1, False)])
    def test_re_solve_shift_threshold(
        self, monkeypatch: pytest.MonkeyPatch, factor: float, kept: bool
    ) -> None:
        """A 0.3-degree summer cell is kept if the re-solve moves no edge by
        more than _RESOLVE_MAX_SHIFT, a tenth, of its width."""
        x = _root_at([-30.0, 20.0, 20.3])
        shift = factor * 0.1 * 0.3
        moved = _root_at([-30.0 + shift, 20.0, 20.3])
        if kept:
            np.testing.assert_array_equal(
                self._solve(monkeypatch, x, resolved=moved), moved
            )
        else:
            with pytest.raises(CellEdgeError, match="re-solving it"):
                self._solve(monkeypatch, x, resolved=moved)

    @pytest.mark.parametrize("factor, re_solved", [(1.1, True), (0.9, False)])
    def test_re_solve_floor(
        self, monkeypatch: pytest.MonkeyPatch, factor: float, re_solved: bool
    ) -> None:
        """A cell narrower than _RESOLVE_MIN_WIDTH, 0.001 degrees, raises
        without a re-solve, since a re-solve leaves an exact vanished-cell
        root in place; a wider one is re-solved, and kept if it holds."""
        x = _root_at([-30.0, 20.0, 20.0 + factor * 1e-3])
        calls: list[tuple[np.ndarray, dict[str, object]]] = []
        if re_solved:
            np.testing.assert_array_equal(self._solve(monkeypatch, x, calls=calls), x)
        else:
            with pytest.raises(CellEdgeError) as excinfo:
                self._solve(monkeypatch, x, calls=calls)
            np.testing.assert_array_equal(excinfo.value.x, x)
        assert len(calls) == (2 if re_solved else 1)

    def test_re_solved_cell_below_the_floor_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The re-solve narrows a 0.00105-degree cell to 0.00095 degrees,
        within the movement allowed but below the floor."""
        x = _root_at([-30.0, 20.0, 20.00105])
        with pytest.raises(CellEdgeError):
            self._solve(monkeypatch, x, resolved=_root_at([-30.0, 20.0, 20.00095]))

    def test_re_solved_other_cell_must_stay_wide(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The winter cell is just over 0.5 degrees wide; the re-solve moves
        the shared edge 0.02 degrees south, within the movement allowed for
        the 0.3-degree summer cell, leaving both cells narrower than 0.5."""
        x = _root_at([19.5 - 1e-6, 20.0, 20.3])
        moved = _root_at([19.5 - 1e-6, 19.98, 20.3])
        with pytest.raises(CellEdgeError):
            self._solve(monkeypatch, x, resolved=moved)

    def test_re_solve_failing_the_residual_check_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The error then carries the original root, not the re-solved one."""
        x = _root_at([-30.0, 20.0, 20.3])
        resolved = _root_at([-30.0, 20.0, 20.3], temp=301.0)
        with pytest.raises(CellEdgeError, match="residual") as excinfo:
            self._solve(monkeypatch, x, resolved=resolved, resolved_fun=[2e-3, 0, 0, 0])
        np.testing.assert_array_equal(excinfo.value.x, x)

    def test_re_solve_reaching_a_pole_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The re-solve moves the winter edge from 89.99 S to the pole, 0.01
        degrees, within the movement allowed for a 0.3-degree cell."""
        x = _root_at([-89.99, 20.0, 20.3])
        moved = [-1.0, *x[1:]]
        with pytest.raises(CellEdgeError, match="pole"):
            self._solve(monkeypatch, x, resolved=moved)

    @pytest.mark.parametrize("exc", [ValueError, OverflowError])
    def test_re_solve_raising_gives_edge_error(
        self, monkeypatch: pytest.MonkeyPatch, exc: type[Exception]
    ) -> None:
        x = _root_at([-30.0, 20.0, 20.3])
        first = _fake_converged_root(x, np.zeros(4))
        n_calls: list[int] = []

        def fake(*args: object, **kwargs: object) -> types.SimpleNamespace:
            n_calls.append(1)
            if len(n_calls) > 1:
                raise exc("re-solve failed")
            return first(*args, **kwargs)

        monkeypatch.setattr(scipy.optimize, "root", fake)
        with pytest.raises(CellEdgeError, match="re-solving it raised") as excinfo:
            equal_area_lh88(GOOD_GUESS, 0.0, THETA_REF, DELTA_H, 0.02)
        assert isinstance(excinfo.value.__cause__, exc)
        np.testing.assert_array_equal(excinfo.value.x, x)

    def test_both_cells_narrow_not_re_solved(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Two cells 0.2 and 0.3 degrees wide are the no-circulation state
        for practical purposes, where a re-solve stays in place."""
        x = _root_at([20.0, 20.2, 20.5])
        calls: list[tuple[np.ndarray, dict[str, object]]] = []
        with pytest.raises(CellEdgeError):
            self._solve(monkeypatch, x, calls=calls)
        assert len(calls) == 1

    def test_zero_min_cell_width_accepts_the_no_circulation_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Zero widths, with zero integrals, pass both checks."""
        x = _root_at([20.0, 20.0, 20.0])
        np.testing.assert_array_equal(
            self._solve(monkeypatch, x, min_cell_width=0.0), x
        )

    def test_edge_order_follows_the_guess(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The equations are symmetric under exchanging the two poleward
        edges, so a guess in decreasing latitude, as [winter, shared, summer]
        is for a Southern Hemisphere summer, gets its root in that order."""
        ascending = _root_at([-30.0, 5.0, 25.0])
        descending = _root_at([25.0, 5.0, -30.0])
        guess_descending = [0.4, 0.1, -0.5, 300.0]
        np.testing.assert_array_equal(
            self._solve(monkeypatch, descending, guess=guess_descending), descending
        )
        with pytest.raises(CellEdgeError, match="decreasing"):
            self._solve(monkeypatch, ascending, guess=guess_descending)
        with pytest.raises(CellEdgeError, match="increasing"):
            self._solve(monkeypatch, descending)

    def test_guess_with_equal_poleward_edges_takes_increasing_order(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        guess = [0.1, 0.1, 0.1, 300.0]
        ascending = _root_at([-30.0, 5.0, 25.0])
        np.testing.assert_array_equal(
            self._solve(monkeypatch, ascending, guess=guess), ascending
        )
        with pytest.raises(CellEdgeError, match="increasing"):
            self._solve(monkeypatch, _root_at([25.0, 5.0, -30.0]), guess=guess)

    def test_edge_error_carries_the_root(self, monkeypatch: pytest.MonkeyPatch) -> None:
        x = _root_at([-30.0, 20.0, 20.0001])
        with pytest.raises(CellEdgeError) as excinfo:
            self._solve(monkeypatch, x)
        np.testing.assert_array_equal(excinfo.value.x, x)

    def test_edge_error_message_names_min_cell_width(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(CellEdgeError, match="at least 2 degrees wide"):
            self._solve(
                monkeypatch, _root_at([-30.0, 20.0, 20.0001]), min_cell_width=2.0
            )

    def test_order_taken_from_the_guess_poleward_edges_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A guess whose shared edge lies outside its poleward edges still
        sets increasing order by its poleward edges."""
        sol = self._solve(monkeypatch, GOOD_ROOT, guess=[-0.5, 0.5, 0.4, 300.0])
        np.testing.assert_array_equal(sol, GOOD_ROOT)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            (dict(resid_tol=0.0), "resid_tol"),
            (dict(resid_tol=-1e-3), "resid_tol"),
            (dict(resid_tol=np.nan), "resid_tol"),
            (dict(resid_tol=np.inf), "resid_tol"),
            (dict(min_cell_width=-0.1), "min_cell_width"),
            (dict(min_cell_width=np.nan), "min_cell_width"),
            (dict(min_cell_width=np.inf), "min_cell_width"),
        ],
    )
    def test_invalid_tolerance_raises_value_error(
        self, monkeypatch: pytest.MonkeyPatch, kwargs: dict[str, float], match: str
    ) -> None:
        monkeypatch.setattr(
            scipy.optimize, "root", _fake_converged_root(GOOD_ROOT, np.zeros(4))
        )
        with pytest.raises(ValueError, match=match):
            equal_area_lh88(GOOD_GUESS, 0.0, THETA_REF, DELTA_H, 0.02, **kwargs)

    @pytest.mark.parametrize("shape", [(3,), (5,), (2, 3)])
    def test_guess_of_wrong_size_raises_value_error(
        self, monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...]
    ) -> None:
        guess = np.linspace(-0.5, 0.5, int(np.prod(shape))).reshape(shape)
        with pytest.raises(ValueError, match="4 elements"):
            self._solve(monkeypatch, GOOD_ROOT, guess=guess)

    @pytest.mark.parametrize("shape", [(4, 1), (1, 4), (2, 2)])
    def test_guess_of_size_4_any_shape_accepted(
        self, monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...]
    ) -> None:
        """scipy flattens the guess, so master solved these."""
        guess = np.array(GOOD_GUESS).reshape(shape)
        np.testing.assert_array_equal(
            self._solve(monkeypatch, GOOD_ROOT, guess=guess), GOOD_ROOT
        )

    @pytest.mark.parametrize("solver", _SOLVER_CALLS)
    def test_every_solver_passes_its_tolerances_on(
        self, monkeypatch: pytest.MonkeyPatch, solver: Callable[..., np.ndarray]
    ) -> None:
        """GOOD_ROOT's cells are 35 and 20 degrees wide, and its re-solve
        here moves the winter edge by 5 degrees."""
        moved = _root_at([-35.0, 5.0, 25.0])

        def solve(**kw: float) -> np.ndarray:
            monkeypatch.setattr(
                scipy.optimize,
                "root",
                _fake_converged_root(GOOD_ROOT, [2e-3, 0, 0, 0], resolved=moved),
            )
            return solver(**kw)

        with pytest.raises(RuntimeError, match="resid_tol"):
            solve()
        np.testing.assert_array_equal(solve(resid_tol=3e-3), GOOD_ROOT)
        with pytest.raises(CellEdgeError):
            solve(resid_tol=3e-3, min_cell_width=21.0)


class TestResidualErrorsBecomeRuntimeErrors:
    """ValueError and ArithmeticError from evaluating the residuals become
    RuntimeError, chained to the original; other errors propagate."""

    @pytest.mark.parametrize(
        "exc", [ValueError, ZeroDivisionError, OverflowError, FloatingPointError]
    )
    def test_converted(self, exc: type[Exception]) -> None:
        def rce(sinlat: float) -> float:
            raise exc("out of domain")

        with pytest.raises(RuntimeError, match=f"raised {exc.__name__}") as excinfo:
            equal_area_bouss(GOOD_GUESS, THETA_REF, DELTA_H / 0.02, rce)
        assert isinstance(excinfo.value.__cause__, exc)

    def test_overflow_in_a_real_rce_profile_converted(self) -> None:
        """math.exp overflows at the first evaluation, raising a bare
        OverflowError on master."""

        def rce(sinlat: float) -> float:
            return 300.0 + math.exp(1e4 * sinlat)

        with pytest.raises(RuntimeError, match="raised OverflowError") as excinfo:
            equal_area_bouss(GOOD_GUESS, THETA_REF, DELTA_H / 0.02, rce)
        assert isinstance(excinfo.value.__cause__, OverflowError)

    def test_type_error_propagates(self) -> None:
        def rce(sinlat: float) -> float:
            raise TypeError("a bug in the RCE function")

        with pytest.raises(TypeError, match="a bug"):
            equal_area_bouss(GOOD_GUESS, THETA_REF, DELTA_H / 0.02, rce)


@pytest.mark.parametrize(
    "name, positional",
    [
        (
            "equal_area_lh88",
            ["init_guess", "sinlat_0", "theta_ref", "delta_h", "burg_delh"],
        ),
        (
            "equal_area_lh88_fixed_temp_tropo",
            [
                "init_guess",
                "sinlat_0",
                "theta_ref",
                "delta_h",
                "gamma",
                "dtheta_dts",
                "temp_tropo",
                "rot_rate",
                "radius",
                "c_p",
            ],
        ),
        (
            "equal_area_bouss",
            ["init_guess", "theta_ref", "del_h_over_ro", "_theta_rce_func"],
        ),
        (
            "equal_area_unif_ro_bouss",
            ["init_guess", "ross_num", "burg_num", "theta_rce_func", "theta_ref"],
        ),
        (
            "equal_area_cqe",
            [
                "init_guess",
                "sfc_trop_diff",
                "c_p",
                "radius",
                "rot_rate",
                "_theta_rce_func",
            ],
        ),
        (
            "equal_area_cqe_fixed_tt",
            [
                "init_guess",
                "theta_rce_func",
                "theta_guesses",
                "temp_tropo",
                "rel_hum",
                "pressure",
                "c_p",
                "radius",
                "rot_rate",
            ],
        ),
    ],
)
def test_tolerances_keyword_only_after_unchanged_positionals(
    name: str, positional: list[str]
) -> None:
    """The positional parameters keep their v0.3.0 positions, so every
    positional call of v0.3.0 stays valid (#120), and the two tolerances
    are keyword only.  equal_area_unif_ro_bouss, which is newer than
    v0.3.0, is pinned to the signature it will first be released with."""
    params = inspect.signature(getattr(eq_area, name)).parameters.values()
    kinds = inspect.Parameter
    assert [p.name for p in params if p.kind is kinds.POSITIONAL_OR_KEYWORD] == (
        positional
    )
    assert {p.name: p.default for p in params if p.kind is kinds.KEYWORD_ONLY} == {
        "resid_tol": 1e-3,
        "min_cell_width": 0.5,
    }


@_IGNORE_QUAD_WARNINGS
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
class TestIssueSolves:
    """Real solves from issue #120 (Earth parameters) and from the review of
    PR #156 (burg_delh 0.05 and 0.15).  The outcome of each single solve
    tested here held for all of 40 guesses perturbed by 1e-12 relative, for
    every one-ulp change of a guess component, and for at least 39 of 40
    guesses perturbed by 1e-8 (measured 2026-11-14).  The outcome test of
    the first method does not depend on the solver's path."""

    @pytest.mark.parametrize(
        "case",
        [
            "guess unchanged",
            "large residual",
            "rce raising past a pole",
            "cqe fixed tt past a pole",
        ],
    )
    def test_raises_runtime_error_or_returns_two_cells(self, case: str) -> None:
        """From these guesses scipy's path, and so whether the solve
        converges, differs between platforms (CI on Linux reported
        non-convergence for "large residual" where this Mac reports success
        at residuals of 36 K).  So only the outcome is tested: RuntimeError,
        or a root within resid_tol bounding two cells at least 0.5 degrees
        wide.  On master the first case returns its guess unchanged, with
        residuals of 1.5 K, and the third raises a bare ValueError."""
        s6, t1 = SINLAT_6, ISSUE_THETA_1
        rce_6 = _rce_lh88_func(s6, ISSUE_THETA_REF, ISSUE_DELTA_H)
        del_h_over_ro = 0.5 * ISSUE_DELTA_H / ISSUE_BURG_DELH

        def rce_bounded(sinlat: float) -> float:
            if abs(sinlat) > 1:
                raise ValueError("sin(lat) outside [-1, 1]")
            return rce_6(sinlat)

        rce_0 = _rce_lh88_func(0.0, ISSUE_THETA_REF, ISSUE_DELTA_H)
        tt_args = (rce_0, np.linspace(201.0, 580.0, 33), 200.0, 0.7, 1e5)
        tt_planet = (pc.C_P, pc.RAD_EARTH, pc.ROT_RATE_EARTH)
        guess, solve, model = {
            "guess unchanged": (
                [-0.3, 0.0, 0.3, t1],
                lambda g: equal_area_lh88(
                    g, 0.0, ISSUE_THETA_REF, ISSUE_DELTA_H, ISSUE_BURG_DELH
                ),
                lambda x: _lh88_model(
                    x, 0.0, ISSUE_THETA_REF, ISSUE_DELTA_H, ISSUE_BURG_DELH
                ),
            ),
            "large residual": (
                [-0.95, s6, 0.95, 0.99 * t1],
                lambda g: equal_area_bouss(g, ISSUE_THETA_REF, del_h_over_ro, rce_6),
                lambda x: _equal_area_model_bouss(
                    x, ISSUE_THETA_REF, del_h_over_ro, rce_6
                ),
            ),
            "rce raising past a pole": (
                [-0.95, s6, 0.95, 0.99 * t1],
                lambda g: equal_area_bouss(
                    g, ISSUE_THETA_REF, del_h_over_ro, rce_bounded
                ),
                lambda x: _equal_area_model_bouss(
                    x, ISSUE_THETA_REF, del_h_over_ro, rce_bounded
                ),
            ),
            "cqe fixed tt past a pole": (
                [-0.3, 0.0, 0.3, t1],
                lambda g: equal_area_cqe_fixed_tt(g, *tt_args, *tt_planet),
                lambda x: _eq_area_cqe_fixed_tt(x, *tt_args, *tt_planet),
            ),
        }[case]
        try:
            x = solve(guess)
        except RuntimeError:
            return
        resid = np.abs(np.asarray(model(x), dtype=float))
        assert resid[:2].max() <= 1e-3
        assert np.all(resid[2:] <= 1e-3 * np.abs(x[[0, 2]] - x[1]))
        assert np.diff(np.rad2deg(np.arcsin(x[:3]))).min() >= 0.5

    def test_column_guess_solves_like_a_flat_one(self) -> None:
        """A (4, 1) guess, which scipy flattens, gives the same root."""
        guess = [*np.sin(np.deg2rad([-30.0, 15.0, 30.0])), ISSUE_THETA_1]
        args = (SINLAT_6, ISSUE_THETA_REF, ISSUE_DELTA_H, ISSUE_BURG_DELH)
        np.testing.assert_array_equal(
            equal_area_lh88(np.reshape(guess, (4, 1)), *args),
            equal_area_lh88(guess, *args),
        )

    def test_genuine_narrow_cell_returned(self) -> None:
        """Review reproducer R1: at burg_delh 0.05 and a heating maximum at
        30 N, the summer cell is 0.31 degrees wide.  Its width is within 3
        percent (1.8 percent narrower) of the leading-order local solution
        for a narrow cell,
        3a/(4b) in sin(latitude), with a the slope of the RCE temperature at
        the shared edge and b half the curvature of the circulation's minus
        the RCE temperature there."""
        y0 = float(np.sin(np.deg2rad(30.0)))
        guess = [*np.sin(np.deg2rad([-48.0, 33.0, 34.0])), 306.0]
        sol = equal_area_lh88(guess, y0, ISSUE_THETA_REF, ISSUE_DELTA_H, 0.05)
        resid = _lh88_model(sol, y0, ISSUE_THETA_REF, ISSUE_DELTA_H, 0.05)
        np.testing.assert_allclose(np.abs(resid).max(), 0.0, atol=1e-6)
        lat = np.rad2deg(np.arcsin(sol[:3]))
        np.testing.assert_allclose(lat, [-48.67, 33.39, 33.70], atol=0.01)
        y1 = sol[1]
        a = -2 * ISSUE_THETA_REF * ISSUE_DELTA_H * (y1 - y0)
        b = ISSUE_THETA_REF * ISSUE_DELTA_H - (
            0.5 * ISSUE_THETA_REF * (ISSUE_DELTA_H / 0.05) * 4 * y1**2 / (1 - y1**2)
        )
        np.testing.assert_allclose(sol[2] - sol[1], 3 * a / (4 * b), rtol=0.03)

    def test_spurious_narrow_cell_raises_edge_error(self) -> None:
        """Review reproducer R3b: past the end of the two-cell branch, the
        solve returns a 0.028-degree cell within resid_tol, which the
        re-solve collapses toward a vanished cell."""
        y0 = float(np.sin(np.deg2rad(36.0)))
        guess = [*np.sin(np.deg2rad([-51.5, 36.2, 36.4])), 306.0]
        with pytest.raises(CellEdgeError, match="re-solving it") as excinfo:
            equal_area_lh88(guess, y0, ISSUE_THETA_REF, ISSUE_DELTA_H, 0.05)
        lat = np.rad2deg(np.arcsin(excinfo.value.x[:3]))
        assert lat[2] - lat[1] < 0.01

    def test_extrapolated_guess_recovers_the_two_cell_root(self) -> None:
        """Review reproducer R2, the case CellEdgeError's docstring
        describes: at burg_delh 0.15 and a heating maximum at 27 N, the
        two-cell root at 26 N as the guess gives the vanished-cell root, and
        a guess extrapolated from the roots at 26 and 26.5 N gives the
        two-cell root, with a summer cell 2.2 degrees wide."""
        args = (ISSUE_THETA_REF, ISSUE_DELTA_H, 0.15)
        x26 = equal_area_lh88(
            [*np.sin(np.deg2rad([-63.3, 43.7, 46.1])), 303.0],
            np.sin(np.deg2rad(26.0)),
            *args,
        )
        x265 = equal_area_lh88(x26, np.sin(np.deg2rad(26.5)), *args)
        y27 = np.sin(np.deg2rad(27.0))
        with pytest.raises(CellEdgeError):
            equal_area_lh88(x26, y27, *args)
        sol = equal_area_lh88(x265 + (x265 - x26), y27, *args)
        np.testing.assert_allclose(
            np.diff(np.rad2deg(np.arcsin(sol[:3])))[1], 2.22, atol=0.01
        )

    def test_no_circulation_state_raises_edge_error(self) -> None:
        """All three edges at one latitude, and the inner-edge temperature
        at the RCE temperature there (Lindzen and Hou 1988 Eq. 1b, by hand),
        solve the equations exactly."""
        guess = [-0.3, SINLAT_6, 0.3, ISSUE_THETA_1]
        with pytest.raises(CellEdgeError) as excinfo:
            equal_area_lh88(
                guess, SINLAT_6, ISSUE_THETA_REF, ISSUE_DELTA_H, ISSUE_BURG_DELH
            )
        x = excinfo.value.x
        assert np.ptp(x[:3]) < 1e-6
        theta_rce = ISSUE_THETA_REF * (
            1 + ISSUE_DELTA_H / 3 - ISSUE_DELTA_H * (x[1] - SINLAT_6) ** 2
        )
        np.testing.assert_allclose(x[3], theta_rce, rtol=0, atol=1e-6)

    def test_vanished_summer_cell_raises_edge_error(self) -> None:
        """From this guess the solver finds a vanished summer cell, though
        a two-cell solution exists here (next test)."""
        guess = [-0.5, SINLAT_6, 0.5, 0.99 * ISSUE_THETA_1]
        with pytest.raises(CellEdgeError) as excinfo:
            equal_area_lh88(
                guess, SINLAT_6, ISSUE_THETA_REF, ISSUE_DELTA_H, ISSUE_BURG_DELH
            )
        lat = np.rad2deg(np.arcsin(excinfo.value.x[:3]))
        assert lat[2] - lat[1] < 1e-3
        assert lat[1] - lat[0] > 50.0

    def test_two_cell_solution_returned(self) -> None:
        guess = [*np.sin(np.deg2rad([-30.0, 15.0, 30.0])), ISSUE_THETA_1]
        sol = equal_area_lh88(
            guess, SINLAT_6, ISSUE_THETA_REF, ISSUE_DELTA_H, ISSUE_BURG_DELH
        )
        resid = _lh88_model(
            sol, SINLAT_6, ISSUE_THETA_REF, ISSUE_DELTA_H, ISSUE_BURG_DELH
        )
        np.testing.assert_allclose(np.abs(resid).max(), 0.0, atol=1e-6)
        # Anchors from a converged solve (residuals ~2e-8), 2026-11-14.
        np.testing.assert_allclose(
            np.rad2deg(np.arcsin(sol[:3])), [-33.2, 18.5, 24.4], atol=0.1
        )

    def test_folded_edges_raise_edge_error(self) -> None:
        """The CQE solver lands on both poleward edges at about 11.0 N with
        the shared edge equatorward of them, at about 3.1 N."""
        guess = [-0.3, SINLAT_6, 0.3, 0.99 * ISSUE_THETA_1]
        rce = _rce_lh88_func(SINLAT_6, ISSUE_THETA_REF, ISSUE_DELTA_H)
        with pytest.raises(CellEdgeError) as excinfo:
            equal_area_cqe(
                guess,
                ISSUE_THETA_1 - 200.0,
                pc.C_P,
                pc.RAD_EARTH,
                pc.ROT_RATE_EARTH,
                rce,
            )
        lat = np.rad2deg(np.arcsin(excinfo.value.x[:3]))
        assert abs(lat[0] - lat[2]) < 0.05
        assert lat[1] < min(lat[0], lat[2]) - 5.0


@pytest.mark.parametrize(
    "name",
    [
        "eq_pot_temp_mean_ro",
        "pot_temp_mean_ro",
        "cell_edge_mean_ro",
        "heat_flux_mean_ro",
        "mom_flux_mean_ro",
        "u_sfc_mean_ro",
        "cell_edge_lin_ro_lata0_full",
        "cell_edge_lin_ro_lata0_approx",
        "eq_pot_temp_lin_ro_lata0_small_ang",
        "pot_temp_lin_ro_eq_area",
        "equal_area_lh88",
    ],
)
def test_takes_burg_delh(name: str) -> None:
    """Callers pass Bu * delta_h by this keyword, so the name is pinned (#115)."""
    params = inspect.signature(getattr(eq_area, name)).parameters
    assert "burg_delh" in params
    assert not {"therm_ross_num", "therm_ross", "thermal_ro"} & set(params)
