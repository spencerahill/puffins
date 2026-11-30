#! /usr/bin/env python
"""Equal-area model analytical solutions and numerical solvers.

Implements the equal-area constraint for Hadley cell models following
Held & Hou (1980), Lindzen & Hou (1988), and extensions. Includes
analytical solutions for the small-angle, uniform-Rossby-number case,
linear-Rossby-number profiles, and numerical solvers for Boussinesq,
convective quasi-equilibrium (CQE), and fixed-tropopause-temperature
variants, including the uniform-Rossby-number case at full angle.

References
----------
.. [1] Held, I. M. & Hou, A. Y. (1980). "Nonlinear Axially Symmetric
   Circulations in a Nearly Inviscid Atmosphere." J. Atmos. Sci., 37,
   515-533.
.. [2] Lindzen, R. S. & Hou, A. Y. (1988). "Hadley Circulations for
   Zonally Averaged Heating Centered off the Equator." J. Atmos. Sci.,
   45, 2416-2427.
"""

from collections.abc import Callable, Sequence
from typing import cast, overload

import numpy as np
import scipy.integrate
import scipy.optimize
import xarray as xr

from ._typing import ArrayLike, Scalar
from .constants import (
    C_P,
    DELTA_H,
    DELTA_V,
    HEIGHT_TROPO,
    P0,
    RAD_EARTH,
    REL_HUM,
    ROT_RATE_EARTH,
    TEMP_TROPO,
    THETA_REF,
)
from .fixed_temp_tropo import (
    pot_temp_amc_cqe_fixed_tt,
    pot_temp_avg_amc_fixed_tt_bouss,
)
from .grad_bal import (
    pot_temp_amc_cqe,
    pot_temp_avg_unif_ro,
    pot_temp_avg_unif_ro_small_ang_eq_ascent,
    pot_temp_lin_ro_lata0_small_ang,
)
from .lindzen_hou_1988 import pot_temp_rce_lh88
from .nb_utils import sin2deg


# Analytical solutions for annual-mean, uniform-Ro, small-angle case
@overload
def eq_pot_temp_mean_ro(
    ross_num: xr.DataArray,
    burg_delh: ArrayLike,
    delta_h: float,
    theta_ref: float = ...,
) -> xr.DataArray: ...
@overload
def eq_pot_temp_mean_ro(
    ross_num: ArrayLike,
    burg_delh: xr.DataArray,
    delta_h: float,
    theta_ref: float = ...,
) -> xr.DataArray: ...
@overload
def eq_pot_temp_mean_ro(
    ross_num: np.ndarray,
    burg_delh: np.ndarray | Scalar,
    delta_h: float,
    theta_ref: float = ...,
) -> np.ndarray: ...
@overload
def eq_pot_temp_mean_ro(
    ross_num: Scalar,
    burg_delh: np.ndarray,
    delta_h: float,
    theta_ref: float = ...,
) -> np.ndarray: ...
@overload
def eq_pot_temp_mean_ro(
    ross_num: Scalar,
    burg_delh: Scalar,
    delta_h: float,
    theta_ref: float = ...,
) -> Scalar: ...
def eq_pot_temp_mean_ro(
    ross_num: ArrayLike,
    burg_delh: ArrayLike,
    delta_h: float,
    theta_ref: float = THETA_REF,
) -> ArrayLike:
    """Equatorial potential temperature for the fixed-Ro, small-angle, equal-area solution.

    Parameters
    ----------
    ross_num : float or array-like
        Rossby number.
    burg_delh : float or array-like
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980).
    delta_h : float
        Fractional horizontal temperature difference.
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.

    Returns
    -------
    float or array-like
        Equatorial potential temperature (K), broadcast over the Rossby
        numbers: numpy arrays by position, DataArrays by dimension name.
    """
    return cast(
        ArrayLike,
        theta_ref * (1 + delta_h / 3 - 5.0 * burg_delh * delta_h / (18.0 * ross_num)),
    )


def pot_temp_mean_ro(
    lat: ArrayLike,
    ross_num: ArrayLike,
    burg_delh: ArrayLike,
    delta_h: float,
    theta_ref: float = THETA_REF,
) -> ArrayLike:
    """Potential temperature profile for the fixed-Ro, small-angle, equal-area solution.

    Parameters
    ----------
    lat : array-like
        Latitude (degrees).
    ross_num : float or array-like
        Rossby number.
    burg_delh : float or array-like
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980).
    delta_h : float
        Fractional horizontal temperature difference.
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.

    Returns
    -------
    array-like
        Potential temperature at each latitude (K).

    Notes
    -----
    Array inputs broadcast against one another: numpy arrays by position
    (pass ``ross_num[:, np.newaxis]`` for a latitude-by-Rossby-number
    table), DataArrays by dimension name.
    """
    pot_temp_eq = eq_pot_temp_mean_ro(
        ross_num,
        burg_delh,
        delta_h,
        theta_ref=theta_ref,
    )
    return pot_temp_avg_unif_ro_small_ang_eq_ascent(
        lat,
        pot_temp_eq,
        ross_num=ross_num,
        theta_ref=theta_ref,
        burg_num=burg_delh / delta_h,
    )


@overload
def cell_edge_mean_ro(ross_num: xr.DataArray, burg_delh: ArrayLike) -> xr.DataArray: ...
@overload
def cell_edge_mean_ro(ross_num: ArrayLike, burg_delh: xr.DataArray) -> xr.DataArray: ...
@overload
def cell_edge_mean_ro(
    ross_num: np.ndarray, burg_delh: np.ndarray | Scalar
) -> np.ndarray: ...
@overload
def cell_edge_mean_ro(ross_num: Scalar, burg_delh: np.ndarray) -> np.ndarray: ...
@overload
def cell_edge_mean_ro(ross_num: Scalar, burg_delh: Scalar) -> Scalar: ...
def cell_edge_mean_ro(
    ross_num: ArrayLike,
    burg_delh: ArrayLike,
) -> ArrayLike:
    """Hadley cell edge for the fixed-Ro, small-angle, equatorial-ascent case.

    Parameters
    ----------
    ross_num : float or array-like
        Rossby number, positive.
    burg_delh : float or array-like
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980). Positive.

    Returns
    -------
    float or array-like
        Cell edge latitude (degrees), broadcast over the inputs: numpy
        arrays by position, DataArrays by dimension name.  NaN where the
        ratio of the two Rossby numbers is negative.
    """
    # Float literals, so that a Python list raises instead of being repeated.
    return cast(ArrayLike, np.rad2deg(np.sqrt(5.0 * burg_delh / (3.0 * ross_num))))


def heat_flux_mean_ro(
    lat: ArrayLike,
    burg_delh: ArrayLike,
    ross_num: ArrayLike,
    theta_ref: float = THETA_REF,
    radius: float = RAD_EARTH,
    height: float = HEIGHT_TROPO,
    delta_h: float = DELTA_H,
    tau: float = 20 * 86400,
) -> ArrayLike:
    """Meridional heat flux for the fixed-Ro, small-angle, equatorial-ascent case.

    Parameters
    ----------
    lat : array-like
        Latitude (degrees).
    burg_delh : float or array-like
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980).
    ross_num : float or array-like
        Rossby number.
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.
    radius : float, optional
        Planetary radius (m). Default: Earth.
    height : float, optional
        Tropopause height (m). Default: HEIGHT_TROPO.
    delta_h : float, optional
        Fractional horizontal temperature difference. Default: DELTA_H.
    tau : float, optional
        Radiative relaxation timescale (s). Default: 20 days.

    Returns
    -------
    array-like
        Meridional heat flux (K m^2/s), zero poleward of the cell edge
        ``cell_edge_mean_ro(ross_num, burg_delh)`` in either hemisphere.

    Notes
    -----
    Array inputs broadcast against one another: numpy arrays by position
    (pass ``ross_num[:, np.newaxis]`` for a latitude-by-Rossby-number
    table), DataArrays by dimension name.
    """
    prefac = (
        (5 / 18)
        * (5 / 3) ** 0.5
        * radius
        * height
        * delta_h
        / tau
        * (burg_delh / ross_num) ** 1.5
    )
    lat_div_lat_ro = lat / cell_edge_mean_ro(ross_num, burg_delh)
    # The circulation, and with it the flux, vanishes poleward of the cell
    # edge, where the polynomial would otherwise extrapolate.
    in_cell = abs(lat_div_lat_ro) <= 1
    return cast(
        ArrayLike,
        theta_ref
        * prefac
        * (lat_div_lat_ro - 2 * lat_div_lat_ro**3 + lat_div_lat_ro**5)
        * in_cell,
    )


def mom_flux_mean_ro(
    lat: ArrayLike,
    burg_delh: ArrayLike,
    ross_num: ArrayLike,
    radius: float = RAD_EARTH,
    rot_rate: float = ROT_RATE_EARTH,
    height: float = HEIGHT_TROPO,
    delta_h: float = DELTA_H,
    delta_v: float = DELTA_V,
    tau: float = 20 * 86400,
) -> ArrayLike:
    """Meridional momentum flux for the fixed-Ro, small-angle, equatorial-ascent case.

    Parameters
    ----------
    lat : array-like
        Latitude (degrees).
    burg_delh : float or array-like
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980).
    ross_num : float or array-like
        Rossby number.
    radius : float, optional
        Planetary radius (m). Default: Earth.
    rot_rate : float, optional
        Planetary rotation rate (rad/s). Default: Earth.
    height : float, optional
        Tropopause height (m). Default: HEIGHT_TROPO.
    delta_h : float, optional
        Fractional horizontal temperature difference. Default: DELTA_H.
    delta_v : float, optional
        Fractional vertical temperature difference. Default: DELTA_V.
    tau : float, optional
        Radiative relaxation timescale (s). Default: 20 days.

    Returns
    -------
    array-like
        Meridional momentum flux (m^3/s^2), zero poleward of the cell edge
        ``cell_edge_mean_ro(ross_num, burg_delh)`` in either hemisphere.

    Notes
    -----
    Array inputs broadcast against one another: numpy arrays by position
    (pass ``ross_num[:, np.newaxis]`` for a latitude-by-Rossby-number
    table), DataArrays by dimension name.
    """
    prefac = rot_rate * radius**2 * height * delta_h / (6 * tau * delta_v)
    latrad = np.deg2rad(lat)
    latrad2 = latrad**2
    # The circulation, and with it the flux, vanishes poleward of the cell
    # edge, where the polynomial would otherwise extrapolate.
    in_cell = abs(lat / cell_edge_mean_ro(ross_num, burg_delh)) <= 1
    return cast(
        ArrayLike,
        prefac
        * latrad**3
        * (
            5 * burg_delh / 3
            - ross_num * latrad2 * (2 - 3 * ross_num * latrad2 / (5 * burg_delh))
        )
        * in_cell,
    )


def u_sfc_mean_ro(
    lat: ArrayLike,
    burg_delh: ArrayLike,
    ross_num: ArrayLike,
    radius: float = RAD_EARTH,
    rot_rate: float = ROT_RATE_EARTH,
    height: float = HEIGHT_TROPO,
    delta_h: float = DELTA_H,
    delta_v: float = DELTA_V,
    tau: float = 20 * 86400,
    drag_coeff: float = 0.005,
) -> ArrayLike:
    """Surface zonal wind for the fixed-Ro, small-angle, equatorial-ascent case.

    Parameters
    ----------
    lat : array-like
        Latitude (degrees).
    burg_delh : float or array-like
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980).
    ross_num : float or array-like
        Rossby number.
    radius : float, optional
        Planetary radius (m). Default: Earth.
    rot_rate : float, optional
        Planetary rotation rate (rad/s). Default: Earth.
    height : float, optional
        Tropopause height (m). Default: HEIGHT_TROPO.
    delta_h : float, optional
        Fractional horizontal temperature difference. Default: DELTA_H.
    delta_v : float, optional
        Fractional vertical temperature difference. Default: DELTA_V.
    tau : float, optional
        Radiative relaxation timescale (s). Default: 20 days.
    drag_coeff : float, optional
        Surface drag coefficient (m/s). Default: 0.005.

    Returns
    -------
    array-like
        Surface zonal wind (m/s), zero poleward of the cell edge
        ``cell_edge_mean_ro(ross_num, burg_delh)`` in either hemisphere.

    Notes
    -----
    Array inputs broadcast against one another: numpy arrays by position
    (pass ``ross_num[:, np.newaxis]`` for a latitude-by-Rossby-number
    table), DataArrays by dimension name.
    """
    prefac = (
        -25 * rot_rate * radius * height * delta_h / (18 * drag_coeff * tau * delta_v)
    )
    lat_div_lat_ro = lat / cell_edge_mean_ro(ross_num, burg_delh)
    # The circulation, and with it the surface wind, vanishes poleward of
    # the cell edge, where the polynomial would otherwise extrapolate.
    in_cell = abs(lat_div_lat_ro) <= 1
    return cast(
        ArrayLike,
        prefac
        * (burg_delh / ross_num) ** 2
        * (
            lat_div_lat_ro**2
            - (10 / 3) * lat_div_lat_ro**4
            + (7 / 3) * lat_div_lat_ro**6
        )
        * in_cell,
    )


# Solutions for small-angle, linear meridional profile in Ro
def cell_edge_lin_ro_lata0_full(
    burg_delh: float, ross_ascent: float, ross_descent: float
) -> float:
    """Cell edge for the linear-Ro, equatorial-ascent, small-angle case (full solution).

    Solves the quadratic polynomial in latitude-squared for the cell
    edge when the Rossby number varies linearly from ascent to descent.

    Parameters
    ----------
    burg_delh : float
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980).
    ross_ascent : float
        Rossby number at the ascent latitude.
    ross_descent : float
        Rossby number at the descent (cell edge) latitude.

    Returns
    -------
    float
        Cell edge latitude (degrees).
    """
    delro = ross_ascent - ross_descent

    def _term_latd4(ross_ascent: float, delro: float) -> float:
        return ross_ascent**2 / 7 - ross_ascent * delro / 6 + 4 * delro**2 / 81

    def _term_latd2(ross_ascent: float, delro: float) -> float:
        return 2 * ross_ascent / 5 - 2 * delro / 9

    def _term_latd0(burg_delh: float) -> float:
        return -2 * burg_delh / 3

    poly_obj = np.polynomial.Polynomial(
        [
            _term_latd0(burg_delh),
            _term_latd2(ross_ascent, delro),
            _term_latd4(ross_ascent, delro),
        ]
    )
    roots = poly_obj.roots()
    real_roots = roots[np.isclose(roots.imag, 0.0)].real
    # The polynomial is quadratic in latitude-squared with a positive
    # leading and non-positive constant coefficient, so the physical
    # (non-negative) root is the larger of the two real roots.
    if real_roots.size == 0 or real_roots.max() < -1e-12:
        raise ValueError(
            "no non-negative real root for the cell-edge polynomial in "
            f"latitude-squared; got roots {roots}"
        )
    return float(np.rad2deg(max(real_roots.max(), 0.0) ** 0.5))


@overload
def cell_edge_lin_ro_lata0_approx(
    burg_delh: xr.DataArray, ross_ascent: ArrayLike, ross_descent: ArrayLike
) -> xr.DataArray: ...
@overload
def cell_edge_lin_ro_lata0_approx(
    burg_delh: ArrayLike, ross_ascent: xr.DataArray, ross_descent: ArrayLike
) -> xr.DataArray: ...
@overload
def cell_edge_lin_ro_lata0_approx(
    burg_delh: ArrayLike, ross_ascent: ArrayLike, ross_descent: xr.DataArray
) -> xr.DataArray: ...
@overload
def cell_edge_lin_ro_lata0_approx(
    burg_delh: np.ndarray,
    ross_ascent: np.ndarray | Scalar,
    ross_descent: np.ndarray | Scalar,
) -> np.ndarray: ...
@overload
def cell_edge_lin_ro_lata0_approx(
    burg_delh: Scalar, ross_ascent: np.ndarray, ross_descent: np.ndarray | Scalar
) -> np.ndarray: ...
@overload
def cell_edge_lin_ro_lata0_approx(
    burg_delh: Scalar, ross_ascent: Scalar, ross_descent: np.ndarray
) -> np.ndarray: ...
@overload
def cell_edge_lin_ro_lata0_approx(
    burg_delh: Scalar, ross_ascent: Scalar, ross_descent: Scalar
) -> Scalar: ...
def cell_edge_lin_ro_lata0_approx(
    burg_delh: ArrayLike, ross_ascent: ArrayLike, ross_descent: ArrayLike
) -> ArrayLike:
    """Leading-order approximation for cell edge with a linear Rossby number profile.

    Parameters
    ----------
    burg_delh : float or array-like
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980). Positive.
    ross_ascent : float or array-like
        Rossby number at the ascent latitude, positive.
    ross_descent : float or array-like
        Rossby number at the descent (cell edge) latitude, positive.

    Returns
    -------
    float or array-like
        Approximate cell edge latitude (degrees), broadcast over the inputs:
        numpy arrays by position, DataArrays by dimension name.  NaN where
        the argument of the square root is negative.

    See Also
    --------
    cell_edge_lin_ro_lata0_full : Full (non-approximate) solution.
    """
    delta_ross = ross_ascent - ross_descent
    # Float literals, so that a Python list raises instead of being repeated.
    return cast(
        ArrayLike,
        np.rad2deg(np.sqrt(15.0 * burg_delh / (9.0 * ross_ascent - 5.0 * delta_ross))),
    )


def eq_pot_temp_lin_ro_lata0_small_ang(
    burg_delh: float,
    ross_ascent: float,
    ross_descent: float,
    delta_h: float = DELTA_H,
    theta_ref: float = THETA_REF,
) -> float:
    """Equatorial potential temperature for the small-angle, linear-Ro, equal-area case.

    Parameters
    ----------
    burg_delh : float
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980).
    ross_ascent : float
        Rossby number at the ascent latitude.
    ross_descent : float
        Rossby number at the descent (cell edge) latitude.
    delta_h : float, optional
        Fractional horizontal temperature difference. Default: DELTA_H.
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.

    Returns
    -------
    float
        Equatorial potential temperature (K).
    """
    delro = ross_ascent - ross_descent
    burg_num = burg_delh / delta_h
    latd2 = (
        np.deg2rad(cell_edge_lin_ro_lata0_full(burg_delh, ross_ascent, ross_descent))
        ** 2
    )
    return float(
        theta_ref
        * (
            1
            + delta_h / 3
            - latd2
            * (
                delta_h
                + latd2
                / burg_num
                * (
                    4 * delro / 15
                    - ross_ascent / 2
                    + (
                        -(ross_ascent**2) / 6
                        + 4 * ross_ascent * delro / 21
                        - (delro**2) / 18
                    )
                    * latd2
                )
            )
        )
    )


def pot_temp_lin_ro_eq_area(
    lat: ArrayLike,
    burg_delh: float,
    ross_ascent: float,
    ross_descent: float,
    delta_h: float = DELTA_H,
    theta_ref: float = THETA_REF,
) -> ArrayLike:
    """Potential temperature profile for the linear-Ro, small-angle, equal-area case.

    Combines the equatorial temperature and cell edge solutions to compute
    the full meridional potential temperature profile.

    Parameters
    ----------
    lat : array-like
        Latitude (degrees).
    burg_delh : float
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980).
    ross_ascent : float
        Rossby number at the ascent latitude.
    ross_descent : float
        Rossby number at the descent (cell edge) latitude.
    delta_h : float, optional
        Fractional horizontal temperature difference. Default: DELTA_H.
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.

    Returns
    -------
    array-like
        Potential temperature at each latitude (K).

    Notes
    -----
    The profile shape is computed with the Burger number implied by the
    given ``burg_delh``, namely ``burg_delh / delta_h``, so that it is
    consistent with the cell edge and equatorial temperature (which are
    parameterized by ``burg_delh``).  This function formerly accepted
    planetary parameters that set an independent (and generally
    inconsistent) Burger number for the profile shape.
    """
    pot_temp_eq = eq_pot_temp_lin_ro_lata0_small_ang(
        burg_delh=burg_delh,
        ross_ascent=ross_ascent,
        ross_descent=ross_descent,
        delta_h=delta_h,
        theta_ref=theta_ref,
    )
    lat_descent = cell_edge_lin_ro_lata0_full(
        burg_delh=burg_delh,
        ross_ascent=ross_ascent,
        ross_descent=ross_descent,
    )
    return pot_temp_lin_ro_lata0_small_ang(
        lat=lat,
        lat_descent=lat_descent,
        ross_ascent=ross_ascent,
        ross_descent=ross_descent,
        pot_temp_lat0=pot_temp_eq,
        theta_ref=theta_ref,
        burg_num=burg_delh / delta_h,
    )


class CellEdgeError(RuntimeError):
    """An equal-area solve found a root whose edges do not bound two cells.

    Raised by the numerical equal-area solvers when the four equations are
    solved to within the residual tolerance, but an edge lies at or beyond
    a pole, the shared edge does not lie between the two poleward edges, or
    a cell is narrower than the minimum width and a re-solve does not
    confirm it (see the solvers' ``min_cell_width``).

    Two roots of this kind solve the equations exactly.  In the
    no-circulation state, all three edges lie at one latitude and the
    inner-edge temperature equals the RCE temperature there.  In a vanished
    cell, one poleward edge lies at the shared edge, the inner-edge
    temperature again equals the RCE temperature there, and the other cell
    satisfies its two equations alone.  The vanished-cell root solves the
    equations at any heating maximum, beside the two-cell root while that
    exists, so this error means that the solver found that root from the
    guess given, not that there is no two-cell root.  In continuation in
    the heating maximum, a guess extrapolated from the last two roots
    recovers the two-cell root where there is one.  At a thermal Rossby
    number of 0.05, in the four models with a two-cell continuation
    measured (puffins PR #156), the two-cell solution ends where the summer
    cell's width goes to zero continuously, as the shared edge reaches the
    heating maximum.

    It subclasses RuntimeError, which the solvers raise for a numerical
    failure, so ``except RuntimeError`` catches both, and continuation code
    can catch this one alone.

    Attributes
    ----------
    x : numpy.ndarray of length 4
        The root, laid out as the solver's return value.
    """

    def __init__(self, message: str, x: np.ndarray) -> None:
        super().__init__(message)
        self.x = x


# Defaults of the solvers' resid_tol (K) and min_cell_width (degrees).
_RESID_TOL = 1e-3
_MIN_CELL_WIDTH = 0.5
# A root with one cell narrower than min_cell_width is re-solved from itself
# with this xtol, and kept if no edge moves by more than this fraction of
# that cell's width and the cell stays at least this many degrees wide.
# _checked_root_solve's docstring gives the measurements behind them.
_RESOLVE_XTOL = 1e-14
_RESOLVE_MAX_SHIFT = 0.1
_RESOLVE_MIN_WIDTH = 1e-3


def _residuals_within_tol(
    x: np.ndarray, fun: np.ndarray, resid_tol: float, min_cell_width: float
) -> tuple[bool, np.ndarray, np.ndarray]:
    """The residual check of ``_checked_root_solve``.

    Returns whether the root is finite and every scaled residual is within
    ``resid_tol``, the absolute residuals, and the two cells' widths in
    sin(latitude) as floored.  The floor of each is the width in
    sin(latitude) of a cell ``min_cell_width`` degrees wide that starts at
    the shared edge and extends toward that cell.
    """
    resid = np.abs(np.asarray(fun, dtype=float))
    # A NaN root or residual must fail, and some NumPy builds warn on
    # comparing NaN.
    with np.errstate(invalid="ignore"):
        sinlat_1 = np.clip(x[1], -1.0, 1.0)
        lat_1 = np.rad2deg(np.arcsin(sinlat_1))
        toward_cell = np.sign(x[[0, 2]] - x[1])
        floor = np.abs(
            np.sin(np.deg2rad(lat_1 + toward_cell * min_cell_width)) - sinlat_1
        )
        widths_sin = np.maximum(np.abs(x[[0, 2]] - x[1]), floor)
        # Compared with resid_tol times the width rather than divided by
        # it, so that a zero width, allowed when min_cell_width is 0,
        # passes a zero integral.
        within = bool(
            np.all(resid[:2] <= resid_tol)
            and np.all(resid[2:] <= resid_tol * widths_sin)
        )
    return bool(np.isfinite(x).all()) and within, resid, widths_sin


def _cell_widths(x: np.ndarray, orientation: float) -> np.ndarray:
    """Widths (degrees) of the two cells, positive in the guess's order."""
    return cast(np.ndarray, orientation * np.diff(np.rad2deg(np.arcsin(x[:3]))))


def _confirm_narrow_cell(
    func: Callable[..., np.ndarray],
    x: np.ndarray,
    args: tuple,
    orientation: float,
    resid_tol: float,
    min_cell_width: float,
    message: str,
) -> np.ndarray:
    """Re-solve a root with one narrow cell; return the re-solved root if it
    confirms that cell, else raise CellEdgeError with ``message``."""
    narrowest = float(_cell_widths(x, orientation).min())
    try:
        sol = scipy.optimize.root(func, x, args=args, options={"xtol": _RESOLVE_XTOL})
    except (ValueError, ArithmeticError) as err:
        raise CellEdgeError(
            f"{message}; re-solving it raised {type(err).__name__}: {err}", x
        ) from err
    x_new = np.asarray(sol.x, dtype=float)
    within_tol, _, _ = _residuals_within_tol(x_new, sol.fun, resid_tol, min_cell_width)
    if not (within_tol and np.all(np.abs(x_new[:3]) < 1)):
        raise CellEdgeError(
            f"{message}; re-solving it gave {x_new}, which fails the residual "
            "or pole check",
            x,
        )
    widths_new = _cell_widths(x_new, orientation)
    lat, lat_new = (np.rad2deg(np.arcsin(v[:3])) for v in (x, x_new))
    shift = float(np.max(np.abs(lat_new - lat)))
    if (
        shift <= _RESOLVE_MAX_SHIFT * narrowest
        and widths_new.min() >= _RESOLVE_MIN_WIDTH
        and widths_new.max() >= min_cell_width
    ):
        return x_new
    raise CellEdgeError(
        f"{message}; re-solving it with xtol {_RESOLVE_XTOL:g} moved its edges "
        f"by up to {shift:.3g} degrees, to {lat_new} degrees, which does not "
        f"confirm a cell {narrowest:.3g} degrees wide",
        x_new,
    )


def _checked_root_solve(
    func: Callable[..., np.ndarray],
    init_guess: Sequence[float] | np.ndarray,
    args: tuple,
    resid_tol: float = _RESID_TOL,
    min_cell_width: float = _MIN_CELL_WIDTH,
) -> np.ndarray:
    """Solve the equal-area system func(x, *args) = 0 and check the root.

    ``x`` is [sin(lat_a), sin(lat_1), sin(lat_b), T_1]: the sines of one
    poleward edge, the shared edge and the other poleward edge, and the
    temperature at the shared edge.  ``func`` returns the four residuals
    [continuity at lat_a, continuity at lat_b, integral over cell a,
    integral over cell b].  Each continuity residual is the circulation's
    temperature minus the RCE temperature at a poleward edge, in K.  Each
    integral residual is the integral of that difference over sin(latitude)
    across a cell, in K times sin(latitude).

    scipy's success flag alone does not establish a root: it is sometimes
    set for the initial guess returned unchanged.  So the residuals are
    checked against ``resid_tol``.  Dividing an integral residual by its
    cell's width in sin(latitude) gives the area-weighted mean over the cell
    of the temperature difference, in K, which is also the error in T_1
    that the integral alone implies.  The width is floored at that of a
    cell ``min_cell_width`` wide at the shared edge, extending toward the
    cell.  Without the floor, the division amplifies the rounding error of
    a converged root with a vanished cell, which then fails the residual
    check where it should fail the edge check.  The floor is taken at the
    shared edge, not the equator, because a cell's width in sin(latitude)
    shrinks as cos(latitude) toward the pole.

    The edges must bound two cells in the order of the initial guess:
    increasing latitude if init_guess[2] >= init_guess[0], decreasing
    otherwise.  The equations are symmetric under exchanging the two
    poleward edges, so either order solves the same model.

    A root with one cell narrower than ``min_cell_width`` is not rejected
    outright, because at small thermal Rossby numbers the two-cell solution
    narrows continuously to zero width at the end of the branch, through
    genuine roots with arbitrarily narrow cells.  It is re-solved from
    itself with xtol ``_RESOLVE_XTOL``, and the re-solved root is returned
    if it passes the residual and pole checks, its other cell is still at
    least ``min_cell_width`` wide, its narrow cell at least
    ``_RESOLVE_MIN_WIDTH`` degrees wide, and no edge moved by more than
    ``_RESOLVE_MAX_SHIFT`` times the narrow cell's width.  scipy's success
    flag for the re-solve is not used: at 55 of the 135 genuine two-cell
    roots below, it reported an xtol it cannot reach or a lack of progress.

    The thresholds come from measurement (puffins PR #156).  Over 135
    two-cell roots with a cell narrower than 0.5 degrees, found by
    continuation in the heating maximum for the LH88 and CQE models and
    both fixed-tropopause-temperature models, the re-solve moved no edge by
    more than 0.003 of the narrow cell's width for cells at least 0.1 degrees
    wide, and by up to 0.25 of it for cells 0.001 to 0.01 degrees wide.  In
    the sweep of puffins issue #120 and a second sweep of LH88, a root that
    only approximates a vanished cell collapsed toward it under the
    re-solve, moving its edges by 0.23 or more of the cell's width, for all
    18 such roots with cells 1e-4 to 0.01 degrees wide.  The vanished-cell
    root itself is exact, so the re-solve leaves it in place; the widest
    such root in those sweeps was 5.6e-6 degrees wide, far below the
    ``_RESOLVE_MIN_WIDTH`` floor.  Of the 202 roots in those sweeps with
    both cells narrower than ``min_cell_width``, which is the
    no-circulation state, the re-solve left 42 in place, 21 of them wider
    than the floor and up to 0.01 degrees wide, so such a root is not
    re-solved.  With these thresholds the re-solve keeps 107 of the 135
    two-cell roots; the 28 it rejects all lie within 0.26 degrees of
    heating maximum of the last branch point the continuation found.

    Raises RuntimeError if evaluating the residuals raises ValueError or
    ArithmeticError (as scipy's brentq does on meeting a NaN), if scipy
    reports non-convergence, or if the root is not finite or any scaled
    residual exceeds ``resid_tol``.  Raises CellEdgeError, a RuntimeError
    subclass, if an edge lies at or beyond a pole, the edges are not in the
    order of the initial guess, or a cell is narrower than
    ``min_cell_width`` and the re-solve does not confirm it.
    """
    guess = np.asarray(init_guess, dtype=float).ravel()
    if guess.size != 4:
        raise ValueError(
            f"init_guess must have 4 elements; got shape {np.shape(init_guess)}"
        )
    if not 0 < resid_tol < np.inf:
        raise ValueError(f"resid_tol must be positive and finite; got {resid_tol}")
    if not 0 <= min_cell_width < np.inf:
        raise ValueError(
            f"min_cell_width must be non-negative and finite; got {min_cell_width}"
        )
    try:
        sol = scipy.optimize.root(func, init_guess, args=args)
    except (ValueError, ArithmeticError) as err:
        raise RuntimeError(
            f"equal-area solver failed: evaluating the residuals raised "
            f"{type(err).__name__}: {err}"
        ) from err
    if not sol.success:
        raise RuntimeError(f"equal-area solver did not converge: {sol.message}")
    x = np.asarray(sol.x, dtype=float)
    within_tol, resid, widths_sin = _residuals_within_tol(
        x, sol.fun, resid_tol, min_cell_width
    )
    if not within_tol:
        raise RuntimeError(
            "equal-area solver did not converge: scipy reported success, but "
            f"a residual exceeds resid_tol = {resid_tol:g} K at the root {x}: "
            f"continuity residuals {resid[:2]} K, energy-integral residuals "
            f"{resid[2:]} K over cells {widths_sin} wide in sin(latitude)"
        )
    if not np.all(np.abs(x[:3]) < 1):
        raise CellEdgeError(
            f"equal-area root has an edge at or beyond a pole: sin(lat) = {x[:3]}",
            x,
        )
    orientation = 1.0 if guess[2] >= guess[0] else -1.0
    widths = _cell_widths(x, orientation)
    if np.all(widths >= min_cell_width):
        return x
    order = "increasing" if orientation > 0 else "decreasing"
    message = (
        "equal-area root does not bound two cells, each at least "
        f"{min_cell_width:g} degrees wide with edges in {order} latitude as "
        f"in the initial guess: edges at {np.rad2deg(np.arcsin(x[:3]))} degrees"
    )
    if widths.max() < min_cell_width or widths.min() < _RESOLVE_MIN_WIDTH:
        raise CellEdgeError(message, x)
    return _confirm_narrow_cell(
        func, x, args, orientation, resid_tol, min_cell_width, message
    )


# Original Lindzen and Hou 1988.
def _theta_hat_amc_lh88(
    sinlat: float,
    sinlat_1: float,
    theta_hat_1: float,
    theta_ref: float,
    del_h_over_ro: float,
) -> float:
    """Lindzen and Hou 1988 Eq. 7."""
    return theta_hat_1 - 0.5 * theta_ref * del_h_over_ro * (
        sinlat**2 - sinlat_1**2
    ) ** 2 / (1 - sinlat**2)


def _theta_hat_rce_lh88(
    sinlat: float, sinlat_0: float, theta_ref: float, delta_h: float
) -> float:
    """Lindzen and Hou 1988 Eq. 1b."""
    return theta_ref * (1 + delta_h / 3.0 - delta_h * (sinlat - sinlat_0) ** 2)


def _lh88_amc_rce_theta_hat_diff(
    sinlat: float,
    sinlat_0: float,
    sinlat_1: float,
    theta_hat_1: float,
    theta_ref: float,
    delta_h: float,
    burg_delh: float,
) -> float:
    """Difference between AMC and RCE depth-averaged potential temperatures.

    At the cell edges, this difference is zero by construction.

    """
    return _theta_hat_amc_lh88(
        sinlat, sinlat_1, theta_hat_1, theta_ref, delta_h / burg_delh
    ) - _theta_hat_rce_lh88(sinlat, sinlat_0, theta_ref, delta_h)


def _lh88_cons_energy_integral(
    sinlat_edge: float,
    sinlat_0: float,
    sinlat_1: float,
    theta_hat_1: float,
    theta_ref: float,
    delta_h: float,
    burg_delh: float,
) -> float:
    return float(
        scipy.integrate.quad(
            _lh88_amc_rce_theta_hat_diff,
            sinlat_1,
            sinlat_edge,
            args=(sinlat_0, sinlat_1, theta_hat_1, theta_ref, delta_h, burg_delh),
        )[0]
    )


def _lh88_model(
    x: np.ndarray,
    sinlat_0: float,
    theta_ref: float,
    delta_h: float,
    burg_delh: float,
) -> np.ndarray:
    """Matrix representation of the Lindzen-Hou 1988 equal-area model.

    Parameters
    ----------
    x : length-4 array
        Values correspond, in order, to:

        - $\\sin\varphi_w$: sine of the poleward edge of the winter cell
        - $\\sin\varphi_1$: sine of the cells' shared inner edge
        - $\\sin\varphi_s$: sine of the poleward edge of the summer cell
        - $\theta_hat_1$: potential temperature at the cells' shared inner edge

    sinlat_0 : sine of latitude of the prescribed heating maximum
    theta_ref : the reference potential temperature ($\theta_hat_0$ in LH88)
    delta_h : the prescribed fractional horizontal temperature difference
    burg_delh : the planetary Burger number times delta_h, g H delta_h /
        (Omega a)^2, which is the thermal Rossby number of Held and Hou (1980)

    """
    sinlat_south, sinlat_1, sinlat_north, theta_hat_1 = x
    args = (sinlat_0, sinlat_1, theta_hat_1, theta_ref, delta_h, burg_delh)
    x0 = _lh88_amc_rce_theta_hat_diff(sinlat_south, *args)
    x1 = _lh88_amc_rce_theta_hat_diff(sinlat_north, *args)
    x2 = _lh88_cons_energy_integral(sinlat_south, *args)
    x3 = _lh88_cons_energy_integral(sinlat_north, *args)
    return np.array([x0, x1, x2, x3])


def equal_area_lh88(
    init_guess: Sequence[float] | np.ndarray,
    sinlat_0: float,
    theta_ref: float = THETA_REF,
    delta_h: float = DELTA_H,
    burg_delh: float = 0.15,
    *,
    resid_tol: float = _RESID_TOL,
    min_cell_width: float = _MIN_CELL_WIDTH,
) -> np.ndarray:
    """Solve the Lindzen-Hou 1988 equal-area model numerically.

    Finds the winter cell edge, shared inner edge, summer cell edge,
    and inner-edge potential temperature by solving the system of four
    equal-area constraints.

    Parameters
    ----------
    init_guess : array-like of length 4
        Initial guess for [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_hat_1].
    sinlat_0 : float
        Sine of the latitude of maximum heating.
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.
    delta_h : float, optional
        Fractional horizontal temperature difference. Default: DELTA_H.
    burg_delh : float, optional
        Planetary Burger number times delta_h, g H delta_h / (Omega a)^2:
        the thermal Rossby number of Held and Hou (1980). Default: 0.15.
    resid_tol : float, optional, keyword only
        Largest accepted residual (K).  The two continuity residuals are
        the circulation's minus the RCE depth-averaged potential
        temperature at each poleward edge.  Each energy-integral residual
        is divided by its cell's width in sin(latitude), floored at that of
        a cell min_cell_width wide at the shared edge, which makes it the
        area-weighted mean of that difference over the cell.  Default:
        1e-3.
    min_cell_width : float, optional, keyword only
        Narrowest cell accepted without a re-solve (degrees latitude).  A
        root with one cell narrower than this and the other wider is
        re-solved from itself with a tight tolerance, and the re-solved
        root is returned if it passes every other check, no edge moved by
        more than a tenth of the narrow cell's width, and that cell is at
        least 0.001 degrees wide.  Default: 0.5.

    Returns
    -------
    numpy.ndarray of length 4
        Solution array: [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_hat_1].

    Raises
    ------
    RuntimeError
        If the solve fails: scipy reports non-convergence, the largest
        residual exceeds ``resid_tol``, or evaluating the residuals raises
        ValueError or ArithmeticError.
    CellEdgeError
        A RuntimeError subclass, if the root solves the equations but its
        edges do not bound two cells: an edge at or beyond a pole, the
        edges not in the latitude order of ``init_guess``, or a cell
        narrower than ``min_cell_width`` that the re-solve does not
        confirm.  The no-circulation state, all three edges at one
        latitude, is such a root.

    References
    ----------
    .. [1] Lindzen, R. S. & Hou, A. Y. (1988). J. Atmos. Sci., 45,
       2416-2427.
    """
    return _checked_root_solve(
        _lh88_model,
        init_guess,
        (sinlat_0, theta_ref, delta_h, burg_delh),
        resid_tol=resid_tol,
        min_cell_width=min_cell_width,
    )


# Modified LH88: fixed lapse rate and tropopause temperature.
def _lh88_amc_rce_theta_diff_fixed_tt(
    sinlat: float,
    sinlat_0: float,
    sinlat_1: float,
    temp_sfc_1: float,
    theta_ref: float,
    delta_h: float,
    gamma: float,
    dtheta_dts: float,
    temp_tropo: float,
    rot_rate: float,
    radius: float,
    c_p: float,
) -> float:
    """Difference between AMC and RCE wind in Lindzen and Hou 1988 model,
    but assuming that the tropopause temperature is fixed, rather than
    the standard Boussinesq assumption that tropopause height is fixed.

    """
    theta_avg_amc = pot_temp_avg_amc_fixed_tt_bouss(
        sin2deg(sinlat),
        sin2deg(sinlat_1),
        temp_sfc_1,
        theta_ref=theta_ref,
        gamma=gamma,
        dtheta_dts=dtheta_dts,
        temp_tropo=temp_tropo,
        rot_rate=rot_rate,
        radius=radius,
        c_p=c_p,
    )
    theta_avg_rce = pot_temp_rce_lh88(
        sin2deg(sinlat),
        sin2deg(sinlat_0),
        z=0.5,
        theta_ref=theta_ref,
        height=1.0,
        delta_h=delta_h,
    )
    return float(theta_avg_amc - theta_avg_rce)


def _lh88_cons_energy_integral_fixed_tt(
    sinlat_edge: float,
    sinlat_0: float,
    sinlat_1: float,
    temp_sfc_1: float,
    theta_ref: float,
    delta_h: float,
    gamma: float,
    dtheta_dts: float,
    temp_tropo: float,
    rot_rate: float,
    radius: float,
    c_p: float,
) -> float:
    return float(
        scipy.integrate.quad(
            _lh88_amc_rce_theta_diff_fixed_tt,
            sinlat_1,
            sinlat_edge,
            args=(
                sinlat_0,
                sinlat_1,
                temp_sfc_1,
                theta_ref,
                delta_h,
                gamma,
                dtheta_dts,
                temp_tropo,
                rot_rate,
                radius,
                c_p,
            ),
        )[0]
    )


def _lh88_model_fixed_tt(
    x: np.ndarray,
    sinlat_0: float,
    theta_ref: float,
    delta_h: float,
    gamma: float,
    dtheta_dts: float,
    temp_tropo: float,
    rot_rate: float,
    radius: float,
    c_p: float,
) -> np.ndarray:
    """LH88 equal area, assuming fixed lapse rate and tropopause temperature.

    Parameters
    ----------
    x : length-4 array
        Values correspond, in order, to:

        - $\\sin\varphi_w$: sine of the poleward edge of the winter cell
        - $\\sin\varphi_1$: sine of the cells' shared inner edge
        - $\\sin\varphi_s$: sine of the poleward edge of the summer cell
        - $T_{s1}$: surface temperature at the cells' shared inner edge

    sinlat_0 : sine of latitude of the prescribed heating maximum
    theta_ref : the reference potential temperature ($\theta_0$ in LH88)
    delta_h : the prescribed fractional horizontal temperature difference
    gamma : this times dry adiabatic lapse rate gives the actual lapse rate
    dtheta_dts : Approximation to d(\\hat\theta)/d(T_sfc)
    temp_tropo : tropopause temperature
    rot_rate, radius : planetary rotation rate and planetary radius
    c_p : specific heat of dry air at constant pressure

    """
    sinlat_south, sinlat_1, sinlat_north, temp_sfc_1 = x
    args = (
        sinlat_0,
        sinlat_1,
        temp_sfc_1,
        theta_ref,
        delta_h,
        gamma,
        dtheta_dts,
        temp_tropo,
        rot_rate,
        radius,
        c_p,
    )
    x0 = _lh88_amc_rce_theta_diff_fixed_tt(sinlat_south, *args)
    x1 = _lh88_amc_rce_theta_diff_fixed_tt(sinlat_north, *args)
    x2 = _lh88_cons_energy_integral_fixed_tt(sinlat_south, *args)
    x3 = _lh88_cons_energy_integral_fixed_tt(sinlat_north, *args)
    return np.array([x0, x1, x2, x3])


def equal_area_lh88_fixed_temp_tropo(
    init_guess: Sequence[float] | np.ndarray,
    sinlat_0: float,
    theta_ref: float = THETA_REF,
    delta_h: float = DELTA_H,
    gamma: float = 1.0,
    dtheta_dts: float = 1.0,
    temp_tropo: float = TEMP_TROPO,
    rot_rate: float = ROT_RATE_EARTH,
    radius: float = RAD_EARTH,
    c_p: float = C_P,
    *,
    resid_tol: float = _RESID_TOL,
    min_cell_width: float = _MIN_CELL_WIDTH,
) -> np.ndarray:
    """Solve the LH88 equal-area model with fixed tropopause temperature.

    Variant of the Lindzen-Hou 1988 model that assumes a fixed lapse rate
    and tropopause temperature rather than the standard Boussinesq
    assumption of fixed tropopause height.

    Parameters
    ----------
    init_guess : array-like of length 4
        Initial guess for [sin(lat_winter), sin(lat_1), sin(lat_summer),
        T_sfc_1].
    sinlat_0 : float
        Sine of the latitude of maximum heating.
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.
    delta_h : float, optional
        Fractional horizontal temperature difference. Default: DELTA_H.
    gamma : float, optional
        Ratio of actual lapse rate to dry adiabatic. Default: 1.0.
    dtheta_dts : float, optional
        Approximation to d(theta_hat)/d(T_sfc). Default: 1.0.
    temp_tropo : float, optional
        Tropopause temperature (K). Default: TEMP_TROPO.
    rot_rate : float, optional
        Planetary rotation rate (rad/s). Default: Earth.
    radius : float, optional
        Planetary radius (m). Default: Earth.
    c_p : float, optional
        Specific heat at constant pressure (J/kg/K). Default: C_P.
    resid_tol : float, optional, keyword only
        Largest accepted residual (K).  The two continuity residuals are
        the circulation's minus the RCE depth-averaged potential
        temperature at each poleward edge.  Each energy-integral residual
        is divided by its cell's width in sin(latitude), floored at that of
        a cell min_cell_width wide at the shared edge, which makes it the
        area-weighted mean of that difference over the cell.  Default:
        1e-3.
    min_cell_width : float, optional, keyword only
        Narrowest cell accepted without a re-solve (degrees latitude).  A
        root with one cell narrower than this and the other wider is
        re-solved from itself with a tight tolerance, and the re-solved
        root is returned if it passes every other check, no edge moved by
        more than a tenth of the narrow cell's width, and that cell is at
        least 0.001 degrees wide.  Default: 0.5.

    Returns
    -------
    numpy.ndarray of length 4
        Solution array: [sin(lat_winter), sin(lat_1), sin(lat_summer),
        T_sfc_1].

    Raises
    ------
    RuntimeError
        If the solve fails: scipy reports non-convergence, the largest
        residual exceeds ``resid_tol``, or evaluating the residuals raises
        ValueError or ArithmeticError.
    CellEdgeError
        A RuntimeError subclass, if the root solves the equations but its
        edges do not bound two cells: an edge at or beyond a pole, the
        edges not in the latitude order of ``init_guess``, or a cell
        narrower than ``min_cell_width`` that the re-solve does not
        confirm.  The no-circulation state, all three edges at one
        latitude, is such a root.
    """
    return _checked_root_solve(
        _lh88_model_fixed_tt,
        init_guess,
        (
            sinlat_0,
            theta_ref,
            delta_h,
            gamma,
            dtheta_dts,
            temp_tropo,
            rot_rate,
            radius,
            c_p,
        ),
        resid_tol=resid_tol,
        min_cell_width=min_cell_width,
    )


# Boussinesq, generic RCE field (rather than that from Lindzen and Hou 1988)
def _amc_rce_theta_diff_bouss(
    sinlat: float,
    sinlat_1: float,
    theta_1: float,
    theta_ref: float,
    del_h_over_ro: float,
    _theta_rce_func: Callable[[float], float],
) -> float:
    """Difference between AMC and RCE wind for a generic RCE wind field

    At the cell edges, this difference is zero by construction.

    """
    return _theta_hat_amc_lh88(
        sinlat, sinlat_1, theta_1, theta_ref, del_h_over_ro
    ) - _theta_rce_func(sinlat)


def _cons_energy_integral_bouss(
    sinlat_edge: float,
    sinlat_1: float,
    theta_1: float,
    theta_ref: float,
    del_h_over_ro: float,
    _theta_rce_func: Callable[[float], float],
) -> float:
    return float(
        scipy.integrate.quad(
            _amc_rce_theta_diff_bouss,
            sinlat_1,
            sinlat_edge,
            args=(sinlat_1, theta_1, theta_ref, del_h_over_ro, _theta_rce_func),
        )[0]
    )


def _equal_area_model_bouss(
    x: np.ndarray,
    theta_ref: float,
    del_h_over_ro: float,
    _theta_rce_func: Callable[[float], float],
) -> np.ndarray:
    """Matrix representation of the equal area model for any given RCE field

    Parameters
    ----------
    x : length-4 array
        Values correspond, in order, to:

        - $\\sin\varphi_w$: sine of the poleward edge of the winter cell
        - $\\sin\varphi_1$: sine of the cells' shared inner edge
        - $\\sin\varphi_s$: sine of the poleward edge of the summer cell
        - $\theta_1$: potential temperature at the cells' shared inner edge

    theta_ref : the reference potential temperature ($\theta_0$ in LH88)
    del_h_over_ro : equal to Omega^2 a^2 / (gH)

    """
    sinlat_south, sinlat_1, sinlat_north, theta_1 = x
    args = (sinlat_1, theta_1, theta_ref, del_h_over_ro, _theta_rce_func)
    x0 = _amc_rce_theta_diff_bouss(sinlat_south, *args)
    x1 = _amc_rce_theta_diff_bouss(sinlat_north, *args)
    x2 = _cons_energy_integral_bouss(sinlat_south, *args)
    x3 = _cons_energy_integral_bouss(sinlat_north, *args)
    return np.array([x0, x1, x2, x3])


def equal_area_bouss(
    init_guess: Sequence[float] | np.ndarray,
    theta_ref: float,
    del_h_over_ro: float,
    _theta_rce_func: Callable[[float], float],
    *,
    resid_tol: float = _RESID_TOL,
    min_cell_width: float = _MIN_CELL_WIDTH,
) -> np.ndarray:
    """Boussinesq equal-area model for arbitrary RCE potential temperatures.

    Solves the equal-area constraint system for the Boussinesq case with
    a user-supplied RCE potential temperature function.  The circulation
    temperature field is the angular-momentum-conserving (Ro = 1) one.
    To solve the fixed-Ro generalization in the small-angle limit,
    multiply ``del_h_over_ro`` by Ro (the small-angle fixed-Ro field is
    the AMC field scaled by Ro); note this scaling is NOT exact at full
    angle, where the fixed-Ro gradient-balanced field has a different
    functional form.  ``equal_area_unif_ro_bouss`` solves the full-angle
    fixed-Ro problem exactly.

    Parameters
    ----------
    init_guess : array-like of length 4
        Initial guess for [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_1].
    theta_ref : float
        Reference potential temperature (K).
    del_h_over_ro : float
        Ratio of delta_h to ``burg_delh``, the planetary Burger number times
        delta_h, so equal to Omega^2 a^2 / (gH).
    _theta_rce_func : callable
        Function of sin(latitude) returning the RCE depth-averaged
        potential temperature.
    resid_tol : float, optional, keyword only
        Largest accepted residual (K).  The two continuity residuals are
        the circulation's minus the RCE depth-averaged potential
        temperature at each poleward edge.  Each energy-integral residual
        is divided by its cell's width in sin(latitude), floored at that of
        a cell min_cell_width wide at the shared edge, which makes it the
        area-weighted mean of that difference over the cell.  Default:
        1e-3.
    min_cell_width : float, optional, keyword only
        Narrowest cell accepted without a re-solve (degrees latitude).  A
        root with one cell narrower than this and the other wider is
        re-solved from itself with a tight tolerance, and the re-solved
        root is returned if it passes every other check, no edge moved by
        more than a tenth of the narrow cell's width, and that cell is at
        least 0.001 degrees wide.  Default: 0.5.

    Returns
    -------
    numpy.ndarray of length 4
        Solution array: [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_1].

    Raises
    ------
    RuntimeError
        If the solve fails: scipy reports non-convergence, the largest
        residual exceeds ``resid_tol``, or evaluating the residuals raises
        ValueError or ArithmeticError, as from ``_theta_rce_func`` at an
        iterate outside its domain.
    CellEdgeError
        A RuntimeError subclass, if the root solves the equations but its
        edges do not bound two cells: an edge at or beyond a pole, the
        edges not in the latitude order of ``init_guess``, or a cell
        narrower than ``min_cell_width`` that the re-solve does not
        confirm.  The no-circulation state, all three edges at one
        latitude, is such a root.
    """
    return _checked_root_solve(
        _equal_area_model_bouss,
        init_guess,
        (theta_ref, del_h_over_ro, _theta_rce_func),
        resid_tol=resid_tol,
        min_cell_width=min_cell_width,
    )


# Boussinesq, uniform Rossby number at full angle, generic RCE field
def _theta_hat_unif_ro_bouss(
    sinlat: float,
    sinlat_1: float,
    theta_1: float,
    theta_ref: float,
    ross_num: float,
    burg_num: float,
) -> float:
    """Depth-averaged potential temperature balancing the uniform-Ro wind.

    The full-angle field of ``grad_bal.pot_temp_avg_unif_ro``, equal to
    ``theta_1`` at ``sinlat_1``, computed from sin(latitude) directly rather
    than through degrees.  Through degrees, ``arcsin`` makes the field NaN
    wherever the root solver's trial step passes a pole, which ends the
    solve; here the log term takes the magnitude of its argument, so the
    field stays finite there, and ``_checked_root_solve`` still rejects any
    root with an edge at or beyond a pole.  cos(lat)**2 is computed as
    ``(1 - sin) * (1 + sin)``, which keeps its precision near the poles.
    """
    cos2 = (1 - sinlat) * (1 + sinlat)
    cos2_a = (1 - sinlat_1) * (1 + sinlat_1)
    ratio = cos2_a / cos2
    return float(
        theta_1
        - theta_ref
        * 0.5
        * ross_num
        / burg_num
        * (
            (2 - ross_num) * cos2
            + cos2_a
            * (2 * (1 - ross_num) * np.log(np.abs(ratio)) + ross_num * ratio - 2)
        )
    )


def _unif_ro_rce_theta_diff_bouss(
    sinlat: float,
    sinlat_1: float,
    theta_1: float,
    theta_ref: float,
    ross_num: float,
    burg_num: float,
    theta_rce_func: Callable[[float], float],
) -> float:
    """Difference between uniform-Ro and RCE depth-averaged potential temperatures.

    At the cell edges, this difference is zero by construction.

    """
    return _theta_hat_unif_ro_bouss(
        sinlat, sinlat_1, theta_1, theta_ref, ross_num, burg_num
    ) - float(theta_rce_func(sinlat))


def _cons_energy_integral_unif_ro_bouss(
    sinlat_edge: float,
    sinlat_1: float,
    theta_1: float,
    theta_ref: float,
    ross_num: float,
    burg_num: float,
    theta_rce_func: Callable[[float], float],
) -> float:
    return float(
        scipy.integrate.quad(
            _unif_ro_rce_theta_diff_bouss,
            sinlat_1,
            sinlat_edge,
            args=(sinlat_1, theta_1, theta_ref, ross_num, burg_num, theta_rce_func),
        )[0]
    )


def _equal_area_model_unif_ro_bouss(
    x: np.ndarray,
    theta_ref: float,
    ross_num: float,
    burg_num: float,
    theta_rce_func: Callable[[float], float],
) -> np.ndarray:
    """Matrix representation of the full-angle uniform-Ro equal-area model.

    Parameters
    ----------
    x : length-4 array
        Values correspond, in order, to:

        - $\\sin\varphi_w$: sine of the poleward edge of the winter cell
        - $\\sin\varphi_1$: sine of the cells' shared inner edge
        - $\\sin\varphi_s$: sine of the poleward edge of the summer cell
        - $\theta_1$: potential temperature at the cells' shared inner edge

    """
    sinlat_south, sinlat_1, sinlat_north, theta_1 = x
    args = (sinlat_1, theta_1, theta_ref, ross_num, burg_num, theta_rce_func)
    x0 = _unif_ro_rce_theta_diff_bouss(sinlat_south, *args)
    x1 = _unif_ro_rce_theta_diff_bouss(sinlat_north, *args)
    x2 = _cons_energy_integral_unif_ro_bouss(sinlat_south, *args)
    x3 = _cons_energy_integral_unif_ro_bouss(sinlat_north, *args)
    return np.array([x0, x1, x2, x3])


def equal_area_unif_ro_bouss(
    init_guess: Sequence[float] | np.ndarray,
    ross_num: float,
    burg_num: float,
    theta_rce_func: Callable[[float], float],
    theta_ref: float = THETA_REF,
    *,
    resid_tol: float = _RESID_TOL,
    min_cell_width: float = _MIN_CELL_WIDTH,
) -> np.ndarray:
    """Full-angle, uniform-Rossby-number, Boussinesq equal-area model.

    Generalizes ``equal_area_bouss`` from the angular-momentum-conserving
    (AMC) wind, Ro = 1, to the wind of a meridionally uniform local Rossby
    number, ``u = Ro * u_amc``, with no small-angle approximation.  The
    circulation's depth-averaged potential temperature is the field in
    full-angle gradient wind balance with that wind,
    ``grad_bal.pot_temp_avg_unif_ro``.  As in Lindzen and Hou (1988), both
    cells share the ascent latitude lat_1, and one Rossby number applies in
    both.  The four equations are continuity with the RCE temperature at
    each poleward edge, and a vanishing area-weighted integral of the
    temperature minus the RCE temperature over each cell.

    At full angle this field is not the AMC field scaled by Ro.  Of the two
    terms in the balance ``f u + u**2 tan(lat) / a``, the Coriolis term
    scales with Ro and the metric term with Ro**2, so the temperature drop
    from the ascent latitude is Ro times its Coriolis part plus Ro**2 times
    its metric part.  Scaling ``del_h_over_ro`` by Ro in
    ``equal_area_bouss`` scales both parts by Ro, which is exact only at
    Ro = 1 or in the small-angle limit, where the metric part is negligible.

    For equatorial ascent, ``equal_area_unif_ro_bouss_eq_ascent`` solves the
    same model more robustly, without an initial guess.

    For ascent off the equator, start from a root at a nearby Rossby number,
    beginning with the root of ``equal_area_bouss``, which is Ro = 1.  For
    forcing peaking at 6 degrees with a thermal Rossby number of 0.1, a
    solve started directly from that root failed at Ro = 0.6 and below, and
    for forcing peaking at 10 degrees at Ro = 0.4 and below.  Lowering Ro in
    steps of 0.05, with each guess extrapolated linearly from the two
    previous roots, reached Ro = 0.05 in both cases.

    Parameters
    ----------
    init_guess : array-like of length 4
        Initial guess for [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_1].
    ross_num : float
        Uniform local Rossby number; 1 recovers the AMC model.  The model
        is physically meaningful for 0 < Ro <= 1: above 1 the absolute
        vorticity, f (1 - Ro), has the opposite sign to f, which is
        inertially unstable.
    burg_num : float
        Planetary Burger number, g H / (Omega a)^2.
    theta_rce_func : callable
        Function of sin(latitude) returning the RCE depth-averaged
        potential temperature (K).
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.
    resid_tol : float, optional, keyword only
        Largest accepted residual (K).  The two continuity residuals are
        the circulation's minus the RCE depth-averaged potential
        temperature at each poleward edge.  Each energy-integral residual
        is divided by its cell's width in sin(latitude), floored at that of
        a cell min_cell_width wide at the shared edge, which makes it the
        area-weighted mean of that difference over the cell.  Default:
        1e-3.
    min_cell_width : float, optional, keyword only
        Narrowest cell accepted without a re-solve (degrees latitude).  A
        root with one cell narrower than this and the other wider is
        re-solved from itself with a tight tolerance, and the re-solved
        root is returned if it passes every other check, no edge moved by
        more than a tenth of the narrow cell's width, and that cell is at
        least 0.001 degrees wide.  Default: 0.5.

    Returns
    -------
    numpy.ndarray of length 4
        Solution array: [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_1].

    Raises
    ------
    RuntimeError
        If the solve fails: scipy reports non-convergence, the largest
        residual exceeds ``resid_tol``, or evaluating the residuals raises
        ValueError or ArithmeticError, as from ``theta_rce_func`` at an
        iterate outside its domain.
    CellEdgeError
        A RuntimeError subclass, if the root solves the equations but its
        edges do not bound two cells: an edge at or beyond a pole, the
        edges not in the latitude order of ``init_guess``, or a cell
        narrower than ``min_cell_width`` that the re-solve does not
        confirm.  The no-circulation state, all three edges at one
        latitude, is such a root.

    See Also
    --------
    equal_area_bouss : The same model with the AMC wind.
    grad_bal.pot_temp_avg_unif_ro : The circulation's temperature profile.
    """
    return _checked_root_solve(
        _equal_area_model_unif_ro_bouss,
        init_guess,
        (theta_ref, ross_num, burg_num, theta_rce_func),
        resid_tol=resid_tol,
        min_cell_width=min_cell_width,
    )


def _unif_ro_eq_ascent_theta_eq(
    sinlat_edge: float,
    ross_num: float,
    burg_num: float,
    theta_rce_func: Callable[[float], float],
    theta_ref: float,
) -> float:
    """Equatorial temperature making the uniform-Ro field meet RCE at the edge."""
    change_to_edge = _theta_hat_unif_ro_bouss(
        sinlat_edge, 0.0, 0.0, theta_ref, ross_num, burg_num
    )
    return float(theta_rce_func(sinlat_edge)) - change_to_edge


def _unif_ro_eq_ascent_energy_resid(
    sinlat_edge: float,
    ross_num: float,
    burg_num: float,
    theta_rce_func: Callable[[float], float],
    theta_ref: float,
) -> float:
    """Energy integral over one cell, as a function of its edge alone.

    Continuity at the edge sets the equatorial temperature, which leaves
    the energy integral a function of the edge.
    """
    theta_eq = _unif_ro_eq_ascent_theta_eq(
        sinlat_edge, ross_num, burg_num, theta_rce_func, theta_ref
    )
    return _cons_energy_integral_unif_ro_bouss(
        sinlat_edge, 0.0, theta_eq, theta_ref, ross_num, burg_num, theta_rce_func
    )


def equal_area_unif_ro_bouss_eq_ascent(
    ross_num: float,
    burg_num: float,
    theta_rce_func: Callable[[float], float],
    theta_ref: float = THETA_REF,
    sinlat_bounds: tuple[float, float] = (1e-4, 1 - 1e-9),
) -> np.ndarray:
    """Full-angle uniform-Ro equal-area model with ascent at the equator.

    The annual-mean case of ``equal_area_unif_ro_bouss``: ascent at the
    equator and an RCE profile symmetric about it, so the two cells mirror
    each other.  Continuity with the RCE temperature at the edge sets the
    equatorial temperature, which reduces the model to one equation in the
    edge, the vanishing area-weighted integral of the temperature minus
    the RCE temperature from the equator to the edge.  That equation is
    solved with Brent's method within ``sinlat_bounds``, so no initial
    guess is needed.

    In the small-angle limit, for the RCE profile
    ``theta_ref * (1 + delta_h / 3 - delta_h * sin(lat)**2)``, the solution
    approaches ``cell_edge_mean_ro`` and ``eq_pot_temp_mean_ro`` with their
    ``burg_delh`` equal to ``burg_num * delta_h``.

    Parameters
    ----------
    ross_num : float
        Uniform local Rossby number; 1 recovers the AMC model.  The model
        is physically meaningful for 0 < Ro <= 1: above 1 the absolute
        vorticity, f (1 - Ro), has the opposite sign to f, which is
        inertially unstable.
    burg_num : float
        Planetary Burger number, g H / (Omega a)^2.
    theta_rce_func : callable
        Function of sin(latitude) returning the RCE depth-averaged
        potential temperature (K), symmetric about the equator.
    theta_ref : float, optional
        Reference potential temperature (K). Default: THETA_REF.
    sinlat_bounds : tuple of two floats, optional
        Interval of sin(latitude) searched for the cell edge. Default:
        (1e-4, 1 - 1e-9), whose upper end lies 0.003 degrees from the pole.
        For any Ro > 0 and an RCE profile with a bounded gradient, the
        energy integral grows without bound toward the pole, so an edge
        exists below the pole whenever the integral is negative at the
        lower end.  At small Ro or slow rotation that edge can lie
        poleward of 87 degrees.

    Returns
    -------
    numpy.ndarray of length 2
        Solution array: [sin(lat_edge), theta_eq], the sine of the poleward
        edge of the Northern Hemisphere cell and the depth-averaged
        potential temperature at the equator (K).  The Southern Hemisphere
        edge is at -lat_edge.

    Raises
    ------
    ValueError
        If the energy integral does not change sign between the two ends
        of ``sinlat_bounds``, or if the mirrored Southern Hemisphere cell
        does not solve its two equations, which means ``theta_rce_func`` is
        not symmetric about the equator: its continuity residual at
        -lat_edge, or the area-weighted mean over it of the temperature
        minus the RCE temperature, exceeds 1e-3 K, the default
        ``resid_tol`` of the general solver.  Use
        ``equal_area_unif_ro_bouss`` for such forcing.

    See Also
    --------
    equal_area_unif_ro_bouss : The general case, with ascent off the
        equator.
    grad_bal.pot_temp_avg_unif_ro : The circulation's temperature profile,
        with ``lat_ascent=0`` and ``pot_temp_ascent=theta_eq``.
    """
    sinlat_lo, sinlat_hi = sinlat_bounds
    args = (ross_num, burg_num, theta_rce_func, theta_ref)
    resid_lo = _unif_ro_eq_ascent_energy_resid(sinlat_lo, *args)
    resid_hi = _unif_ro_eq_ascent_energy_resid(sinlat_hi, *args)
    # Written so that a NaN residual also raises.
    if not resid_lo * resid_hi < 0:
        raise ValueError(
            "the equal-area energy integral does not change sign between "
            f"sin(lat) = {sinlat_lo} and {sinlat_hi} (residuals {resid_lo} "
            f"and {resid_hi}); no cell edge in sinlat_bounds, which may be "
            "widened if the edge could lie outside them"
        )
    sinlat_edge = float(
        scipy.optimize.brentq(
            _unif_ro_eq_ascent_energy_resid, sinlat_lo, sinlat_hi, args=args
        )
    )
    theta_eq = _unif_ro_eq_ascent_theta_eq(sinlat_edge, *args)
    # The Southern Hemisphere cell mirrors the northern one only for a
    # symmetric profile, so check that it solves its own two equations.
    south_args = (0.0, theta_eq, theta_ref, ross_num, burg_num, theta_rce_func)
    continuity_south = _unif_ro_rce_theta_diff_bouss(-sinlat_edge, *south_args)
    mean_diff_south = (
        _cons_energy_integral_unif_ro_bouss(-sinlat_edge, *south_args) / sinlat_edge
    )
    # Written so that a NaN residual also raises.
    if not max(abs(continuity_south), abs(mean_diff_south)) <= _RESID_TOL:
        raise ValueError(
            "theta_rce_func is not symmetric about the equator: the mirrored "
            f"Southern Hemisphere cell, with its edge at sin(lat) = "
            f"{-sinlat_edge}, has continuity residual {continuity_south} K and "
            f"area-weighted mean temperature difference {mean_diff_south} K, "
            f"beyond {_RESID_TOL:g} K; use equal_area_unif_ro_bouss"
        )
    return np.array([sinlat_edge, theta_eq])


# Convective quasi-equilibrium atmosphere, general RCE profile
def _amc_rce_theta_diff_cqe(
    sinlat: float,
    sinlat_1: float,
    theta_1: float,
    sfc_trop_diff: float,
    c_p: float,
    radius: float,
    rot_rate: float,
    _theta_rce_func: Callable[[float], float],
) -> float:
    """Difference between AMC and RCE wind for a generic RCE wind field

    At the cell edges, this difference is zero by construction.

    """
    return float(
        pot_temp_amc_cqe(
            sin2deg(sinlat),
            sin2deg(sinlat_1),
            theta_1,
            sfc_trop_diff,
            c_p=c_p,
            radius=radius,
            rot_rate=rot_rate,
        )
        - _theta_rce_func(sinlat)
    )


def _cons_energy_integral_cqe(
    sinlat_edge: float,
    sinlat_1: float,
    theta_1: float,
    sfc_trop_diff: float,
    c_p: float,
    radius: float,
    rot_rate: float,
    _theta_rce_func: Callable[[float], float],
) -> float:
    return float(
        scipy.integrate.quad(
            _amc_rce_theta_diff_cqe,
            sinlat_1,
            sinlat_edge,
            args=(
                sinlat_1,
                theta_1,
                sfc_trop_diff,
                c_p,
                radius,
                rot_rate,
                _theta_rce_func,
            ),
        )[0]
    )


def _equal_area_model_cqe(
    x: np.ndarray,
    sfc_trop_diff: float,
    c_p: float,
    radius: float,
    rot_rate: float,
    _theta_rce_func: Callable[[float], float],
) -> np.ndarray:
    """Matrix representation of the equal area model for any given RCE field

    Parameters
    ----------
    x : length-4 array
        Values correspond, in order, to:

        - $\\sin\varphi_w$: sine of the poleward edge of the winter cell
        - $\\sin\varphi_1$: sine of the cells' shared inner edge
        - $\\sin\varphi_s$: sine of the poleward edge of the summer cell
        - $\theta_1$: potential temperature at the cells' shared inner edge

    """
    sinlat_south, sinlat_1, sinlat_north, theta_1 = x
    args = (sinlat_1, theta_1, sfc_trop_diff, c_p, radius, rot_rate, _theta_rce_func)
    x0 = _amc_rce_theta_diff_cqe(sinlat_south, *args)
    x1 = _amc_rce_theta_diff_cqe(sinlat_north, *args)
    x2 = _cons_energy_integral_cqe(sinlat_south, *args)
    x3 = _cons_energy_integral_cqe(sinlat_north, *args)
    return np.array([x0, x1, x2, x3])


def equal_area_cqe(
    init_guess: Sequence[float] | np.ndarray,
    sfc_trop_diff: float,
    c_p: float,
    radius: float,
    rot_rate: float,
    _theta_rce_func: Callable[[float], float],
    *,
    resid_tol: float = _RESID_TOL,
    min_cell_width: float = _MIN_CELL_WIDTH,
) -> np.ndarray:
    """CQE equal-area model for arbitrary RCE potential temperatures.

    Solves the equal-area constraint system under the convective
    quasi-equilibrium (CQE) assumption with a user-supplied RCE
    potential temperature function.

    Parameters
    ----------
    init_guess : array-like of length 4
        Initial guess for [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_1].
    sfc_trop_diff : float
        Surface-to-tropopause temperature difference (K).
    c_p : float
        Specific heat at constant pressure (J/kg/K).
    radius : float
        Planetary radius (m).
    rot_rate : float
        Planetary rotation rate (rad/s).
    _theta_rce_func : callable
        Function of sin(latitude) returning the RCE depth-averaged
        potential temperature.
    resid_tol : float, optional, keyword only
        Largest accepted residual (K).  The two continuity residuals are
        the circulation's minus the RCE potential temperature at each
        poleward edge.  Each energy-integral residual is divided by its
        cell's width in sin(latitude), floored at that of a cell
        min_cell_width wide at the shared edge, which makes it the
        area-weighted mean of that difference over the cell.  Default:
        1e-3.
    min_cell_width : float, optional, keyword only
        Narrowest cell accepted without a re-solve (degrees latitude).  A
        root with one cell narrower than this and the other wider is
        re-solved from itself with a tight tolerance, and the re-solved
        root is returned if it passes every other check, no edge moved by
        more than a tenth of the narrow cell's width, and that cell is at
        least 0.001 degrees wide.  Default: 0.5.

    Returns
    -------
    numpy.ndarray of length 4
        Solution array: [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_1].

    Raises
    ------
    RuntimeError
        If the solve fails: scipy reports non-convergence, the largest
        residual exceeds ``resid_tol``, or evaluating the residuals raises
        ValueError or ArithmeticError, as from ``_theta_rce_func`` at an
        iterate outside its domain.
    CellEdgeError
        A RuntimeError subclass, if the root solves the equations but its
        edges do not bound two cells: an edge at or beyond a pole, the
        edges not in the latitude order of ``init_guess``, or a cell
        narrower than ``min_cell_width`` that the re-solve does not
        confirm.  The no-circulation state, all three edges at one
        latitude, is such a root.
    """
    return _checked_root_solve(
        _equal_area_model_cqe,
        init_guess,
        (sfc_trop_diff, c_p, radius, rot_rate, _theta_rce_func),
        resid_tol=resid_tol,
        min_cell_width=min_cell_width,
    )


# CQE, fixed tropopause temperature.
def _theta_hat_amc_rce_diff_cqe_fixed_tt(
    sinlat: float,
    sinlat_1: float,
    theta_1: float,
    theta_rce_func: Callable[[float], float],
    theta_guesses: np.ndarray,
    temp_tropo: float,
    rel_hum: float,
    pressure: float,
    c_p: float,
    radius: float,
    rot_rate: float,
) -> float:
    """Difference between AMC and RCE wind for a generic RCE wind field

    At the cell edges, this difference is zero by construction.

    """
    theta_amc = pot_temp_amc_cqe_fixed_tt(
        sin2deg(sinlat),
        theta_guesses,
        theta_1,
        sin2deg(sinlat_1),
        temp_tropo,
        rel_hum=rel_hum,
        pressure=pressure,
        c_p=c_p,
        radius=radius,
        rot_rate=rot_rate,
    )
    # pot_temp_amc_cqe_fixed_tt returns a 1-element DataArray for scalar
    # input, but scipy.integrate.quad needs a plain float from its
    # integrand (numpy >= 2.0 forbids float() on size-1 arrays of ndim >= 1).
    return float(np.asarray(theta_amc).squeeze()) - float(theta_rce_func(sinlat))


def _cons_energy_integral_cqe_fixed_tt(
    sinlat_edge: float,
    sinlat_1: float,
    theta_1: float,
    theta_rce_func: Callable[[float], float],
    theta_guesses: np.ndarray,
    temp_tropo: float,
    rel_hum: float,
    pressure: float,
    c_p: float,
    radius: float,
    rot_rate: float,
) -> float:
    return float(
        scipy.integrate.quad(
            _theta_hat_amc_rce_diff_cqe_fixed_tt,
            sinlat_1,
            sinlat_edge,
            args=(
                sinlat_1,
                theta_1,
                theta_rce_func,
                theta_guesses,
                temp_tropo,
                rel_hum,
                pressure,
                c_p,
                radius,
                rot_rate,
            ),
        )[0]
    )


def _eq_area_cqe_fixed_tt(
    x: np.ndarray,
    theta_rce_func: Callable[[float], float],
    theta_guesses: np.ndarray,
    temp_tropo: float,
    rel_hum: float,
    pressure: float,
    c_p: float,
    radius: float,
    rot_rate: float,
) -> np.ndarray:
    """Matrix representation of the equal area model for any given RCE field

    Parameters
    ----------
    x : length-4 array
        Values correspond, in order, to:

        - $\\sin\varphi_w$: sine of the poleward edge of the winter cell
        - $\\sin\varphi_1$: sine of the cells' shared inner edge
        - $\\sin\varphi_s$: sine of the poleward edge of the summer cell
        - $\theta_1$: potential temperature at the cells' shared inner edge

    """
    sinlat_south, sinlat_1, sinlat_north, theta_1 = x
    args = (
        sinlat_1,
        theta_1,
        theta_rce_func,
        theta_guesses,
        temp_tropo,
        rel_hum,
        pressure,
        c_p,
        radius,
        rot_rate,
    )
    x0 = _theta_hat_amc_rce_diff_cqe_fixed_tt(sinlat_south, *args)
    x1 = _theta_hat_amc_rce_diff_cqe_fixed_tt(sinlat_north, *args)
    x2 = _cons_energy_integral_cqe_fixed_tt(sinlat_south, *args)
    x3 = _cons_energy_integral_cqe_fixed_tt(sinlat_north, *args)
    return np.array([float(x0), float(x1), x2, x3])


def equal_area_cqe_fixed_tt(
    init_guess: Sequence[float] | np.ndarray,
    theta_rce_func: Callable[[float], float],
    theta_guesses: np.ndarray,
    temp_tropo: float = TEMP_TROPO,
    rel_hum: float = REL_HUM,
    pressure: float = P0,
    c_p: float = C_P,
    radius: float = RAD_EARTH,
    rot_rate: float = ROT_RATE_EARTH,
    *,
    resid_tol: float = _RESID_TOL,
    min_cell_width: float = _MIN_CELL_WIDTH,
) -> np.ndarray:
    """CQE equal-area model with fixed tropopause temperature.

    Solves the equal-area constraint system under the convective
    quasi-equilibrium (CQE) assumption with a fixed tropopause
    temperature.

    Parameters
    ----------
    init_guess : array-like of length 4
        Initial guess for [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_1].
    theta_rce_func : callable
        Function of sin(latitude) returning the RCE depth-averaged
        potential temperature.
    theta_guesses : array-like
        Initial guesses for potential temperature in the CQE solver.
    temp_tropo : float, optional
        Tropopause temperature (K). Default: TEMP_TROPO.
    rel_hum : float, optional
        Relative humidity. Default: REL_HUM.
    pressure : float, optional
        Reference pressure (Pa). Default: P0.
    c_p : float, optional
        Specific heat at constant pressure (J/kg/K). Default: C_P.
    radius : float, optional
        Planetary radius (m). Default: Earth.
    rot_rate : float, optional
        Planetary rotation rate (rad/s). Default: Earth.
    resid_tol : float, optional, keyword only
        Largest accepted residual (K).  The two continuity residuals are
        the circulation's minus the RCE potential temperature at each
        poleward edge.  Each energy-integral residual is divided by its
        cell's width in sin(latitude), floored at that of a cell
        min_cell_width wide at the shared edge, which makes it the
        area-weighted mean of that difference over the cell.  Default:
        1e-3.
    min_cell_width : float, optional, keyword only
        Narrowest cell accepted without a re-solve (degrees latitude).  A
        root with one cell narrower than this and the other wider is
        re-solved from itself with a tight tolerance, and the re-solved
        root is returned if it passes every other check, no edge moved by
        more than a tenth of the narrow cell's width, and that cell is at
        least 0.001 degrees wide.  Default: 0.5.

    Returns
    -------
    numpy.ndarray of length 4
        Solution array: [sin(lat_winter), sin(lat_1), sin(lat_summer),
        theta_1].

    Raises
    ------
    RuntimeError
        If the solve fails: scipy reports non-convergence, the largest
        residual exceeds ``resid_tol``, or evaluating the residuals raises
        ValueError or ArithmeticError, as from ``theta_rce_func`` at an
        iterate outside its domain.
    CellEdgeError
        A RuntimeError subclass, if the root solves the equations but its
        edges do not bound two cells: an edge at or beyond a pole, the
        edges not in the latitude order of ``init_guess``, or a cell
        narrower than ``min_cell_width`` that the re-solve does not
        confirm.  The no-circulation state, all three edges at one
        latitude, is such a root.
    """
    return _checked_root_solve(
        _eq_area_cqe_fixed_tt,
        init_guess,
        (
            theta_rce_func,
            theta_guesses,
            temp_tropo,
            rel_hum,
            pressure,
            c_p,
            radius,
            rot_rate,
        ),
        resid_tol=resid_tol,
        min_cell_width=min_cell_width,
    )


if __name__ == "__main__":
    pass
