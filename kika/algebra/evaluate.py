"""A table's value, and its one-sided limits, at any abscissa.

Three readings of the same table, because a step needs all three:

* :func:`evaluate` -- the value. Right-continuous inside the domain (at a
  repeated abscissa it is the value on the right), and closed at both ends:
  ``evaluate(x[-1]) == y[-1]``.
* :func:`left_limit` / :func:`right_limit` -- the limits from either side.
  Outside the domain the table is zero (or whatever *outside* says), so the
  left limit at ``x[0]`` and the right limit at ``x[-1]`` are that outside
  value: a table that starts at a non-zero value starts with a step.

At a tabulated abscissa the value is the tabulated one, bit for bit, whatever
the law -- no ``exp(log(y))`` round trip. Between abscissae each law is
evaluated in closed form. A log law over a non-positive value is refused when
the table is checked (:func:`~kika.algebra.validate`), not quietly read
lin-lin.
"""
from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import ArrayLike

from .laws import CHARGED_PARTICLE, HISTOGRAM, LINLIN, LINLOG, LOGLIN, LOGLOG, validate, vanishing_panels

__all__ = ["evaluate", "left_limit", "right_limit", "sample_on_union",
           "panel_value", "interpolate_between", "chord", "chord_error", "OUTSIDE"]

#: What a table is outside its own domain.
OUTSIDE = ("zero", "hold", "raise")


def chord(y1, y2, fraction):
    """The straight line from *y1* to *y2* at *fraction* of the way, ``y1 + (y2 - y1) * fraction``.

    This is the lin-lin chord read by fraction of the panel, as adaptive
    refinement places its probes; :func:`panel_value` reads it by abscissa,
    which rounds differently. Arrays broadcast together.

    Parameters
    ----------
    y1, y2 : array_like
        The values at the two ends of each panel.
    fraction : array_like
        Where to read, as a fraction of the panel width (0 at *y1*, 1 at *y2*).

    Returns
    -------
    numpy.ndarray
        The chord's values, of the broadcast shape.
    """
    return y1+(y2-y1)*fraction


def panel_value(x1, y1, x2, y2, law, q, *, threshold=0.0) -> np.ndarray:
    """The law of each panel ``(x1, y1)-(x2, y2)`` evaluated at *q*.

    Arrays broadcast together; *law* may be one code or one per element.
    Panels must have positive width. A *q* past a panel's end reads its law
    beyond it, as NJOY's ``terp1`` reads an outer interval.
    The endpoints are not special-cased here -- the callers do that, so the
    tabulated value comes back untouched.

    Law 6 is ENDF's charged-particle law, ``y = (A/x) exp(-B / sqrt(x - T))``
    through both ends, with T the *threshold* (0 for a reaction with Q > 0,
    ENDF-102 0.5.2.1); it is 0 on a panel with an end at 0. Tables do not
    carry T, so :func:`~kika.algebra.validate` still refuses the code.
    """
    x1, y1, x2, y2, q, threshold = np.broadcast_arrays(*(np.asarray(a, dtype=float)
                                                         for a in (x1, y1, x2, y2, q, threshold)))
    law = np.asarray(law, dtype=np.int64)
    codes = (np.unique(law) if law.ndim else [int(law)])
    law = np.broadcast_to(law, q.shape)
    out = np.empty(q.shape, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for code in codes:
            m = slice(None) if len(codes) == 1 else law == code
            a1, b1, a2, b2, t, T = x1[m], y1[m], x2[m], y2[m], q[m], threshold[m]
            if code == HISTOGRAM:
                out[m] = b1
            elif code == LINLIN:
                # np.interp's own arithmetic, so a lin-lin table reads the
                # same bits it did when it went through np.interp.
                out[m] = (b2 - b1) / (a2 - a1) * (t - a1) + b1
            elif code == LINLOG:
                out[m] = b1 + (b2 - b1) * (np.log(t / a1) / np.log(a2 / a1))
            elif code == LOGLIN:
                v = b1 * np.exp((t - a1) / (a2 - a1) * np.log(b2 / b1))
                out[m] = np.where(vanishing_panels(b1, b2), 0.0, v)
            elif code == LOGLOG:
                v = b1 * np.exp(np.log(t / a1) / np.log(a2 / a1) * np.log(b2 / b1))
                out[m] = np.where(vanishing_panels(b1, b2), 0.0, v)
            elif code == CHARGED_PARTICLE:
                w1, w2, w = (1.0 / np.sqrt(v - T) for v in (a1, a2, t))
                xi = (w - w1) / (w2 - w1)
                v = np.exp(xi * np.log(b2 * a2) + (1.0 - xi) * np.log(b1 * a1)) / t
                out[m] = np.where((b1 == 0) | (b2 == 0), 0.0, v)
            else:
                raise ValueError(f"interpolation law {code} is not 1-6")
    return out


def chord_error(x1, y1, x2, y2, law) -> np.ndarray:
    """The largest relative deviation of the lin-lin chord from the law on each panel, in closed form.

    The deviation is ``|chord - law| / |law|`` over the open panel, in closed
    form for laws 1, 2, 4 and 5 and for law 3 with an end at zero. Elsewhere
    law 3's ratio has a single maximum in ``ln x`` and a golden-section search
    finds it to rounding.

    Parameters
    ----------
    x1, y1, x2, y2 : array_like
        The ends of each panel, ``0 < x1 < x2`` for the ln x laws; arrays
        broadcast together.
    law : int or array_like
        The interpolation law of each panel, 1-5.

    Returns
    -------
    numpy.ndarray
        The deviation of each panel, of the broadcast shape. It is 0 where the
        chord is the law, and ``inf`` where the law vanishes inside the panel
        and the chord does not (a log-y law with one end at 0), where a law-3
        panel changes sign, or where the closed form overflows.

    Raises
    ------
    ValueError
        If a code is not 1-5.

    Notes
    -----
    With ``rho = x2/x1`` and ``s = x/x1``:

    * law 5 is ``s**b``; the chord's deviation has one stationary point,
      ``s* - 1 = (b - C) / (C (1 - b))`` with ``C = (rho**b - 1) / (rho - 1)``;
    * law 4 is ``exp(w t)`` on ``t`` in [0, 1] with ``w = ln(y2/y1)``; with
      ``C = (exp(w) - 1) / w`` the deviation is ``C exp(1/C - 1) - 1``;
    * law 3 is ``y1 + beta u`` with ``u = ln s``; the chord's deviation
      ``|beta| (u - ln(rho) (e**u - 1)/(rho - 1))`` is concave in ``u``, so
      its ratio to the affine ``|y1 + beta u|`` has one maximum. With
      ``y1 = 0`` the ratio is largest at that end, ``1 - ln(rho)/(rho - 1)``;
      with ``y2 = 0``, ``rho ln(rho)/(rho - 1) - 1``.
    """
    x1, y1, x2, y2 = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (x1, y1, x2, y2)))
    law = np.broadcast_to(np.asarray(law, dtype=np.int64), x1.shape)
    if np.any((law < HISTOGRAM) | (law > LOGLOG)):
        raise ValueError("chord_error needs interpolation laws 1-5")
    out = np.zeros(x1.shape, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        m = law == HISTOGRAM
        jump = np.abs(y2[m] - y1[m])
        out[m] = np.where(jump == 0, 0.0, jump / np.abs(y1[m]))
        m = law == LOGLOG
        out[m] = _loglog_error(np.log(x2[m] / x1[m]), y1[m], y2[m])
        m = law == LOGLIN
        out[m] = _loglin_error(y1[m], y2[m])
        m = law == LINLOG
        out[m] = _linlog_error(x2[m] / x1[m], y1[m], y2[m])
    return out


def _loglog_error(L, y1, y2):
    b = np.log(y2 / y1) / L
    C = np.expm1(b * L) / np.expm1(L)
    ds = (b - C) / (C * (1.0 - b))
    e = np.abs(np.expm1(np.log1p(C * ds) - b * np.log1p(ds)))
    e = np.where((b == 0) | (b == 1) | (y1 == y2), 0.0, e)
    e = np.where((y1 == 0) & (y2 == 0), 0.0, np.where((y1 == 0) | (y2 == 0), np.inf, e))
    return np.where(np.isfinite(e), e, np.inf)


def _loglin_error(y1, y2):
    w = np.log(y2 / y1)
    C = np.expm1(w) / w
    e = np.abs(np.expm1(np.log(C) + 1.0 / C - 1.0))
    e = np.where(w == 0, 0.0, e)
    e = np.where((y1 == 0) & (y2 == 0), 0.0, np.where((y1 == 0) | (y2 == 0), np.inf, e))
    return np.where(np.isfinite(e), e, np.inf)


def _linlog_error(rho, y1, y2):
    L = np.log(rho)
    d = rho - 1.0
    beta = (y2 - y1) / L

    def ratio(u):
        return np.abs(beta * (u - L * np.expm1(u) / d)) / np.abs(y1 + beta * u)

    # Concave over affine in u = ln s, so one maximum: golden-section search.
    g = (np.sqrt(5.0) - 1.0) / 2.0
    a, b = np.zeros_like(L), L.copy()
    c, f = b - g * (b - a), a + g * (b - a)
    rc, rf = ratio(c), ratio(f)
    for _ in range(60):
        left = rc > rf
        a, b = np.where(left, a, c), np.where(left, f, b)
        c, f, rc, rf = (np.where(left, b - g * (b - a), f), np.where(left, c, a + g * (b - a)),
                        np.where(left, np.nan, rf), np.where(left, rc, np.nan))
        rc = np.where(np.isnan(rc), ratio(c), rc)
        rf = np.where(np.isnan(rf), ratio(f), rf)
    e = np.maximum(rc, rf)
    e = np.where(y1 * y2 < 0, np.inf, e)
    e = np.where((y1 == 0) & (y2 != 0), 1.0 - L / d, e)
    e = np.where((y2 == 0) & (y1 != 0), rho * L / d - 1.0, e)
    e = np.where(y1 == y2, 0.0, e)
    return np.where(np.isfinite(e), e, np.inf)


def _outside_value(y: np.ndarray, outside: str, at_low: np.ndarray) -> np.ndarray:
    if outside == "zero":
        return np.zeros(at_low.shape)
    if outside == "hold":
        return np.where(at_low, y[0], y[-1])
    raise ValueError("abscissa outside the table's domain")


def _read(x, y, laws, q, side: str, outside: str):
    if outside not in OUTSIDE:
        raise ValueError(f"outside must be one of {OUTSIDE}, got {outside!r}")
    x, y, laws = validate(x, y, laws)
    return _read_checked(x, y, laws, q, side, outside)


def _read_checked(x, y, laws, q, side: str, outside: str, *, linlin=None):
    """:func:`_read` on a table :func:`validate` has already passed."""
    scalar = np.ndim(q) == 0
    q = np.asarray(q, dtype=float)
    flat = q.reshape(-1)
    if x.size == 0:
        out = np.zeros(flat.shape, dtype=float)
        if outside == "raise" and flat.size:
            raise ValueError("an empty table has no domain")
        return float(out[0]) if scalar else out.reshape(q.shape)

    if side == "left":
        inside = (flat > x[0]) & (flat <= x[-1])
    elif side == "right":
        inside = (flat >= x[0]) & (flat < x[-1])
    else:
        inside = (flat >= x[0]) & (flat <= x[-1])
    if side == 'point' and x.size>1:
        linlin=(linlin if linlin is not None else laws.min() == laws.max() == LINLIN)
        if linlin and inside.all():
            # No outside values to initialize and no boolean gather/scatter.
            # The same np.interp supplies node/jump values and arithmetic.
            value=np.interp(flat,x,y)
            return float(value[0]) if scalar else value.reshape(q.shape)
    out = np.zeros(flat.shape, dtype=float)
    if not inside.all():
        off = ~inside
        out[off] = _outside_value(y, outside, flat[off] <= x[0])

    if inside.any() and x.size == 1:
        out[inside] = y[0]
    elif inside.any() and side == "point" and (linlin if linlin is not None else
                                               laws.min() == laws.max() == LINLIN):
        # np.interp is this same arithmetic (see panel_value), right-continuous
        # at a repeated abscissa and exact at the nodes, and it binary-searches
        # with a hint -- several times faster on the sorted queries most
        # callers make.
        out[inside] = np.interp(flat[inside], x, y)
    elif inside.any():
        p = flat[inside]
        if side == "left":
            # The panel (x[k], x[k+1]] that ends at or after p, never a
            # zero-width one: x[k] < p.
            k = np.searchsorted(x, p, side="left") - 1
        else:
            # The panel [x[k], x[k+1]) that starts at or before p.
            k = np.minimum(np.searchsorted(x, p, side="right") - 1, x.size - 2)
        x1, x2, y1, y2, law = x[k], x[k + 1], y[k], y[k + 1], laws[k]
        wide = x2 > x1
        value = np.empty(p.shape)
        if np.all(law[wide] == LINLIN):
            # A mixed-law source often receives queries only in its lin-lin
            # part. Keep panel_value's exact operations, without broadcasting
            # five arrays and discovering the same law on every call.
            with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
                value[wide] = ((y2[wide]-y1[wide])/(x2[wide]-x1[wide])
                               *(p[wide]-x1[wide])+y1[wide])
        else:
            value[wide] = panel_value(x1[wide], y1[wide], x2[wide], y2[wide],
                                      law[wide], p[wide])
        value[~wide] = y2[~wide]
        # Tabulated abscissae read their tabulated value, untouched.
        at_start = p == x1
        value[at_start] = y1[at_start]
        at_end = (p == x2) & ((law != HISTOGRAM) | (side != "left"))
        value[at_end] = y2[at_end]
        # A log-y panel with an end at 0 is 0 inside (laws.vanishing_panels):
        # its jump is at the other end, which a one-sided limit sees.
        if side != "point":
            logy = (law == LOGLIN) | (law == LOGLOG)
            jump = wide & logy & vanishing_panels(y1, y2)
            if jump.any():
                inner = (at_start & (side == "right")) | (at_end & (side == "left"))
                value[jump & inner] = 0.0
        out[inside] = value
    return float(out[0]) if scalar else out.reshape(q.shape)


def evaluate(x: ArrayLike, y: ArrayLike, laws, q: Union[float, ArrayLike],
             outside: str = "zero") -> Union[float, np.ndarray]:
    """The table's value at *q*: right-continuous, closed at both ends.

    *laws* is one code or one per interval (:func:`~kika.algebra.interval_laws`
    builds it from ENDF pairs). *outside* is ``"zero"`` (the default: the
    function is zero off its own domain), ``"hold"`` (the end value continues)
    or ``"raise"``.

    Parameters
    ----------
    x, y, laws
        The table: abscissae (non-decreasing), ordinates, and one interpolation
        law per interval (codes 1-5). A single code applies to every interval.
    q : float or array_like
        Where to read the table.
    outside : {"zero", "hold", "raise"}
        What the table is off its domain ``[x[0], x[-1]]``: zero, the nearest
        end value, or an error. An empty table is zero everywhere, or an error
        under ``"raise"``.

    Returns
    -------
    float or numpy.ndarray
        The value at *q*: a float for a scalar *q*, otherwise an array of the
        shape of *q*.

    Raises
    ------
    ValueError
        If the table is not valid (:func:`~kika.algebra.validate`), if
        *outside* is not one of the three above, or if it is ``"raise"`` and a
        *q* lies off the domain.
    """
    return _read(x, y, laws, q, "point", outside)


def left_limit(x, y, laws, q, outside: str = "zero"):
    """``lim y(t)`` as ``t -> q`` from below; the outside value at ``x[0]``.

    Parameters
    ----------
    x, y, laws
        The table: abscissae (non-decreasing), ordinates, and one interpolation
        law per interval (codes 1-5). A single code applies to every interval.
    q : float or array_like
        Where to take the limit.
    outside : {"zero", "hold", "raise"}
        What the table is off its domain; as in :func:`evaluate`. For this
        limit that is every ``q <= x[0]`` and every ``q > x[-1]``.

    Returns
    -------
    float or numpy.ndarray
        The limit: a float for a scalar *q*, otherwise an array of the shape of
        *q*.

    Raises
    ------
    ValueError
        As :func:`evaluate`.
    """
    return _read(x, y, laws, q, "left", outside)


def right_limit(x, y, laws, q, outside: str = "zero"):
    """``lim y(t)`` as ``t -> q`` from above; the outside value at ``x[-1]``.

    Parameters
    ----------
    x, y, laws
        The table: abscissae (non-decreasing), ordinates, and one interpolation
        law per interval (codes 1-5). A single code applies to every interval.
    q : float or array_like
        Where to take the limit.
    outside : {"zero", "hold", "raise"}
        What the table is off its domain; as in :func:`evaluate`. For this
        limit that is every ``q < x[0]`` and every ``q >= x[-1]``.

    Returns
    -------
    float or numpy.ndarray
        The limit: a float for a scalar *q*, otherwise an array of the shape of
        *q*.

    Raises
    ------
    ValueError
        As :func:`evaluate`.
    """
    return _read(x, y, laws, q, "right", outside)


def sample_on_union(x, y, laws, u: ArrayLike) -> np.ndarray:
    """The table read at every point of a union grid *u* that may repeat.

    *u* is non-decreasing, and an abscissa it repeats is a step of the result
    (:func:`~kika.algebra.union` builds such a grid). At an abscissa that
    appears once the table gives its value; at one that appears ``m >= 2``
    times the first copy gets the left limit and the last the right limit, so
    every step of every table -- a repeated abscissa of its own, or the edge of
    its domain -- comes through as a step. Copies in between (``m >= 3``) take
    the table's own entry of that rank when it has one, and its value
    otherwise.

    Parameters
    ----------
    x, y, laws
        The table: abscissae (non-decreasing), ordinates, and one interpolation
        law per interval (codes 1-5). A single code applies to every interval.
    u : array_like
        The grid to read the table on. Off the table's domain the result is zero.

    Returns
    -------
    numpy.ndarray
        One value per point of *u*, in its order.

    Raises
    ------
    ValueError
        If the table is not valid (:func:`~kika.algebra.validate`).
    """
    x, y, laws = validate(x, y, laws)
    u = np.asarray(u, dtype=float)
    if u.size == 0:
        return np.zeros(0)
    out = _read_checked(x, y, laws, u, "point", "zero")
    # Only the repeated abscissae need more than the value; they are few, so
    # the bookkeeping is done on them alone.
    first = np.r_[True, u[1:] != u[:-1]]
    lone = first & np.r_[first[1:], True]
    if lone.all():
        return out
    rep = np.flatnonzero(~lone)
    ur, fr = u[rep], first[rep]
    start = np.flatnonzero(fr)
    count = np.diff(np.r_[start, rep.size])
    run = np.cumsum(fr) - 1
    occurrence = np.arange(rep.size) - start[run]
    multiplicity = count[run]
    lead = occurrence == 0
    tail = occurrence == multiplicity - 1
    out[rep[lead]] = _read_checked(x, y, laws, ur[lead], "left", "zero")
    out[rep[tail]] = _read_checked(x, y, laws, ur[tail], "right", "zero")
    middle = ~(lead | tail)
    if middle.any() and x.size:
        lo = np.searchsorted(x, ur[middle], side="left")
        hi = np.searchsorted(x, ur[middle], side="right")
        own = occurrence[middle] < hi - lo
        idx = rep[np.flatnonzero(middle)[own]]
        out[idx] = y[lo[own] + occurrence[middle][own]]
    return out


def interpolate_between(x1: float, y1: ArrayLike, x2: float, y2: ArrayLike,
                        law: int, q: float) -> np.ndarray:
    """The value at outer coordinate *q* between two whole functions.

    ``y1`` and ``y2`` are arrays of the same shape -- two tables already read
    on one inner grid, say -- and each element is interpolated on its own
    under *law*, the way a TAB2 interpolates between incident energies. At
    ``q == x1`` the result is ``y1`` and at ``q == x2`` it is ``y2`` (``y1``
    for a histogram), bit for bit.

    A log law with a non-positive abscissa or a negative value raises: the
    element has no value under that law, and reading it lin-lin instead would
    return a wrong number silently. An element with an end at exactly 0 and none
    below is read as the limit of the law, 0 between the ends
    (``kika.algebra.laws.vanishing_panels``).

    Parameters
    ----------
    x1, x2 : float
        The outer coordinates of the two functions.
    y1, y2 : array_like
        The two functions, as arrays of one shape.
    law : int
        Interpolation law between *x1* and *x2*, code 1-5.
    q : float
        The outer coordinate to read at.

    Returns
    -------
    numpy.ndarray
        An array of the shape of *y1*: a copy of *y1* when ``q == x1``,
        ``x1 == x2`` or *law* is 1, and a copy of *y2* when ``q == x2``.

    Raises
    ------
    ValueError
        If *law* is not 1-5; if *law* is a ln x law (3 or 5) and *x1*, *x2* or
        *q* is not positive; or if *law* is a ln y law (4 or 5) and a value of
        *y1* or *y2* is negative. The last two are checked only when *q* equals
        neither end, *x1* and *x2* differ and *law* is not 1.
    """
    law = int(law)
    if law not in (HISTOGRAM, LINLIN, LINLOG, LOGLIN, LOGLOG):
        raise ValueError(f"interpolation law {law} is not 1-5")
    y1 = np.asarray(y1, dtype=float)
    y2 = np.asarray(y2, dtype=float)
    if x1 == x2 or q == x1 or law == HISTOGRAM:
        return y1.copy()
    if q == x2:
        return y2.copy()
    if law in (LINLOG, LOGLOG) and (x1 <= 0 or x2 <= 0 or q <= 0):
        raise ValueError(f"law {law} interpolates in ln x but the outer "
                         f"coordinates are {x1!r}, {x2!r}, {q!r}")
    if law in (LOGLIN, LOGLOG) and (np.any(y1 < 0) or np.any(y2 < 0)):
        raise ValueError(f"law {law} interpolates in ln y but a value is "
                         f"negative")
    return panel_value(x1, y1, x2, y2, law, np.full(y1.shape, float(q)))
