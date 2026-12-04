"""Adaptive refinement, pass by pass, and the lin-lin form of any table.

:func:`refine` is the one engine behind every "add points until a chord is
good enough" in kika: re-expressing a log-law table as lin-lin
(:func:`to_linlin`), and tabulating a resonance cross section that is only
known as a function (``kika.processing.resonances.grid.linearize``). What
differs between them is passed in -- what the function is, what "good enough"
means, where a panel is probed, which probes are kept -- and nothing else.

**Pass by pass.** Each pass probes every panel still being refined in one
vectorised call, and splits the ones that fail. **Only panels created in the
previous pass are probed**: a panel that passed keeps its probes, and probing
it again would ask the same question with the same numbers. That is what makes
the engine's cost the number of panels it *creates*, not panels times
passes.

**Exact, or it raises.** A pass budget or point budget that runs out raises
:class:`RefinementError`. A failing panel that cannot be split -- every probe
rounds (or *snaps*) onto its own ends -- raises too, unless the caller says
that is acceptable, which is the case when the representation itself cannot
resolve finer (an ENDF float at 1 MeV resolves 1 eV).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .evaluate import chord as chord_at, chord_error, panel_value
from .laws import HISTOGRAM, LINLIN, LINLOG, LOGLIN, LOGLOG, LOG_X, validate, vanishing_panels

__all__ = ["RefinementError", "RefineResult", "refine", "refine_steps", "drive", "to_linlin",
           "LINEARIZATION_TOLERANCE", "PANEL_TEST_FRACTIONS"]

#: Default relative tolerance of :func:`to_linlin`. 1e-4 sits between FUDGE's
#: two settings -- 1e-3 as the ``XYs1d`` default, 1e-5 for its own processing
#: (``heat``, ``processMultiGroup``) -- and an order of magnitude above the
#: round-off of a seven-digit ENDF float.
LINEARIZATION_TOLERANCE = 1e-4

#: Where :func:`to_linlin` tests a chord, as fractions of the panel in the
#: law's own variable. One midpoint is not enough: on a steep log-log panel the
#: largest deviation sits well off the middle.
PANEL_TEST_FRACTIONS = np.array([0.25, 0.5, 0.75])


class RefinementError(RuntimeError):
    """The refinement could not meet its tolerance within its budget.

    ``reason`` says which budget: ``"points"``, ``"passes"`` or
    ``"unresolvable"`` (a failing panel float64 cannot split).
    """

    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


@dataclass
class RefineResult:
    """What :func:`refine` returns.

    A caller gets one from :func:`refine`, or from :func:`drive` run on
    :func:`refine_steps`. With ``keep_probes`` the probes of every final panel
    are kept, so a caller can report on them without asking the function again.
    A zero-width interval (a step) has no panel and no probes.

    Attributes
    ----------
    x, y : numpy.ndarray
        The refined nodes; ``y`` keeps the column axis of the input.
    passes : int
        Number of probing passes.
    evaluations : int
        Number of points the function was asked for.
    unresolved : int
        Number of failing panels accepted because they could not be split.
    field_limited : int
        With *field*, the number of failing sign-changing panels accepted
        because no probe rounds to a field value strictly inside them.
    probe_x : numpy.ndarray or None
        With ``keep_probes``, the probe abscissae each final panel passed with,
        in panel order, of shape ``(panels, fractions)``; otherwise None.
    probe_y : numpy.ndarray or None
        With ``keep_probes``, the function values at those probes, of shape
        ``(panels, fractions[, columns])``; otherwise None.
    probe_pass : numpy.ndarray or None
        With ``keep_probes``, the pass in which each final panel settled;
        otherwise None.
    root_x : numpy.ndarray or None
        With ``keep_probes`` and ``sign_roots``, the chord-root probes every
        final panel passed with, in increasing order; otherwise None.
    root_y : numpy.ndarray or None
        The function values at ``root_x``, of shape ``(roots[, columns])``.
    """

    x: np.ndarray
    y: np.ndarray
    passes: int
    evaluations: int
    unresolved: int = 0
    field_limited: int = 0
    probe_x: Optional[np.ndarray] = None
    probe_y: Optional[np.ndarray] = None
    probe_pass: Optional[np.ndarray] = None
    root_x: Optional[np.ndarray] = None
    root_y: Optional[np.ndarray] = None


def refine(x, y, evaluate: Callable, exceeds: Callable, *,
           active=None, log_x=None, fractions=PANEL_TEST_FRACTIONS,
           snap: Optional[Callable] = None, insert: str = "worst",
           max_passes: int = 40, max_points: Optional[int] = None,
           min_width_ulps: float = 0.0, unresolvable: str = "raise",
           keep_probes: bool = False, precheck: int = 0,
           reuse_probes: bool = False, sign_roots: bool = False,
           field: Optional[Callable] = None) -> RefineResult:
    """Add nodes to ``(x, y)`` until every chord passes *exceeds*.

    Parameters
    ----------
    x, y
        Starting nodes: ``x`` non-decreasing (a repeated value is a step and
        its zero-width interval is never refined), ``y`` of shape ``(n,)`` or
        ``(n, k)`` for *k* functions refined on one shared grid.
    evaluate
        ``evaluate(q, owner) -> values`` at abscissae *q* (1-d), with the same
        trailing shape as *y*. *owner* is the index of the starting interval
        each point falls in, for an evaluator that is a table's own law; a
        function of x alone ignores it.
    exceeds
        ``exceeds(actual, chord) -> ratio``, elementwise. A probe fails when
        its ratio is above one; with *k* columns a probe fails when any column
        does.
    active
        Which starting intervals to refine (default: every one of positive
        width).
    log_x
        Per starting interval, whether to probe in ``ln x`` (otherwise in ``x``).
    fractions
        Probe positions as fractions of a panel, in its probing variable.
    snap
        Maps candidate abscissae to representable ones *before* they are
        evaluated, so that a stored value belongs to the abscissa that will be
        written.
    insert
        ``"worst"``: a failing panel gains its worst probe. ``"balanced"``:
        it gains the worst and the usable probe nearest the midpoint, keeping
        progress on both sides of a narrow feature. ``"all"``: it gains
        every distinct probe strictly inside it.
    max_passes, max_points
        Budgets; running out of either raises :class:`RefinementError`.
    min_width_ulps
        A failing panel narrower than this many ulps of its ends is not split.
    unresolvable
        ``"raise"`` or ``"accept"`` a failing panel that cannot be split.
    keep_probes
        Return the probes of every final panel (requires every interval to be
        active).
    precheck
        Check this prefix of fractions first. Panels that already fail need
        not evaluate the remaining fractions until their children are tested.
        Accepted panels always pass all fractions. Zero uses one evaluation.
    reuse_probes
        Reuse exact (abscissa, starting interval) values from the previous
        pass; requires a deterministic evaluator. No rounded cache keys.
    sign_roots
        Also probe, in every linear panel where a column changes sign, the
        root of that column's chord. A mixed tolerance falls to its absolute
        part there, and no fixed fraction lands on it.
    field
        ``field(x)``: the nearest abscissae a written table can hold (an ENDF
        field's). In a linear panel where a column changes sign, the fraction
        probes are rounded with it before they are evaluated, and a chord-root
        probe is tested but inserted only if it already is a field value, so
        the nodes that close in on a root stay distinct once written. Such a
        panel that fails with nothing to insert is accepted and counted in
        ``field_limited``, whatever *unresolvable* says.

    Returns
    -------
    RefineResult
        The refined nodes and the counts of the run.

    Raises
    ------
    RefinementError
        If a budget runs out (``reason`` ``"passes"`` or ``"points"``), or a
        failing panel cannot be split and *unresolvable* is ``"raise"``
        (``reason`` ``"unresolvable"``).
    ValueError
        If *insert* or *unresolvable* is not one of its allowed strings; if
        *precheck* is not an integer between 0 and ``len(fractions)``, or is
        non-zero with ``insert="all"``; or if *keep_probes* is set and an
        interval of positive width is not active.
    """
    return drive(refine_steps(x, y, exceeds, active=active, log_x=log_x, fractions=fractions,
                              snap=snap, insert=insert, max_passes=max_passes,
                              max_points=max_points, min_width_ulps=min_width_ulps,
                              unresolvable=unresolvable, keep_probes=keep_probes,
                              precheck=precheck, reuse_probes=reuse_probes,
                              sign_roots=sign_roots, field=field),
                 lambda request: evaluate(*request))


def drive(steps, evaluate):
    """Run a generator of evaluation requests to its result.

    *steps* yields requests and is sent ``evaluate(request)`` for each; what it
    returns is the result. :func:`refine` is :func:`refine_steps` driven by its
    own function; a caller that refines many independent tables can instead
    advance them together and answer their requests in one batch.

    Parameters
    ----------
    steps : generator
        A generator such as :func:`refine_steps` returns.
    evaluate : callable
        ``evaluate(request) -> values``: answers one request that *steps*
        yields with the values to send back.

    Returns
    -------
    object
        What *steps* returns when it finishes: a :class:`RefineResult` for
        :func:`refine_steps`.
    """
    try:
        request = next(steps)
        while True:
            request = steps.send(evaluate(request))
    except StopIteration as stop:
        return stop.value


def refine_steps(x, y, exceeds: Callable, *,
                 active=None, log_x=None, fractions=PANEL_TEST_FRACTIONS,
                 snap: Optional[Callable] = None, insert: str = "worst",
                 max_passes: int = 40, max_points: Optional[int] = None,
                 min_width_ulps: float = 0.0, unresolvable: str = "raise",
                 keep_probes: bool = False, precheck: int = 0,
                 reuse_probes: bool = False, scale: Optional[Callable] = None,
                 sign_roots: bool = False, field: Optional[Callable] = None):
    """:func:`refine` as a generator: it yields ``(q, owner)`` and is sent the
    values of the function there; its return value is the
    :class:`RefineResult`. The arithmetic is :func:`refine`'s.

    Parameters
    ----------
    x, y, exceeds, active, log_x, fractions, snap, insert, max_passes, max_points, min_width_ulps, unresolvable, keep_probes, precheck, reuse_probes, sign_roots, field
        As in :func:`refine`.
    scale : callable, optional
        ``scale(x1)`` multiplies each panel's ratios by a factor of its left
        abscissa: NJOY's tolerance five times tighter below 0.4999 eV
        (:func:`kika.processing.tolerances.thermalFactor`).

    Yields
    ------
    tuple of numpy.ndarray
        ``(q, owner)``: the abscissae to evaluate, one-dimensional, and the
        index of the starting interval each falls in. The caller sends back the
        function's values there, of the trailing shape of *y*.

    Returns
    -------
    RefineResult
        The result, as the generator's return value.

    Raises
    ------
    RefinementError
        If a budget runs out (``reason`` ``"passes"`` or ``"points"``; the
        starting points count against *max_points*), or a failing panel cannot
        be split and *unresolvable* is ``"raise"`` (``reason``
        ``"unresolvable"``).
    ValueError
        If *insert* or *unresolvable* is not one of its allowed strings; if
        *precheck* is not an integer between 0 and ``len(fractions)``, or is
        non-zero with ``insert="all"``; or if *keep_probes* is set and an
        interval of positive width is not active.
    """
    if insert not in ("worst", "balanced", "all"):
        raise ValueError(f"insert must be 'worst', 'balanced' or 'all', got {insert!r}")
    if unresolvable not in ("raise", "accept"):
        raise ValueError(f"unresolvable must be 'raise' or 'accept', got {unresolvable!r}")
    if not isinstance(precheck,int) or isinstance(precheck,bool) or not 0<=precheck<=len(fractions):
        raise ValueError('precheck must be an integer prefix length of fractions')
    if precheck and insert=='all':
        raise ValueError("precheck cannot skip fractions with insert='all'")
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    fractions = np.asarray(fractions, dtype=float)
    n = x.size
    width = np.diff(x)
    if active is None:
        active = width > 0
    active = np.asarray(active, dtype=bool) & (width > 0)
    if keep_probes and not (active | (width == 0)).all():
        raise ValueError("keep_probes needs every interval of positive width refined")
    log_x = (np.zeros(width.size, dtype=bool) if log_x is None
             else np.asarray(log_x, dtype=bool))
    if max_points is not None and n > max_points:
        raise RefinementError(f"{n} starting points exceed max_points={max_points}",
                              "points")

    # The panels being refined, as flat arrays.
    idx = np.flatnonzero(active)
    x1, x2, y1, y2 = x[idx], x[idx + 1], y[idx], y[idx + 1]
    owner, lg = idx, log_x[idx]

    added_x, added_y, added_at = [], [], []
    done_x1, done_px, done_py, done_pass = [], [], [], []
    done_rx, done_ry = [], []
    nf = fractions.size
    n_points, evaluations, unresolved, field_limited = n, 0, 0, 0
    passes = 0
    tiny = np.finfo(float).eps
    cache_keys=cache_values=cache_x=cache_owner=None
    key_dtype=np.dtype([('x',np.float64),('owner',np.int64)])

    while owner.size:
        if passes == max_passes:
            raise RefinementError(f"refinement did not converge in {max_passes} passes",
                                  "passes")
        passes += 1
        f = fractions[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(lg[:, None],
                         x1[:, None] * (x2 / np.where(lg, x1, 1.0))[:, None] ** f,
                         x1[:, None] + (x2 - x1)[:, None] * f)
        if sign_roots:
            q = np.concatenate([q, _chord_roots(x1, x2, y1, y2, lg)], axis=1)
        if snap is not None:
            q = np.asarray(snap(q.ravel()), dtype=float).reshape(q.shape)
        crossing = None
        if field is not None:
            crossing = (np.any(y1.reshape(len(y1), -1) * y2.reshape(len(y2), -1) < 0, axis=1) & ~lg)
            rows = np.flatnonzero(crossing)
            if len(rows):
                q[rows, :nf] = np.asarray(field(q[rows, :nf].ravel()), dtype=float).reshape(len(rows), nf)
        q = np.maximum(x1[:, None], np.minimum(x2[:, None], q))
        usable = (q > x1[:, None]) & (q < x2[:, None])
        insertable = usable
        if crossing is not None and q.shape[1] > nf and crossing.any():
            insertable = usable.copy()
            rows = np.flatnonzero(crossing)
            roots = q[rows, nf:]
            insertable[rows, nf:] &= np.asarray(field(roots.ravel()), dtype=float).reshape(roots.shape) == roots
        flat=q.ravel();flat_owner=np.repeat(owner,q.shape[1])
        actual=np.empty((flat.size,)+y.shape[1:])
        available=np.zeros(flat.size,dtype=bool)
        keys=None
        if reuse_probes:
            keys=np.empty(flat.size,dtype=key_dtype)
            keys['owner']=flat_owner;keys['x']=flat
        def fetch(indices):
            nonlocal evaluations
            missing=indices
            if reuse_probes and cache_keys is not None and len(cache_keys):
                # Search the numeric abscissa first. Most probes have only one
                # starting owner at this energy; compound comparisons are only
                # needed at repeated/snapped boundaries shared by owners.
                query=keys[indices]
                at=np.searchsorted(cache_x,query['x'])
                at=np.minimum(at,len(cache_keys)-1)
                ambiguous=(cache_x[at]==query['x']) & (cache_owner[at]!=query['owner'])
                if np.any(ambiguous):
                    at[ambiguous]=np.minimum(np.searchsorted(cache_keys,query[ambiguous]),len(cache_keys)-1)
                hit=(cache_x[at]==query['x']) & (cache_owner[at]==query['owner'])
                actual[indices[hit]]=cache_values[at[hit]]
                missing=indices[~hit]
            if len(missing):
                actual[missing]=np.asarray((yield (flat[missing],flat_owner[missing])),dtype=float)
                evaluations+=len(missing)
            available[indices]=True
        primary=precheck or nf
        root_col=np.arange(q.shape[1])>=nf
        # A root slot on a panel end (unused, or snapped there) has its node's value.
        ends=np.flatnonzero((root_col[None,:]&~usable).ravel())
        if len(ends):
            at_x1=(q.ravel()[ends]==np.repeat(x1,q.shape[1])[ends])
            row=ends//q.shape[1]
            actual[ends]=np.where(at_x1.reshape((-1,)+(1,)*(y.ndim-1)),y1[row],y2[row])
            available[ends]=True
        first=np.flatnonzero(np.tile((np.arange(q.shape[1])<primary)|root_col,len(owner))&~available)
        yield from fetch(first)
        actual=actual.reshape(q.shape+y.shape[1:])
        frac = (q - x1[:, None]) / (x2 - x1)[:, None]
        chord=(chord_at(y1[:,None,:],y2[:,None,:],frac[...,None]) if y.ndim>1
               else chord_at(y1[:,None],y2[:,None],frac))
        ratio=np.zeros(q.shape)
        factor=None if scale is None else np.asarray(scale(x1),dtype=float)
        def ratios(indices):
            if not len(indices):return
            a=actual.reshape((flat.size,)+y.shape[1:])[indices]
            b=chord.reshape((flat.size,)+y.shape[1:])[indices]
            r=exceeds(a,b)
            if y.ndim>1:r=np.max(r,axis=-1)
            if factor is not None:r=r*factor[indices//q.shape[1]]
            ratio.ravel()[indices]=np.where(usable.ravel()[indices],r,0.)
        ratios(first)
        if primary<q.shape[1]:
            remaining=np.flatnonzero(np.repeat(~np.any(ratio>1.,axis=1),q.shape[1])&~available)
            # fetch writes the flattened array even after the shaped view is made.
            actual=actual.reshape((flat.size,)+y.shape[1:])
            yield from fetch(remaining)
            actual=actual.reshape(q.shape+y.shape[1:])
            ratios(remaining)
        bad = np.any(ratio > 1.0, axis=1)

        narrow = (x2 - x1) <= min_width_ulps * tiny * (np.abs(x1) + np.abs(x2))
        stuck = bad & (narrow | ~insertable.any(axis=1))
        if stuck.any():
            limited = stuck & crossing if crossing is not None else np.zeros_like(stuck)
            other = stuck & ~limited
            if other.any() and unresolvable == "raise":
                i = int(np.flatnonzero(other)[0])
                raise RefinementError(
                    f"panel [{x1[i]!r}, {x2[i]!r}] fails its tolerance and cannot "
                    f"be split further in float64", "unresolvable")
            unresolved += int(other.sum())
            field_limited += int(limited.sum())
            if keep_probes:
                remaining=np.flatnonzero(np.repeat(stuck,q.shape[1])&~available)
                actual=actual.reshape((flat.size,)+y.shape[1:])
                yield from fetch(remaining)
                actual=actual.reshape(q.shape+y.shape[1:])
        settle = ~bad | stuck
        if keep_probes and settle.any():
            done_x1.append(x1[settle])
            done_px.append(q[settle][:, :nf])
            done_py.append(actual[settle][:, :nf])
            done_pass.append(np.full(int(settle.sum()), passes))
            if q.shape[1] > nf:
                kept = usable[settle][:, nf:]
                done_rx.append(q[settle][:, nf:][kept])
                done_ry.append(actual[settle][:, nf:][kept])
        split = bad & ~stuck
        if not split.any():
            break

        # The nodes each failing panel gains.
        rows = np.flatnonzero(split)
        if insert in ("worst","balanced"):
            pick = np.zeros(q.shape, dtype=bool)
            worst = np.argmax(np.where(insertable, ratio, -1.0), axis=1)
            pick[rows, worst[rows]] = True
            if insert == "balanced":
                middle=np.argmin(np.where(insertable[:,:nf],abs(frac[:,:nf]-.5),np.inf),axis=1)
                pick[rows,middle[rows]]=True
        else:
            pick = insertable.copy()
        pick &= split[:, None]
        if crossing is not None:
            pick &= insertable | ~crossing[:, None]
        # A balanced midpoint can be outside a caller's precheck prefix.
        # Every inserted node needs its own evaluated value.
        missing=np.flatnonzero(pick.ravel()&~available)
        actual=actual.reshape((flat.size,)+y.shape[1:])
        yield from fetch(missing)
        actual=actual.reshape(q.shape+y.shape[1:])
        if reuse_probes:
            retain=available&np.repeat(split,q.shape[1])&~np.tile(root_col,len(owner))
            retained_keys=keys[retain]
            order=np.lexsort((retained_keys['owner'],retained_keys['x']))
            cache_keys=retained_keys[order]
            cache_x=np.ascontiguousarray(cache_keys['x'])
            cache_owner=np.ascontiguousarray(cache_keys['owner'])
            cache_values=actual.reshape((flat.size,)+y.shape[1:])[retain][order]
        order = np.argsort(q, axis=1, kind="stable")
        qs = np.take_along_axis(q, order, axis=1)
        ps = np.take_along_axis(pick, order, axis=1)
        vs = actual[np.arange(q.shape[0])[:, None], order]
        # A snapped or rounded probe may coincide with another of its panel.
        ps[:, 1:] &= ~((qs[:, 1:] == qs[:, :-1]) & ps[:, :-1])
        ps &= split[:, None]
        r, c = np.nonzero(ps)
        new_x, new_y, new_owner = qs[r, c], vs[r, c], owner[r]
        n_points += new_x.size
        if max_points is not None and n_points > max_points:
            raise RefinementError(f"refinement exceeds max_points={max_points}", "points")
        added_x.append(new_x), added_y.append(new_y), added_at.append(new_owner)

        # Children: consecutive nodes of [x1, new..., x2] within each panel.
        seq_x = np.concatenate([x1[rows][:, None], np.where(ps[rows], qs[rows], np.nan),
                                x2[rows][:, None]], axis=1)
        keep = ~np.isnan(seq_x)
        seq_r = np.broadcast_to(rows[:, None], seq_x.shape)[keep]
        seq_x = seq_x[keep]
        if y.ndim > 1:
            seq_y = np.concatenate([y1[rows][:, None], vs[rows], y2[rows][:, None]], axis=1)
            seq_y = seq_y[keep]
        else:
            seq_y = np.concatenate([y1[rows][:, None], vs[rows], y2[rows][:, None]], axis=1)[keep]
        same = seq_r[1:] == seq_r[:-1]
        x1, x2 = seq_x[:-1][same], seq_x[1:][same]
        y1, y2 = seq_y[:-1][same], seq_y[1:][same]
        owner, lg = owner[seq_r[:-1][same]], lg[seq_r[:-1][same]]

    if added_x:
        all_x = np.concatenate([x, np.concatenate(added_x)])
        all_y = np.concatenate([y, np.concatenate(added_y)])
        # Original node j ranks 2j; a node added inside interval i ranks 2i+1,
        # so a merge never has to decide how a new node ranks against a
        # repeated original abscissa.
        rank = np.concatenate([2 * np.arange(n), 2 * np.concatenate(added_at) + 1])
        order = np.lexsort((all_x, rank))
        out_x, out_y = all_x[order], all_y[order]
    else:
        out_x, out_y = x.copy(), y.copy()

    result = RefineResult(out_x, out_y, passes, evaluations, unresolved, field_limited)
    if keep_probes:
        if done_x1:
            dx1 = np.concatenate(done_x1)
            o = np.argsort(dx1, kind="stable")
            result.probe_x = np.concatenate(done_px)[o]
            result.probe_y = np.concatenate(done_py)[o]
            result.probe_pass = np.concatenate(done_pass)[o]
        else:
            result.probe_x = np.zeros((0, fractions.size))
            result.probe_y = np.zeros((0, fractions.size) + y.shape[1:])
            result.probe_pass = np.zeros(0, dtype=int)
        if sign_roots:
            rx = np.concatenate(done_rx) if done_rx else np.zeros(0)
            ry = np.concatenate(done_ry) if done_ry else np.zeros((0,) + y.shape[1:])
            o = np.argsort(rx, kind="stable")
            result.root_x, result.root_y = rx[o], ry[o]
    return result


def _chord_roots(x1, x2, y1, y2, lg):
    """Where each column's chord crosses zero in each linear panel, as extra
    probe columns; a slot no column needs is the panel's left end."""
    a = y1.reshape(len(y1), -1)
    b = y2.reshape(len(y2), -1)
    change = (a * b < 0) & ~lg[:, None]
    k = int(change.sum(axis=1).max()) if change.size else 0
    if not k:
        return np.empty((len(x1), 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(change, a / (a - b), -1.0)
    frac = -np.sort(-frac, axis=1)[:, :k]
    return np.where(frac >= 0, x1[:, None] + (x2 - x1)[:, None] * frac, x1[:, None])


#: Most steps :func:`to_linlin` cuts one panel into.
MAX_STEPS = 2 ** 22


def _steps_estimate(x1, y1, x2, y2, law, tol):
    """Leading-order step count of each panel, where a step's deviation is its width squared over 8."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        L = np.log(x2 / x1)
        w = np.log(y2 / y1)
        b = w / L
        n = np.where(law == LOGLOG, L * np.sqrt(np.abs(b * (b - 1.0)) / (8.0 * tol)), 0.0)
        n = np.where(law == LOGLIN, np.abs(w) / np.sqrt(8.0 * tol), n)
        beta = np.abs(y2 - y1) / L
        n = np.where(law == LINLOG, 2.0 * np.abs(np.sqrt(np.abs(y2)) - np.sqrt(np.abs(y1)))
                     / np.sqrt(8.0 * tol * beta), n)
    n = np.where(y1 == y2, 1.0, np.where(np.isfinite(n), np.ceil(n), MAX_STEPS))
    return np.clip(n, 1, MAX_STEPS).astype(np.int64)


def _step_positions(x1, y1, x2, y2, law, f):
    """The abscissae at fractions *f* of each panel's own variable: ln x, x, or sqrt|y|."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        q = x1 + f * (x2 - x1)
        q = np.where(law == LOGLOG, x1 * np.exp(f * np.log(x2 / x1)), q)
        r1, r2 = np.sqrt(np.abs(y1)), np.sqrt(np.abs(y2))
        sign = np.where(y1 != 0, np.sign(y1), np.sign(y2))
        target = sign * (r1 + f * (r2 - r1)) ** 2
        beta = (y2 - y1) / np.log(x2 / x1)
        q = np.where(law == LINLOG, x1 * np.exp((target - y1) / beta), q)
    return q


def _subdivide(x1, y1, x2, y2, law, tol, snap, scale=None):
    """Added nodes of each panel: the fewest equal steps whose chords all pass chord_error at *tol*.

    Returns the abscissae, their values and the panel of each, sorted by panel then abscissa.
    """
    m = x1.size

    def nodes(idx, n):
        reps = n - 1
        owner = np.repeat(idx, reps)
        k = np.arange(reps.sum()) - np.repeat(np.cumsum(reps) - reps, reps) + 1
        q = _step_positions(x1[owner], y1[owner], x2[owner], y2[owner], law[owner],
                            k / np.repeat(n, reps))
        if snap is not None and q.size:
            q = np.asarray(snap(q), dtype=float)
        inside = (q > x1[owner]) & (q < x2[owner])
        q, owner = q[inside], owner[inside]
        order = np.lexsort((q, owner))
        q, owner = q[order], owner[order]
        new = np.ones(q.size, dtype=bool)
        new[1:] = (q[1:] != q[:-1]) | (owner[1:] != owner[:-1])
        q, owner = q[new], owner[new]
        return q, panel_value(x1[owner], y1[owner], x2[owner], y2[owner], law[owner], q), owner

    def worst(idx, n):
        q, v, owner = nodes(idx, n)
        count = np.bincount(owner, minlength=m)[idx]
        size = count + 2
        start = np.cumsum(size) - size
        X, Y = np.empty(size.sum()), np.empty(size.sum())
        X[start], Y[start] = x1[idx], y1[idx]
        X[start + size - 1], Y[start + size - 1] = x2[idx], y2[idx]
        at = np.repeat(start + 1, count) + np.arange(q.size) - np.repeat(np.cumsum(count) - count, count)
        X[at], Y[at] = q, v
        error = chord_error(X[:-1], Y[:-1], X[1:], Y[1:], np.repeat(law[idx], size)[:-1])
        if scale is not None:
            error = error * np.asarray(scale(X[:-1]), dtype=float)
        error[(start + size - 1)[:-1]] = 0.0
        return np.maximum.reduceat(error, start), count

    every = np.arange(m)
    hi = _steps_estimate(x1, y1, x2, y2, law,
                         tol if scale is None else tol / np.asarray(scale(x1), dtype=float))
    lo = np.zeros(m, dtype=np.int64)
    error, count = worst(every, hi)
    failing = np.flatnonzero(error > tol)
    while failing.size:
        doubled = 2 * hi[failing]
        if doubled.max() > MAX_STEPS:
            raise RefinementError(f"a panel needs more than {MAX_STEPS} steps", "points")
        e2, c2 = worst(failing, doubled)
        stuck = c2 == count[failing]
        grow = failing[~stuck]
        lo[grow], hi[grow], count[grow] = hi[grow], doubled[~stuck], c2[~stuck]
        lo[failing[stuck]] = hi[failing[stuck]] - 1
        failing = grow[e2[~stuck] > tol]
    # hi passes (or is stuck) and lo fails: the fewest passing count lies in (lo, hi].
    # The estimate is usually the answer, so its neighbour is tried before bisecting.
    open_ = np.flatnonzero(hi - lo > 1)
    first = np.ones(m, dtype=bool)
    while open_.size:
        mid = np.where(first[open_] & (lo[open_] == 0), hi[open_] - 1, (lo[open_] + hi[open_]) // 2)
        first[open_] = False
        ok = worst(open_, mid)[0] <= tol
        hi[open_[ok]] = mid[ok]
        lo[open_[~ok]] = mid[~ok]
        open_ = open_[hi[open_] - lo[open_] > 1]
    return nodes(every, hi)


def to_linlin(x, y, laws, tol: float = LINEARIZATION_TOLERANCE, *,
              snap: Optional[Callable] = None, max_passes: int = 40,
              scale: Optional[Callable] = None):
    """``(x, y)`` that, read lin-lin, reproduce the table's own laws to *tol*.

    Every original point is kept with its value untouched; points are only
    added.

    * **lin-lin** panels are copied as they are.
    * **histogram** panels gain the left limit of their right end as a repeated
      abscissa, ``(x_{i+1}, y_i)`` -- the exact lin-lin form of a step.
    * **log-lin, log-log** panels with an end at 0 are 0 inside, with the jump
      at the other end (``kika.algebra.laws.vanishing_panels``): written as
      that step, exactly, by repeating the non-zero end's abscissa at 0.
    * **lin-log, log-lin, log-log** panels are cut into the fewest equal steps
      (in ``ln x`` for log-log, in ``x`` for log-lin, in ``sqrt|y|`` for
      lin-log) whose chords all pass :func:`~kika.algebra.chord_error` at
      *tol*: the largest deviation from the law, relative to the law, in
      closed form. For log-log and log-lin no placement needs fewer points.
    * **lin-log** panels that change sign have no relative bound (the law and
      the chord cross zero at different points). They are refined until the
      chord agrees with the law to *tol*, relative to the larger of the two, at
      a quarter, a half and three quarters of every panel in ``ln x``.

    Each added point is valued by the law of the panel it falls in, from that
    panel's original ends, so the delivered deviation is *tol* plus one
    rounding of those values. A panel that still fails when doubling its steps
    adds no new abscissa (ten ulps for a sign-changing lin-log panel), or when
    *snap* (see :func:`refine`) puts none inside it, is accepted: those are
    limits of the representation, not of the method.

    Parameters
    ----------
    x, y, laws
        The table: abscissae (non-decreasing), ordinates, and one interpolation
        law per interval (codes 1-5). A single code applies to every interval.
    tol : float
        Relative tolerance of the chord against the law.
    snap : callable, optional
        As in :func:`refine`.
    scale : callable, optional
        ``scale(x1)`` multiplies the deviation of each step by a factor of its
        left abscissa, as in :func:`refine_steps`: *tol* divided by it is the
        tolerance there.
    max_passes : int
        Pass budget of the refinement of the lin-log panels that change sign;
        the other panels are cut in one go and use no passes.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y)`` of the lin-lin table; it has no laws, every interval is
        lin-lin. Equal to the input when no panel needs points.

    Raises
    ------
    ValueError
        If the table is not valid (:func:`~kika.algebra.validate`).
    RefinementError
        If the refinement needs more than *max_passes* passes, or a panel more
        than ``MAX_STEPS`` steps.
    """
    x, y, laws = validate(x, y, laws)
    if x.size < 2:
        return x.copy(), y.copy()
    # Histogram panels first: a constant panel followed by a zero-width step
    # is already lin-lin, exactly.
    flat = (laws == HISTOGRAM) & (np.diff(x) > 0)
    step = np.flatnonzero(flat & (y[:-1] != y[1:]))
    laws = np.where(flat, LINLIN, laws)
    if step.size:
        x = np.insert(x, step + 1, x[step + 1])
        y = np.insert(y, step + 1, y[step])
        laws = np.insert(laws, step + 1, LINLIN)
    wide = np.diff(x) > 0
    vanishing = wide & np.isin(laws, (LOGLIN, LOGLOG)) & vanishing_panels(y[:-1], y[1:])
    if vanishing.any():
        # (x1, y1 > 0) -> (x2, 0) becomes (x1, y1), (x1, 0), (x2, 0); and
        # (x1, 0) -> (x2, y2 > 0) becomes (x1, 0), (x2, 0), (x2, y2).
        k = np.flatnonzero(vanishing)
        falls, rises = k[y[k] > 0], k[y[k + 1] > 0]
        laws = np.where(vanishing, LINLIN, laws)
        at = np.r_[falls + 1, rises + 1]
        order = np.argsort(at, kind="stable")
        x = np.insert(x, at[order], np.r_[x[falls], x[rises + 1]][order])
        y = np.insert(y, at[order], np.zeros(at.size))
        laws = np.insert(laws, at[order], LINLIN)
    curved = (laws > LINLIN) & (np.diff(x) > 0)
    if not curved.any():
        return x.copy(), y.copy()
    crossing = curved & (laws == LINLOG) & (y[:-1] * y[1:] < 0)
    cut = np.flatnonzero(curved & ~crossing)
    if cut.size:
        added_x, added_y, owner = _subdivide(x[cut], y[cut], x[cut + 1], y[cut + 1], laws[cut], tol, snap, scale)
        owner = cut[owner]
        rank = np.concatenate([2 * np.arange(x.size), 2 * owner + 1])
        order = np.lexsort((np.concatenate([x, added_x]), rank))
        laws = np.repeat(np.where(np.isin(np.arange(laws.size), cut), LINLIN, laws),
                         np.bincount(owner, minlength=laws.size) + 1)
        x = np.concatenate([x, added_x])[order]
        y = np.concatenate([y, added_y])[order]
    if not crossing.any():
        return x.copy(), y.copy()
    crossing = (laws == LINLOG) & (np.diff(x) > 0)

    def law_of(q, owner):
        return panel_value(x[owner], y[owner], x[owner + 1], y[owner + 1],
                           laws[owner], q)

    def relative(actual, chord):
        scale = np.maximum(np.maximum(np.abs(actual), np.abs(chord)), 1e-300)
        return np.abs(actual - chord) / scale / tol

    res = drive(refine_steps(x, y, relative, active=crossing, log_x=np.isin(laws, LOG_X),
                             snap=snap, insert="worst", max_passes=max_passes,
                             min_width_ulps=10.0, unresolvable="accept", scale=scale),
                lambda request: law_of(*request))
    return res.x, res.y
