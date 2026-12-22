"""Grids: unions that keep steps, and the step <-> region correspondence.

A step is written two ways in practice. A TAB1 record and this package repeat
the abscissa -- ``(x, y_left), (x, y_right)``. GNDS ``regions1d`` (and kika's
:class:`~kika.nuclear_data.model.functions.regions1d.Regions1d`) start a new
region at ``x`` instead. :func:`split_at_discontinuities` goes from the first
to the second and :func:`join_pieces` back; neither ever drops one of the two
values or interpolates across the zero-width interval between them.
"""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np

from .laws import LINLIN, validate

__all__ = ["union", "occurrences", "discontinuities", "split_at_discontinuities",
           "join_pieces", "compress_flat", "compress_flat_pieces",
           "join_continuous_pieces", "compress_and_join_flat"]


def compress_flat(x, y, laws=LINLIN):
    """Remove interior nodes of exactly constant lin-lin/histogram spans.

    No tolerance or approximation is involved. Keep law boundaries, repeated
    abscissae and signed-zero ordinates. Return independent arrays, including
    when no node can be removed.

    Parameters
    ----------
    x, y, laws
        The table: abscissae (non-decreasing), ordinates, and one interpolation
        law per interval (codes 1-5). A single code applies to every interval,
        and lin-lin is the default. *y* must be one-dimensional.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, laws)`` of the same function with the constant nodes removed,
        and one law per remaining interval.

    Raises
    ------
    ValueError
        If the table is not valid (:func:`~kika.algebra.validate`) or *y*
        is not one-dimensional.
    """
    x, y, laws = validate(x, y, laws)
    if y.ndim != 1:
        raise ValueError('flat compression requires one-dimensional ordinates')
    if len(x)>16 and laws[0] in (1,2) and np.all(laws==laws[0]):
        value=y[0]
        if (np.all(y==value) and (value!=0 or not np.any(np.signbit(y)))
                and np.all(np.diff(x)>0)):
            with np.errstate(over='ignore'):
                if np.isfinite(x[-1]-x[0]):
                    # A proven constant needs two endpoints. Retain the
                    # generic path for steps, law boundaries and signed zero.
                    return x[[0,-1]],y[[0,-1]],laws[[0]]
    keep = np.ones(len(x), dtype=bool)
    if len(x) > 2:
        keep[1:-1] = ~((y[:-2] == y[1:-1]) & (y[1:-1] == y[2:])
            & (laws[:-1] == laws[1:]) & ((laws[:-1] == 1) | (laws[:-1] == 2))
            & (x[:-2] < x[1:-1]) & (x[1:-1] < x[2:])
            & ~((y[:-2] == 0) & np.signbit(y[:-2]))
            & ~((y[1:-1] == 0) & np.signbit(y[1:-1]))
            & ~((y[2:] == 0) & np.signbit(y[2:])))
    indices = np.flatnonzero(keep)
    with np.errstate(over='ignore'):
        if np.any(~np.isfinite(np.diff(x[indices]))):
            return x.copy(), y.copy(), laws.copy()
    # Advanced indexing already owns its result; a second copy is redundant.
    return x[indices], y[indices], laws[indices[:-1]]


def compress_flat_pieces(pieces):
    """:func:`compress_flat` of each lin-lin ``(x, y)`` piece, in one pass.

    The result is the one ``compress_flat(x, y, LINLIN)`` gives piece by
    piece; only the per-call cost goes. A material whose backgrounds jump
    every few hundred eV has thousands of regions per reaction, and checking
    each one alone took longer than tabulating it.

    Parameters
    ----------
    pieces : iterable of (array_like, array_like)
        The ``(x, y)`` of each piece, read as lin-lin. Each piece has
        non-decreasing one-dimensional abscissae and ordinates of the same shape.

    Returns
    -------
    list of tuple
        One ``(x, y, laws)`` per piece, in order: the compressed arrays and a
        lin-lin law for each of their intervals. An empty list for no pieces.

    Raises
    ------
    ValueError
        If a piece's abscissae are not one-dimensional or its ordinates do not
        have their shape, if a value is not finite, or if the abscissae of a
        piece decrease.
    """
    pieces = [(np.asarray(x, dtype=float), np.asarray(y, dtype=float)) for x, y in pieces]
    if not pieces:
        return []
    for x, y in pieces:
        if x.ndim != 1 or y.shape != x.shape:
            # The generic path words every error the same way.
            compress_flat(x, y, LINLIN)
    lengths = np.array([len(x) for x, _ in pieces])
    x = np.concatenate([p[0] for p in pieces])
    y = np.concatenate([p[1] for p in pieces])
    ends = np.cumsum(lengths)
    starts = ends - lengths
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        raise ValueError("table has non-finite values")
    inside = np.ones(max(len(x) - 1, 0), dtype=bool)
    inside[ends[:-1] - 1] = False
    if np.any(np.diff(x)[inside] < 0):
        raise ValueError("abscissae must be non-decreasing")
    negative_zero = (y == 0) & np.signbit(y)
    keep = np.ones(len(x), dtype=bool)
    if len(x) > 2:
        keep[1:-1] = ~((y[:-2] == y[1:-1]) & (y[1:-1] == y[2:])
            & (x[:-2] < x[1:-1]) & (x[1:-1] < x[2:])
            & ~negative_zero[:-2] & ~negative_zero[1:-1] & ~negative_zero[2:])
    keep[starts] = True
    keep[ends - 1] = True
    counts = np.add.reduceat(keep.astype(np.int64), starts)
    bounds = np.cumsum(counts)
    kept_x = x[keep]
    with np.errstate(over='ignore'):
        overflow = ~np.isfinite(np.diff(kept_x))
    overflow[bounds[:-1] - 1] = False
    if overflow.any():
        # A piece whose kept span overflows keeps every node, as the generic
        # path does; only those pieces, so the rest are cut below as usual.
        for piece in np.unique(np.searchsorted(bounds, np.flatnonzero(overflow), side='right')):
            keep[starts[piece]:ends[piece]] = True
        counts = np.add.reduceat(keep.astype(np.int64), starts)
        bounds = np.cumsum(counts)
        kept_x = x[keep]
    kept_y = y[keep]
    # The pieces are views of one kept array per input, and their laws views
    # of one read-only LINLIN array: no piece aliases the input or another.
    laws = np.full(int(counts.max()), LINLIN, dtype=np.int64)
    laws.setflags(write=False)
    edges = np.r_[0, bounds]
    return [(kept_x[a:b], kept_y[a:b], laws[:max(b - a - 1, 0)])
            for a, b in zip(edges[:-1].tolist(), edges[1:].tolist())]


def union(grids: Iterable[np.ndarray], steps: Iterable[float] = ()) -> np.ndarray:
    """The sorted union of *grids*, keeping repeated abscissae.

    A repeated abscissa is a step, not a duplicate to be tidied away: each
    value appears as many times as the grid that repeats it most (``np.unique``
    would collapse the pair and turn the step into a ramp across the whole
    neighbouring interval). *steps* are abscissae that must appear at least
    twice whatever the grids say -- the edge of a table that ends at a non-zero
    value inside the union's range, say, where the sum steps.

    Parameters
    ----------
    grids : iterable of array_like
        The grids to merge; each is flattened.
    steps : iterable of float
        Abscissae to repeat at least twice in the result.

    Returns
    -------
    numpy.ndarray
        The sorted union, non-decreasing, empty when no grid or step holds a
        point.
    """
    grids = [np.asarray(g, dtype=float).ravel() for g in grids]
    steps = np.asarray(list(steps), dtype=float)
    pool = [g for g in grids if g.size] + ([steps] if steps.size else [])
    if not pool:
        return np.zeros(0)
    values = np.unique(np.concatenate(pool))
    multiplicity = np.ones(values.size, dtype=np.int64)
    for g in grids:
        if g.size:
            seen, counts = np.unique(g, return_counts=True)
            np.maximum.at(multiplicity, np.searchsorted(values, seen), counts)
    if steps.size:
        np.maximum.at(multiplicity, np.searchsorted(values, np.unique(steps)), 2)
    return np.repeat(values, multiplicity)


def occurrences(u: np.ndarray) -> np.ndarray:
    """For each point of *u*, its 0-based rank among the repeats of its value."""
    u = np.asarray(u, dtype=float)
    if u.size == 0:
        return np.zeros(0, dtype=np.int64)
    first = np.r_[True, u[1:] != u[:-1]]
    start = np.flatnonzero(first)
    return np.arange(u.size) - start[np.cumsum(first) - 1]


def discontinuities(x: np.ndarray) -> np.ndarray:
    """Indices ``i`` with ``x[i] == x[i + 1]``: the zero-width intervals.

    Parameters
    ----------
    x : array_like
        Abscissae, non-decreasing.

    Returns
    -------
    numpy.ndarray
        The indices ``i``, in increasing order, as integers.
    """
    x = np.asarray(x, dtype=float)
    return np.flatnonzero(np.diff(x) == 0)


def one_sided_limits(x, y, laws):
    """A table whose every abscissa appears at most twice: the first and the last of its copies.

    Those are the limits from the left and from the right. A value between them belongs to no
    interval, so the function is the same everywhere else. The first abscissa keeps its last
    value and the last abscissa its first, since the table has nothing on the other side.

    Parameters
    ----------
    x, y, laws
        The table: abscissae (non-decreasing), ordinates, and one interpolation law per interval
        (codes 1-5). A single code applies to every interval.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, laws)`` without the copies that belong to no interval.

    Raises
    ------
    ValueError
        If the table is not valid (:func:`~kika.algebra.validate`).
    """
    x, y, laws = validate(x, y, laws)
    same = np.diff(x) == 0
    if same.all():
        return x, y, laws
    keep = np.flatnonzero(~(np.r_[False, same] & np.r_[same, False]) & ~((x == x[0]) & np.r_[same, False])
                          & ~((x == x[-1]) & np.r_[False, same]))
    return x[keep], y[keep], laws[keep[1:] - 1]


def split_at_discontinuities(x, y, laws) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The continuous pieces of a table, cut at every repeated abscissa.

    Each piece is ``(x, y, laws)`` with strictly increasing abscissae. A step's left value ends one piece and its right value
    starts the next. A piece of a single point -- a value that is both the
    right limit of one step and the left limit of the next -- has no interval
    and is refused, since it states a value no interval owns. An abscissa
    repeated more than twice is first reduced when its consecutive copies have
    equal values; copies with distinct values in between leave such an isolated
    point.

    Parameters
    ----------
    x, y, laws
        The table: abscissae (non-decreasing), ordinates, and one interpolation
        law per interval (codes 1-5). A single code applies to every interval.

    Returns
    -------
    list of tuple
        The pieces, left to right, each ``(x, y, laws)`` with one law per
        interval.

    Raises
    ------
    ValueError
        If the table is not valid (:func:`~kika.algebra.validate`), or if
        a piece would be a single point.
    """
    x, y, laws = validate(x, y, laws)
    # ENDF can repeat an identical threshold point more than twice. Such
    # extra copies state no extra one-sided value; remove only consecutive
    # equal values within those runs. Distinct intermediate values remain
    # ambiguous and are still refused below. Keep an ordinary two-point
    # repeat, including a continuous region boundary, unchanged.
    repeated=np.diff(x)==0
    transitions=np.flatnonzero(np.diff(np.r_[False,repeated,False]))
    keep=np.ones(len(x),dtype=bool)
    for a,b in zip(transitions[::2],transitions[1::2]):
        if b-a<2:continue
        retained=[a]+[i for i in range(a+1,b+1) if not np.array_equal(y[i],y[i-1])]
        if len(retained)==1:retained=[a,b]
        else:retained[-1]=b
        keep[a:b+1]=False;keep[retained]=True
    if not np.all(keep):
        indices=np.flatnonzero(keep)
        x,y,laws=x[indices],y[indices],laws[indices[1:]-1]
    cuts = np.r_[0, discontinuities(x) + 1, x.size]
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        if b - a < 2:
            raise ValueError(f"isolated point at x = {x[a]!r}: a value between "
                             f"two steps has no interval")
        pieces.append((x[a:b], y[a:b], laws[a:b - 1]))
    return pieces


def join_pieces(pieces: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]]):
    """The inverse of :func:`split_at_discontinuities`: one table with steps.

    Consecutive pieces must touch (``prev.x[-1] == next.x[0]``). Where they
    agree in value the shared point is written once; where they do not it is
    written twice, which is the step. A gap between pieces would need values
    nobody stated and is refused.

    Parameters
    ----------
    pieces : sequence of (x, y, laws)
        The pieces, left to right; each a valid table with one law per interval
        (:func:`~kika.algebra.validate`). The law of the zero-width interval
        of a step is set to lin-lin.

    Returns
    -------
    tuple of numpy.ndarray
        ``(x, y, laws)`` of the joined table. Empty arrays for no pieces.

    Raises
    ------
    ValueError
        If a piece is not a valid table, or a piece does not start where the
        previous one ends.
    """
    if not pieces:
        return np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
    xs, ys, ls = [], [], []
    for i, (x, y, laws) in enumerate(pieces):
        x, y, laws = validate(x, y, laws)
        if i == 0:
            xs.append(x), ys.append(y), ls.append(laws)
            continue
        if x[0] != xs[-1][-1]:
            raise ValueError(f"pieces {i - 1} and {i} do not touch: "
                             f"{xs[-1][-1]!r} != {x[0]!r}")
        if y[0] == ys[-1][-1]:
            xs.append(x[1:]), ys.append(y[1:]), ls.append(laws)
        else:
            # The zero-width interval of the step has no law; lin-lin is the
            # placeholder every reader ignores.
            xs.append(x), ys.append(y), ls.append(np.r_[LINLIN, laws])
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ls).astype(np.int64)


def join_continuous_pieces(pieces):
    """Consecutive lin-lin pieces joined where they continue each other exactly.

    Two pieces are one table through a node when the last node of the first and
    the first of the second are the same abscissa and the same value, bit for
    bit (sign of zero included); the shared node is then written once. Anywhere
    else a new table starts. Values are untouched and every piece edge stays a
    node. Unlike :func:`join_pieces`, pieces need not touch, and a step between
    them is a cut, not a repeated abscissa.

    Parameters
    ----------
    pieces : iterable of tuple
        ``(x, y)`` or ``(x, y, laws)`` per piece, left to right, each read as
        lin-lin with at least one node; anything after ``y`` is ignored.

    Returns
    -------
    list of tuple
        One ``(x, y)`` per run of continuing pieces. An empty list for no pieces.
    """
    out=[];xs=[];ys=[]
    for x,y,*_ in pieces:
        if xs and xs[-1][-1]==x[0] and ys[-1][-1]==y[0] and np.signbit(ys[-1][-1])==np.signbit(y[0]):
            xs.append(x[1:]);ys.append(y[1:])
            continue
        if xs:out.append((np.concatenate(xs),np.concatenate(ys)))
        xs=[x];ys=[y]
    if xs:out.append((np.concatenate(xs),np.concatenate(ys)))
    return out


def compress_and_join_flat(x, y, lengths):
    """``join_continuous_pieces(compress_flat_pieces(pieces))`` in one vectorised pass.

    The pieces are laid end to end in *x* and *y*, piece ``i`` taking the next
    ``lengths[i]`` nodes. The result is the composition's, bit for bit: each
    piece keeps the nodes :func:`compress_flat_pieces` keeps, and a piece that
    starts on the last node of the one before (abscissa, value and sign)
    continues it without that node. Only the per-piece Python work goes. Input
    the fast path does not cover (fewer than two pieces, a piece of one node,
    a non-finite or decreasing value, an overflowing span) takes the
    composition itself.

    Parameters
    ----------
    x, y : numpy.ndarray
        The abscissae and values of every piece, concatenated.
    lengths : array_like of int
        The number of nodes of each piece, in order; they sum to ``len(x)``.

    Returns
    -------
    list of tuple
        One ``(x, y)`` per run of continuing pieces.

    Raises
    ------
    ValueError
        As :func:`compress_flat_pieces`: a non-finite value, or abscissae that
        decrease inside a piece.
    """
    lengths=np.asarray(lengths)
    ends=np.cumsum(lengths);starts=ends-lengths
    def pieces():
        return list(zip(np.split(x,ends[:-1]),np.split(y,ends[:-1])))
    if len(lengths)<2 or np.any(lengths<2):
        return join_continuous_pieces(compress_flat_pieces(pieces()))
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
        return join_continuous_pieces(compress_flat_pieces(pieces()))
    inside=np.ones(len(x)-1,dtype=bool);inside[ends[:-1]-1]=False
    if np.any(np.diff(x)[inside]<0):
        return join_continuous_pieces(compress_flat_pieces(pieces()))
    negative=(y==0)&np.signbit(y)
    keep=np.ones(len(x),dtype=bool)
    keep[1:-1]=~((y[:-2]==y[1:-1])&(y[1:-1]==y[2:])&(x[:-2]<x[1:-1])&(x[1:-1]<x[2:])
                 &~negative[:-2]&~negative[1:-1]&~negative[2:])
    keep[starts]=True;keep[ends-1]=True
    with np.errstate(over='ignore'):
        kept=x[keep]
        gaps=~np.isfinite(np.diff(kept))
    if np.any(gaps):
        return join_continuous_pieces(compress_flat_pieces(pieces()))
    last,first=ends[:-1]-1,starts[1:]
    joined=(x[last]==x[first])&(y[last]==y[first])&(np.signbit(y[last])==np.signbit(y[first]))
    keep[first[joined]]=False
    region=np.cumsum(np.r_[0,~joined])
    owner=np.repeat(region,lengths)[keep]
    xs,ys=x[keep],y[keep]
    cut=np.flatnonzero(np.diff(owner))+1
    bounds=np.r_[0,cut,len(xs)].tolist()
    return [(xs[a:b],ys[a:b]) for a,b in zip(bounds[:-1],bounds[1:])]
