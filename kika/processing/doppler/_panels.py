"""Local polynomials of a broadened curve, for the energies a table asks for in bulk.

Broadening by a width ``h`` in ``u = sqrt(E)`` leaves ``u sigma`` smooth on that
scale, whatever the source is, so a few kernel values per width give the rest.
"""
import numpy as np

from kika.algebra import chebyshev_basis, chebyshev_points

from .core import DopplerConvergenceError

#: Values of a panel, and the positions in [-1, 1] its polynomial is checked at against the kernel.
NODES = 12
HELD_OUT = np.array([-0.97, -0.62, 0.09, 0.71, 0.95])
#: Doppler widths of a cell, the widest panel.
CELL = 4.0
MAX_HALVINGS = 7
#: Energies asked for in a cell that pay for its panels.
MIN_DEMAND = 2*(NODES+len(HELD_OUT))
#: Share of the table's budget a panel may miss by; every panel is charged all of it.
SHARE = 0.05
#: Margin over the largest difference at the held-out positions.
SAFETY = 4.0


class PanelSamples:
    """Samples of ``evaluate(q) -> (values, errors)``, arrays by reaction, through panels where they are worth it."""

    def __init__(self, evaluate, low, high, h, options, nkeys):
        self.evaluate = evaluate
        self.low, self.high = low, high
        self.width = CELL*h
        self.options = options
        self.lefts = np.empty(0)
        self.rights = np.empty(0)
        self.values = np.empty((0, nkeys, NODES))
        self.errors = np.empty((0, nkeys, NODES))
        self.declared = np.empty((0, nkeys))
        self.tried = np.empty(0, dtype=np.int64)
        self.kernel_points = self.panel_points = 0

    def _kernel(self, q):
        self.kernel_points += len(q)
        return self.evaluate(q)

    def prepare(self, q):
        """Build the panels of the cells where enough of the energies ``q`` fall."""
        cells, counts = np.unique((np.sqrt(q)/self.width).astype(np.int64), return_counts=True)
        cells = np.setdiff1d(cells[counts >= MIN_DEMAND], self.tried, assume_unique=True)
        room = self.options.max_work_bytes//(128*NODES*self.declared.shape[1])-len(self.lefts)
        cells = cells[:max(room, 0)]
        if not len(cells):
            return
        self.tried = np.union1d(self.tried, cells)
        left = np.maximum(cells*self.width, np.sqrt(self.low))
        right = np.minimum((cells+1)*self.width, np.sqrt(self.high))
        keep = right > left
        left, right = left[keep], right[keep]
        built = []
        positions = np.concatenate([chebyshev_points(NODES), HELD_OUT])
        basis = chebyshev_basis(HELD_OUT, NODES)
        for _ in range(MAX_HALVINGS+1):
            if not 0 < len(left) <= room:
                break
            u = 0.5*(left+right)[:, None]+0.5*(right-left)[:, None]*positions
            energies = np.clip(u*u, self.low, self.high)
            try:
                values, errors = self._kernel(energies.ravel())
            except DopplerConvergenceError:
                break
            shape = (len(values), *u.shape)
            values, errors = (np.moveaxis(a.reshape(shape), 0, 1) for a in (values, errors))
            scaled, root = values*u[:, None, :], u[:, None, NODES:]
            missed = np.abs(scaled[:, :, :NODES] @ basis.T/root-values[:, :, NODES:])
            carried = errors[:, :, :NODES]*u[:, None, :NODES] @ np.abs(basis.T)/root
            crossing = np.min(values, axis=2, keepdims=True)*np.max(values, axis=2, keepdims=True) <= 0
            lowest = np.where(crossing, 0., np.min(np.abs(values), axis=2, keepdims=True))
            available = self.options.table_share*(self.options.atol+self.options.rtol*lowest)
            good = np.all(np.max(SAFETY*missed+carried, axis=2) <= SHARE*available[:, :, 0]+np.min(errors, axis=2), axis=1)
            room -= int(np.sum(good))
            built.append((left[good], right[good], scaled[good][:, :, :NODES], (errors*u[:, None, :])[good][:, :, :NODES],
                          np.maximum(SAFETY*np.max(missed, axis=2), SHARE*available[:, :, 0])[good]))
            middle = 0.5*(left+right)[~good]
            left, right = np.concatenate([left[~good], middle]), np.concatenate([middle, right[~good]])
        arrays = [np.concatenate(a) for a in zip((self.lefts, self.rights, self.values, self.errors, self.declared), *built)]
        order = np.argsort(arrays[0])
        self.lefts, self.rights, self.values, self.errors, self.declared = (a[order] for a in arrays)

    def __call__(self, q):
        u = np.sqrt(q)
        panel = np.searchsorted(self.lefts, u, side="right")-1
        inside = panel >= 0
        inside[inside] = u[inside] <= self.rights[panel[inside]]
        if not np.any(inside):
            return self._kernel(q)
        values, errors = np.empty((2, self.declared.shape[1], len(q)))
        if not np.all(inside):
            values[:, ~inside], errors[:, ~inside] = self._kernel(q[~inside])
        panel, u = panel[inside], u[inside]
        self.panel_points += len(u)
        left, right = self.lefts[panel], self.rights[panel]
        basis = chebyshev_basis(np.clip(((u-left)-(right-u))/(right-left), -1., 1.), NODES)/u[:, None]
        values[:, inside] = np.einsum("pkn,pn->kp", self.values[panel], basis)
        errors[:, inside] = np.einsum("pkn,pn->kp", self.errors[panel], np.abs(basis))+self.declared[panel].T
        # The kernel keeps the sign of a source; a polynomial through values that are not negative may not.
        below = np.any((values[:, inside] < 0) & (np.min(self.values[panel], axis=2).T >= 0), axis=0)
        if np.any(below):
            wrong = np.flatnonzero(inside)[below]
            exact, eta = self._kernel(q[wrong])
            missed = np.max(np.abs(values[:, wrong]-exact)-errors[:, wrong]-eta, axis=0)
            if np.any(missed > 0):
                raise DopplerConvergenceError("panel-verification-failed", "a polynomial misses the kernel by more "
                                              "than it declares", energy=float(q[wrong][np.argmax(missed)]))
            values[:, wrong], errors[:, wrong] = exact, eta
        return values, errors
