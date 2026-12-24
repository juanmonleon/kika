#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The two integrals of boosted.py's _Emission, _zone and joint. The first one: the density in the laboratory of a product stated in the
 * centre of mass, over an interval of its energy at one cosine. Operation for operation but for the order of the sums. */

typedef struct {
    Py_ssize_t nodes, columns, order, arounds, slopes;
    const double *energies, *values, *s, *w, *around, *slopeX, *slopeY;
    double sinh_, less, mass, low, high, weight;
    int histogram, kalbach;
} Law;

/* The interval of an increasing table x falls in, as searchsorted(side="right") - 1 kept inside, from a first guess. */
static Py_ssize_t between(const double *x, Py_ssize_t n, double at, Py_ssize_t i)
{
    if (at >= x[i] && at < x[i + 1]) return i;
    Py_ssize_t lo = 0, hi = n;
    while (lo < hi) {
        const Py_ssize_t mid = (lo + hi) / 2;
        if (x[mid] <= at) lo = mid + 1; else hi = mid;
    }
    --lo;
    return lo < 0 ? 0 : lo > n - 2 ? n - 2 : lo;
}

static double interpolated(const double *x, const double *y, Py_ssize_t n, double at)
{
    if (at <= x[0]) return y[0];
    if (at >= x[n - 1]) return y[n - 1];
    const Py_ssize_t i = between(x, n, at, 0);
    return y[i] + (at - x[i]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
}

/* The slope of ENDF-6 eq. 6.5: slopeX holds (per eV, separation energy, the three coefficients in the energy of the channel, factor). */
static double slope(const Law *t, double e)
{
    if (t->slopeY) return interpolated(t->slopeX, t->slopeY, t->slopes, e);
    const double *k = t->slopeX, b = k[0] * e + k[1], mev = e / 1.0e6, b2 = b * b;
    double boost = 4.0;
    if (mev > 0.0) {
        boost = 9.3 / sqrt(mev);
        boost = boost < 1.0 ? 1.0 : boost > 4.0 ? 4.0 : boost;
    }
    return (k[2] * b + k[3] * b2 * b + k[4] * b2 * b2) * k[5] * boost;
}

static double density(const Law *t, double e, double mu, Py_ssize_t *hint)
{
    const Py_ssize_t i = *hint = between(t->energies, t->nodes, e, *hint), n = t->columns;
    const double *a = t->values + i * n, *b = a + n, h = t->energies[i + 1] - t->energies[i];
    const double r = t->histogram || !(h > 0) ? 0.0 : (e - t->energies[i]) / h;
    if (t->kalbach) {
        const double f = (1.0 - r) * a[0] + r * b[0], part = (1.0 - r) * a[1] + r * b[1];
        if (f == 0.0) return 0.0;
        double k = slope(t, e);
        if (k < 1.0e-9) k = 1.0e-9;
        return f * ((1.0 - part) / 2.0 + part * k * exp(k * (mu - 1.0)) / -expm1(-2.0 * k));
    }
    double out = (1.0 - r) * a[0] + r * b[0], before = 1.0, now = mu;
    for (Py_ssize_t l = 1; l < n; ++l) {
        out += ((1.0 - r) * a[l] + r * b[l]) * now;
        const double after = ((double)(2 * l + 1) * mu * now - (double)l * before) / (double)(l + 1);
        before = now;
        now = after;
    }
    return out > 0.0 ? out : 0.0;
}

/* Sorts x by merging the runs it already comes in, a few long ones here; spare is as long as x. */
static void sort(double *x, Py_ssize_t n, double *spare)
{
    for (Py_ssize_t i = 0, end; i < n; i = end) {
        end = i + 1;
        while (end < n && x[end] < x[end - 1]) ++end;
        for (Py_ssize_t a = i, b = end - 1; a < b; ++a, --b) { const double swap = x[a]; x[a] = x[b]; x[b] = swap; }
        while (end < n && x[end] >= x[end - 1]) ++end;
    }
    double *from = x, *to = spare;
    for (;;) {
        Py_ssize_t start = 0, k = 0, runs = 0;
        while (start < n) {
            Py_ssize_t middle = start + 1, end;
            while (middle < n && from[middle] >= from[middle - 1]) ++middle;
            for (end = middle < n ? middle + 1 : n; end < n && from[end] >= from[end - 1];) ++end;
            Py_ssize_t i = start, j = middle;
            while (i < middle && j < end) {
                const int second = from[j] < from[i];
                to[k++] = second ? from[j] : from[i];
                j += second;
                i += !second;
            }
            while (i < middle) to[k++] = from[i++];
            while (j < end) to[k++] = from[j++];
            start = end;
            ++runs;
        }
        double *swap = from; from = to; to = swap;
        if (runs <= 1) break;
    }
    if (from != x) memcpy(x, from, (size_t)n * sizeof(double));
}

static double clipped(double x, double low, double high) { return x < low ? low : x > high ? high : x; }

static double integral(const Law *t, const double *stated, double a, double b, double mu, double *cuts, double *spare)
{
    const double m = t->mass, sh = t->sinh_, less = t->less, ch = 1.0 + less, low = t->low, high = t->high;
    const double sine = (1.0 - mu) * (1.0 + mu), across = sh * sh * sine, root1 = sqrt(1.0 + across);
    const double turn = m * (sh * mu) * (sh * mu) / (root1 * (ch + root1));
    double under = a + less * (a + m) - sh * sqrt(a * (a + 2.0 * m)) * mu;
    double over = b + less * (b + m) - sh * sqrt(b * (b + 2.0 * m)) * mu;
    if (under > over) { const double swap = under; under = over; over = swap; }
    if (mu > 0 && turn > a && turn < b) under = m * across / (1.0 + root1);
    if (!(b > a) || !(over > low) || !(under < high)) return 0.0;
    Py_ssize_t count = 0, j = 0, stop = t->nodes;
    while (j < stop) {                                      /* searchsorted(under, "right") */
        const Py_ssize_t mid = (j + stop) / 2;
        if (stated[mid] <= under) j = mid + 1; else stop = mid;
    }
    cuts[count++] = a;
    cuts[count++] = b;
    for (j = j > 0 ? j - 1 : 0; j < t->nodes; ++j) {
        const double ec = stated[j], inside = ec * (ec + 2.0 * m) - m * m * across;
        const double root = sqrt(inside > 0.0 ? inside : 0.0) * sh * mu, middle = ch * ec + m * (less - across);
        cuts[count++] = clipped((middle + root) / (1.0 + across), a, b);
        cuts[count++] = clipped((middle - root) / (1.0 + across), a, b);
        if (ec >= over) break;
    }
    if (!t->arounds) cuts[count++] = clipped(turn, a, b);
    for (Py_ssize_t k = 0; k < t->arounds; ++k) cuts[count++] = clipped(turn * t->around[k], a, b);
    sort(cuts, count, spare);
    const double scale = (high - low) / (t->energies[t->nodes - 1] - t->energies[0]);
    double whole = 0.0;
    Py_ssize_t hint = 0;
    double left = sqrt(cuts[0]);
    for (Py_ssize_t k = 1; k < count; ++k) {
        const double right = sqrt(cuts[k]), h = right - left;
        if (h != 0.0) {
            double panel = 0.0;
            for (Py_ssize_t q = 0; q < t->order; ++q) {
                const double v = left + h * t->s[q], T = v * v, p = sqrt(T * (T + 2.0 * m));
                const double along = ch * p * mu - sh * (T + m);
                double pc = sqrt(along * along + p * p * sine);
                if (pc < 1.0e-15 * p + 1.0e-150) pc = 1.0e-15 * p + 1.0e-150;
                const double tc = pc * pc / (sqrt(pc * pc + m * m) + m);
                if (tc < low || tc > high) continue;
                const double e = clipped(t->energies[0] + (tc - low) / scale, t->energies[0], t->energies[t->nodes - 1]);
                panel += density(t, e, clipped(along / pc, -1.0, 1.0), &hint) * (p / pc) * 2.0 * v * h * t->w[q];
            }
            whole += panel;
        }
        left = right;
    }
    return whole / scale;
}

/* The integral from -1 to mu of the density at an energy: (table) filled by read_at. */
typedef struct { double f, *c, part, slope, whole; } Shape;

static void read_at(const Law *t, double e, Py_ssize_t *hint, Shape *out)
{
    const Py_ssize_t i = *hint = between(t->energies, t->nodes, e, *hint), n = t->columns;
    const double *a = t->values + i * n, *b = a + n, h = t->energies[i + 1] - t->energies[i];
    const double r = t->histogram || !(h > 0) ? 0.0 : (e - t->energies[i]) / h;
    if (t->kalbach) {
        out->f = (1.0 - r) * a[0] + r * b[0];
        out->part = (1.0 - r) * a[1] + r * b[1];
        out->slope = slope(t, e);
        if (out->slope < 1.0e-9) out->slope = 1.0e-9;
        out->whole = 0.0;
        return;
    }
    for (Py_ssize_t l = 0; l < n; ++l) out->c[l] = (1.0 - r) * a[l] + r * b[l];
    out->f = 2.0 * out->c[0];
}

static double below(const Law *t, Shape *s, double mu)
{
    if (t->kalbach) {
        const double a = s->slope, r = s->part;
        if (s->whole == 0.0) s->whole = expm1(-2.0 * a);
        return s->f * ((1.0 - r) * (1.0 + mu) / 2.0 + r * exp(a * (mu - 1.0)) * expm1(-a * (1.0 + mu)) / s->whole);
    }
    if (!(s->f > 0)) return 0.0;
    double out = s->c[0] * (1.0 + mu), before = 1.0, now = mu;
    for (Py_ssize_t l = 1; l < t->columns; ++l) {
        const double after = ((double)(2 * l + 1) * mu * now - (double)l * before) / (double)(l + 1);
        out += s->c[l] * (after - before) / (double)(2 * l + 1);
        before = now;
        now = after;
    }
    return out;
}

/* _Emission._atEnergy and _atCosine. */
static double at_energy(const Law *t, double tc, double T)
{
    if (tc < 1.0e-150) tc = 1.0e-150;
    return clipped((T - tc - t->less * (tc + t->mass)) / (t->sinh_ * sqrt(tc * (tc + 2.0 * t->mass))), -1.0, 1.0);
}

static void at_cosine(const Law *t, double tc, double mu, double *upper, double *lower)
{
    const double ch = 1.0 + t->less;
    if (tc < 1.0e-150) tc = 1.0e-150;
    double g = t->sinh_ / ch * (tc + t->mass) / sqrt(tc * (tc + 2.0 * t->mass));
    if (g > 1.0e8) g = 1.0e8;
    const double s = ch * ch * (1.0 - mu * mu), square = mu * mu + s * (1.0 - g * g);
    const double root = fabs(mu) * sqrt(square > 0.0 ? square : 0.0);
    const int slow = g > 1.0, never = slow && (square < 0 || mu <= 0);
    *upper = never ? -1.0 : clipped(((mu >= 0 ? root : -root) - s * g) / (mu * mu + s), -1.0, 1.0);
    *lower = slow && !never ? clipped((-root - s * g) / (mu * mu + s), -1.0, 1.0) : -1.0;
}

/* searchsorted(side="left"), from the place of a value near this one. */
static Py_ssize_t first_at(const double *x, Py_ssize_t n, double at, Py_ssize_t near)
{
    Py_ssize_t lo = near, hi = near, step = 1;
    if (near < n && x[near] < at) {
        for (hi = near + 1; hi < n && x[hi] < at; step *= 2) { lo = hi + 1; hi += step; }
        if (hi > n) hi = n;
    } else {
        for (lo = near - 1; lo >= 0 && x[lo] >= at; step *= 2) { hi = lo; lo -= step; }
        lo = lo < 0 ? 0 : lo + 1;
    }
    while (lo < hi) {
        const Py_ssize_t mid = (lo + hi) / 2;
        if (x[mid] < at) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/* _Emission.joint for one law: adds to out (rows T, columns mu) and returns the integral of the law. */
static double joint_cumulative(const Law *t, const double *T, Py_ssize_t rows, const double *mu, Py_ssize_t columns,
                               const double *even, Py_ssize_t evens, const double *widths, Py_ssize_t cones,
                               double *out, double *work, Shape *shape)
{
    const double m = t->mass, sh = t->sinh_, less = t->less, ch = 1.0 + less, rest = m * less;
    const double e0 = t->energies[0], e1 = t->energies[t->nodes - 1], scale = (t->high - t->low) / (e1 - e0);
    const Py_ssize_t most = t->nodes + evens + cones + 2 * rows + 2 * columns + 2 * rows + 2;
    double *nodes = work, *first = nodes + t->nodes, *last = first + rows, *cone = last + rows, *start = cone + columns,
           *change = start + rows * columns, *gained = change + rows * columns, *cut = gained + 2 * rows * columns,
           *lower = cut + most, *between_ = lower + most, *spare = between_ + most;
    double whole = 0.0, furthest = 0.0;
    for (Py_ssize_t k = 0; k < t->nodes; ++k) nodes[k] = sqrt(t->low + (t->energies[k] - e0) * scale);
    for (Py_ssize_t j = 0; j < columns; ++j) {
        const double p = m > 0 ? m * sh * sqrt((1.0 - mu[j]) * (1.0 + mu[j])) : 0.0;
        cone[j] = sqrt(mu[j] > 0 ? p * p / (sqrt(p * p + m * m) + m + 1.0e-300) : rest);
    }
    for (Py_ssize_t i = 0; i < rows; ++i) {
        const double p = sqrt(T[i] * (T[i] + 2.0 * m)), along = T[i] + less * (T[i] + m);
        double a = along - sh * p, b = along + sh * p;
        first[i] = sqrt(clipped(a > 0.0 ? a : 0.0, t->low, t->high));
        last[i] = sqrt(clipped(b > 0.0 ? b : 0.0, t->low, t->high));
        if (last[i] > furthest) furthest = last[i];
        Py_ssize_t count = 0;
        cut[count++] = first[i];
        cut[count++] = last[i];
        for (Py_ssize_t k = 0; k < t->nodes; ++k) if (nodes[k] > first[i] && nodes[k] < last[i]) cut[count++] = nodes[k];
        for (Py_ssize_t j = 0; j < columns; ++j) {
            const double x = ch * p * mu[j] - sh * (T[i] + m);
            double pc = sqrt(x * x + p * p * ((1.0 - mu[j]) * (1.0 + mu[j])));
            if (pc < 1.0e-15 * p + 1.0e-150) pc = 1.0e-15 * p + 1.0e-150;
            const double tc = pc * pc / (sqrt(pc * pc + m * m) + m);
            const double c = clipped(sqrt(clipped(tc, t->low, t->high)), first[i], last[i]);
            double s = cone[j] > first[i] ? cone[j] : first[i];
            if (s > c) s = c;
            change[i * columns + j] = c;
            start[i * columns + j] = s;
        }
        for (Py_ssize_t j = 0; j < columns; ++j) cut[count++] = change[i * columns + j];
        for (Py_ssize_t j = 0; j < columns; ++j) cut[count++] = start[i * columns + j];
        sort(cut, count, spare);
        Py_ssize_t hint = 0;
        lower[0] = 0.0;
        for (Py_ssize_t k = 1; k < count; ++k) {
            const double h = cut[k] - cut[k - 1];
            double panel = 0.0;
            if (h != 0.0) for (Py_ssize_t q = 0; q < t->order; ++q) {
                const double v = cut[k - 1] + h * t->s[q], tc = v * v;
                read_at(t, clipped(e0 + (tc - t->low) / scale, e0, e1), &hint, shape);
                panel += below(t, shape, at_energy(t, tc, T[i])) * 2.0 * v * h * t->w[q];
            }
            lower[k] = lower[k - 1] + panel / scale;
        }
        Py_ssize_t changes = 0, starts = 0;
        for (Py_ssize_t j = 0; j < columns; ++j) {
            changes = first_at(cut, count, change[i * columns + j], changes);
            starts = first_at(cut, count, start[i * columns + j], starts);
            const double at = lower[changes];
            gained[2 * (i * columns + j)] = at - lower[starts];
            gained[2 * (i * columns + j) + 1] = lower[count - 1] - at;
        }
    }
    for (Py_ssize_t j = 0; j < columns; ++j) {
        Py_ssize_t count = 0;
        for (Py_ssize_t k = 0; k < t->nodes; ++k) cut[count++] = nodes[k];
        for (Py_ssize_t k = 0; k < evens; ++k) if (even[k] >= nodes[0] && even[k] <= nodes[t->nodes - 1]) cut[count++] = even[k];
        for (Py_ssize_t k = 0; k < cones; ++k) {
            const double x = cone[j] * widths[k];
            if (m > 0 && x >= nodes[0] && x <= nodes[t->nodes - 1]) cut[count++] = x;
        }
        for (Py_ssize_t i = 0; i < rows; ++i) cut[count++] = first[i];
        for (Py_ssize_t i = 0; i < rows; ++i) cut[count++] = last[i];
        for (Py_ssize_t i = 0; i < rows; ++i) cut[count++] = start[i * columns + j];
        for (Py_ssize_t i = 0; i < rows; ++i) cut[count++] = change[i * columns + j];
        sort(cut, count, spare);
        Py_ssize_t hint = 0;
        lower[0] = between_[0] = 0.0;
        for (Py_ssize_t k = 1; k < count && (j == 0 || cut[k - 1] < furthest); ++k) {
            const double h = cut[k] - cut[k - 1];
            double under = 0.0, inside = 0.0;
            if (h != 0.0) for (Py_ssize_t q = 0; q < t->order; ++q) {
                const double v = cut[k - 1] + h * t->s[q], tc = v * v, share = 2.0 * v * h * t->w[q];
                double top, bottom;
                read_at(t, clipped(e0 + (tc - t->low) / scale, e0, e1), &hint, shape);
                at_cosine(t, tc, mu[j], &top, &bottom);
                const double least = bottom > -1.0 ? below(t, shape, bottom) : 0.0;
                under += least * share;
                inside += ((top > -1.0 ? below(t, shape, top) : 0.0) - least) * share;
                if (j == 0) whole += shape->f * share;
            }
            lower[k] = lower[k - 1] + under / scale;
            between_[k] = between_[k - 1] + inside / scale;
        }
        Py_ssize_t firsts = 0, place[3] = {0, 0, 0};
        for (Py_ssize_t i = 0; i < rows; ++i) {
            const Py_ssize_t at = i * columns + j;
            const double ends[3] = {start[at], change[at], last[i]};
            firsts = first_at(cut, count, first[i], firsts);
            for (int side = 0; side < 3; ++side) place[side] = first_at(cut, count, ends[side], place[side]);
            double found = T[i] >= rest ? between_[firsts] : 0.0;
            for (int side = 0; side < 2; ++side) {
                const double v = (ends[side] + ends[side + 1]) / 2.0, tc = v * v, limit = at_energy(t, tc, T[i]);
                const Py_ssize_t from = place[side], to = place[side + 1];
                double top, bottom;
                at_cosine(t, tc, mu[j], &top, &bottom);
                if (limit >= top) found += between_[to] - between_[from];
                else if (!(limit <= bottom)) found += gained[2 * at + side] - (lower[to] - lower[from]);
            }
            out[at] += t->weight * found;
        }
    }
    return whole / scale;
}

/* zone(a, b, mu, energies, values, slopeX, slopeY, s, w, around, frame, out): adds weight times the integrals to out.
 * joint(T, even, mu, ..., s, w, cone, frame, out): the same for the joint cumulative; returns the integral of the law. */
static PyObject *called(PyObject *args, int joint)
{
    enum { N = 12 };
    PyObject *objects[N];
    Py_buffer b[N];
    memset(b, 0, sizeof b);
    PyObject *result = NULL;
    double *scratch = NULL;
    int got = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOO", &objects[0], &objects[1], &objects[2], &objects[3], &objects[4], &objects[5],
                          &objects[6], &objects[7], &objects[8], &objects[9], &objects[10], &objects[11]))
        return NULL;
    while (got < N) {
        const int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | (got == N - 1 ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(objects[got], &b[got], flags) < 0) goto done;
        const char *f = b[got].format ? b[got].format : "";
        if (*f == '=' || *f == '@' || *f == '<') ++f;
        const int ok = b[got].itemsize == 8 && strcmp(f, "d") == 0 && (uintptr_t)b[got].buf % 8 == 0;
        ++got;
        if (!ok) {
            PyErr_SetString(PyExc_ValueError, "contiguous float64 buffers expected");
            goto done;
        }
    }
    Law t;
    const Py_ssize_t rows = b[0].len / 8;
    t.nodes = b[3].len / 8;
    t.order = b[7].len / 8;
    t.arounds = b[9].len / 8;
    t.slopes = b[5].len / 8;
    const double *frame = b[10].buf;
    const Py_ssize_t columns = b[2].len / 8;
    if ((joint ? b[11].len != rows * b[2].len : b[1].len != b[0].len || b[2].len != b[0].len || b[11].len != b[0].len) || t.nodes < 2 || b[4].len == 0
        || b[4].len % b[3].len || b[8].len != b[7].len || b[10].len != 8 * 8 || (b[6].len && b[6].len != b[5].len)) {
        PyErr_SetString(PyExc_ValueError, "buffer sizes do not match");
        goto done;
    }
    t.columns = b[4].len / b[3].len;
    t.energies = b[3].buf; t.values = b[4].buf; t.slopeX = b[5].buf; t.slopeY = b[6].len ? b[6].buf : NULL;
    t.s = b[7].buf; t.w = b[8].buf; t.around = b[9].buf;
    t.sinh_ = frame[0]; t.less = frame[1]; t.mass = frame[2]; t.low = frame[3]; t.high = frame[4]; t.weight = frame[5];
    t.histogram = frame[6] != 0.0;
    t.kalbach = frame[7] != 0.0;
    if (t.kalbach && (t.columns != 2 || (t.slopeY ? t.slopes < 2 : t.slopes != 6))) {
        PyErr_SetString(PyExc_ValueError, "Kalbach's law has two columns and a slope");
        goto done;
    }
    const Py_ssize_t evens = b[1].len / 8, most = t.nodes + evens + t.arounds + 4 * rows + 2 * columns + 2;
    scratch = PyMem_Malloc((size_t)(joint ? t.columns + t.nodes + 2 * rows + columns + 4 * rows * columns + 4 * most
                                          : t.nodes + 2 * (2 * t.nodes + t.arounds + 3)) * sizeof(double));
    if (!scratch) { PyErr_NoMemory(); goto done; }
    const double *a = b[0].buf, *upper = b[1].buf, *mu = b[2].buf;
    double *out = b[11].buf, *stated = scratch, *cuts = scratch + t.nodes, *spare = cuts + 2 * t.nodes + t.arounds + 3;
    if (joint) {
        Shape shape = {0.0, scratch, 0.0, 0.0, 0.0};
        double whole;
        Py_BEGIN_ALLOW_THREADS
        whole = joint_cumulative(&t, a, rows, mu, columns, upper, evens, t.around, t.arounds, out, scratch + t.columns, &shape);
        Py_END_ALLOW_THREADS
        result = PyFloat_FromDouble(whole);
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    const double scale = (t.high - t.low) / (t.energies[t.nodes - 1] - t.energies[0]);
    for (Py_ssize_t k = 0; k < t.nodes; ++k) stated[k] = t.low + (t.energies[k] - t.energies[0]) * scale;
    for (Py_ssize_t i = 0; i < rows; ++i) out[i] += t.weight * integral(&t, stated, a[i], upper[i], mu[i], cuts, spare);
    Py_END_ALLOW_THREADS
    result = Py_NewRef(Py_None);
done:
    PyMem_Free(scratch);
    for (int j = 0; j < got; ++j) PyBuffer_Release(&b[j]);
    return result;
}

static PyObject *zone(PyObject *self, PyObject *args) { return called(args, 0); }
static PyObject *joint(PyObject *self, PyObject *args) { return called(args, 1); }

static PyMethodDef methods[] = {
    {"joint", joint, METH_VARARGS, "Adds to the last buffer the joint cumulative of _Emission.joint for one law; returns its integral."},
    {"zone", zone, METH_VARARGS, "Adds to the last buffer the integrals of _Emission._zone for one law."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_boosted_native", NULL, -1, methods};
PyMODINIT_FUNC PyInit__boosted_native(void)
{
    PyObject *m = PyModule_Create(&module);
    if (m && PyModule_AddIntConstant(m, "API_VERSION", 2) < 0) { Py_DECREF(m); return NULL; }
    return m;
}
