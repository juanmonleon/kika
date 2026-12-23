#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* The greedy sweep of thin.py, step for step: the same candidates in the same
   order and the same three IEEE operations per point, so the same points kept. */

typedef struct {
    const double *x, *ys, *rtol, *atol;
    const int64_t *order, *starts;
    Py_ssize_t n, rows;
} Table;

static Py_ssize_t active_rows(const Table *t, Py_ssize_t j)
{
    Py_ssize_t lo = 0, hi = t->rows;
    while (lo < hi) {
        Py_ssize_t mid = (lo + hi) / 2;
        if (t->starts[mid] <= j) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static int fits(const Table *t, Py_ssize_t i, Py_ssize_t j)
{
    if (j <= i + 1) return 1;
    const double xi = t->x[i], xj = t->x[j];
    if (xj == xi) return 0;
    const double span = xj - xi, rt = t->rtol[i];
    const Py_ssize_t active = active_rows(t, j);
    for (Py_ssize_t a = 0; a < active; ++a) {
        const int64_t r = t->order[a];
        const double *row = t->ys + (Py_ssize_t)r * t->n;
        const double left = row[i], rise = row[j] - left, at = t->atol[r];
        for (Py_ssize_t k = i + 1; k < j; ++k) {
            const double s = (t->x[k] - xi) / span;
            const double chord = left + rise * s;
            const double actual = row[k];
            if (!(fabs(chord - actual) <= rt * fabs(actual) + at)) return 0;
        }
    }
    return 1;
}

static Py_ssize_t sweep(const Table *t, const uint8_t *mandatory, int64_t *next, int64_t *kept)
{
    const Py_ssize_t n = t->n;
    int64_t upcoming = n - 1;
    for (Py_ssize_t k = n - 1; k >= 0; --k) {
        next[k] = upcoming;
        if (mandatory[k]) upcoming = k;
    }
    Py_ssize_t count = 0, i = 0;
    kept[count++] = 0;
    while (i < n - 1) {
        const Py_ssize_t limit = next[i];
        Py_ssize_t step = 1, good = i + 1;
        for (;;) {
            Py_ssize_t candidate = i + 2 * step;
            if (candidate > limit) candidate = limit;
            if (candidate <= good) break;
            if (fits(t, i, candidate)) {
                good = candidate;
                if (candidate == limit) break;
                step *= 2;
            } else {
                Py_ssize_t lo = good, hi = candidate;
                while (hi - lo > 1) {
                    const Py_ssize_t mid = (lo + hi) / 2;
                    if (fits(t, i, mid)) lo = mid; else hi = mid;
                }
                good = lo;
                break;
            }
        }
        kept[count++] = good;
        i = good;
    }
    return count;
}

static int typed(Py_buffer *b, const char *code, Py_ssize_t itemsize)
{
    const char *f = b->format ? b->format : "";
    if (*f == '=' || *f == '@' || *f == '<') ++f;
    return b->itemsize == itemsize && strcmp(f, code) == 0 && b->len % itemsize == 0
        && (uintptr_t)b->buf % (uintptr_t)itemsize == 0;
}

/* thin(x, ys, rtol, atol, mandatory, order, starts, next, kept) -> number kept */
static PyObject *thin(PyObject *self, PyObject *args)
{
    enum { N = 9 };
    PyObject *objects[N];
    Py_buffer b[N];
    memset(b, 0, sizeof b);
    static const char *codes[N] = {"d", "d", "d", "d", "B", "q", "q", "q", "q"};
    static const Py_ssize_t sizes[N] = {8, 8, 8, 8, 1, 8, 8, 8, 8};
    PyObject *result = NULL;
    int got = 0;
    if (!PyArg_ParseTuple(args, "OOOOOOOOO", &objects[0], &objects[1], &objects[2], &objects[3],
                          &objects[4], &objects[5], &objects[6], &objects[7], &objects[8]))
        return NULL;
    while (got < N) {
        int flags = PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | (got >= 7 ? PyBUF_WRITABLE : 0);
        if (PyObject_GetBuffer(objects[got], &b[got], flags) < 0) goto done;
        const char *f = b[got].format ? b[got].format : "";
        int q_as_l = codes[got][0] == 'q' && sizeof(long) == 8
            && (strcmp(f, "l") == 0 || strcmp(f, "=l") == 0 || strcmp(f, "<l") == 0);
        int ok = typed(&b[got], codes[got], sizes[got]) || q_as_l;
        ++got;
        if (!ok) {
            PyErr_SetString(PyExc_ValueError, "thin: contiguous float64, uint8 and int64 buffers expected");
            goto done;
        }
    }
    Table t;
    t.n = b[0].len / 8;
    t.rows = b[3].len / 8;
    if (t.n < 3 || b[1].len != t.n * t.rows * 8 || b[2].len != t.n * 8 || b[4].len != t.n
        || b[5].len != t.rows * 8 || b[6].len != t.rows * 8 || b[7].len != t.n * 8 || b[8].len != t.n * 8) {
        PyErr_SetString(PyExc_ValueError, "thin: buffer sizes do not match the grid and the rows");
        goto done;
    }
    t.x = b[0].buf; t.ys = b[1].buf; t.rtol = b[2].buf; t.atol = b[3].buf;
    t.order = b[5].buf; t.starts = b[6].buf;
    for (Py_ssize_t r = 0; r < t.rows; ++r) {
        if (t.order[r] < 0 || t.order[r] >= t.rows || (r && t.starts[r] < t.starts[r - 1])) {
            PyErr_SetString(PyExc_ValueError, "thin: order must index the rows and starts must ascend");
            goto done;
        }
    }
    Py_ssize_t count;
    Py_BEGIN_ALLOW_THREADS
    count = sweep(&t, b[4].buf, b[7].buf, b[8].buf);
    Py_END_ALLOW_THREADS
    result = PyLong_FromSsize_t(count);
done:
    for (int j = 0; j < got; ++j) PyBuffer_Release(&b[j]);
    return result;
}

static PyMethodDef methods[] = {
    {"thin", thin, METH_VARARGS, "The points thin_common_grid keeps, written into the last buffer; returns how many."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_thin_native", NULL, -1, methods};
PyMODINIT_FUNC PyInit__thin_native(void)
{
    PyObject *m = PyModule_Create(&module);
    if (m && PyModule_AddIntConstant(m, "API_VERSION", 1) < 0) { Py_DECREF(m); return NULL; }
    return m;
}
