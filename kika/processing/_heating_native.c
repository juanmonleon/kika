#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _WIN32
#include <windows.h>
#endif

/* NumPy's power is the C runtime's pow: glibc's on Linux, the Universal CRT's
 * (ucrtbase.dll) on Windows. MinGW links its own pow, 1 ulp apart on some
 * arguments, so on Windows the UCRT's is looked up at import. */
typedef double (*pow_function)(double, double);
static pow_function crt_pow = pow;
/* NumPy's cbrt is the C runtime's too, looked up the same way. */
typedef double (*cbrt_function)(double);
static cbrt_function crt_cbrt = cbrt;
static cbrt_function crt_tanh = tanh;   /* NumPy's tanh, the C runtime's as well */

/* lindhard's ep^(1/6) and ep^(3/4) as heating._lindhardPowers forms them:
 * sqrt(cbrt(ep)) and s*sqrt(s), s = sqrt(ep). */
static inline void lindhard_powers(double ep, double *sixth, double *threeQuarters)
{
    double s = sqrt(ep);
    *sixth = sqrt(crt_cbrt(ep));
    *threeQuarters = s * sqrt(s);
}

/* The damage quadratures of kika.processing.heating, operation for operation:
 * each line keeps the NumPy expression's order of operations, np.interp's
 * branches and np.sum's pairwise summation, so the result is bit for bit the
 * reference path's. No fused operations (the build uses strict floating point). */

/* NumPy's pairwise summation (DOUBLE_pairwise_sum), from 0. */
static double pairwise_sum(const double *a, Py_ssize_t n)
{
    if (n < 8) {
        double res = 0.;
        for (Py_ssize_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        Py_ssize_t i;
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    Py_ssize_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

/* np.sum of a whole contiguous array. NumPy before 2.x reduced it over buffers
 * of NPY_BUFSIZE (8192) elements, each summed pairwise and accumulated in order;
 * NumPy 2.5 sums the whole array pairwise at once. Which one the NumPy kika runs
 * with does is measured when heating.py loads (set_sum_buffer): 0 is the whole
 * array, else the buffer length. */
static Py_ssize_t sum_buffer = 0;

static double numpy_total(const double *a, Py_ssize_t n)
{
    if (sum_buffer <= 0) return pairwise_sum(a, n);
    double res = 0.;
    for (Py_ssize_t k = 0; k < n; k += sum_buffer)
        res += pairwise_sum(a + k, (n - k) < sum_buffer ? (n - k) : sum_buffer);
    return res;
}

/* set_sum_buffer(n): how numpy_total sums (0, the whole array; else per buffer of n). */
static PyObject *set_sum_buffer(PyObject *self, PyObject *args)
{
    Py_ssize_t n;
    if (!PyArg_ParseTuple(args, "n", &n)) return NULL;
    if (n < 0) { PyErr_SetString(PyExc_ValueError, "native heating: a buffer length is >= 0"); return NULL; }
    sum_buffer = n;
    Py_RETURN_NONE;
}

/* total(a, buffer): numpy_total of a with that buffer, to measure NumPy's against. */
static int get_vector(PyObject *object, Py_buffer *view, const char *what);
static PyObject *total(PyObject *self, PyObject *args)
{
    PyObject *object;
    Py_ssize_t n;
    Py_buffer b = {0};
    if (!PyArg_ParseTuple(args, "On", &object, &n)) return NULL;
    if (get_vector(object, &b, "a") < 0) { if (b.obj) PyBuffer_Release(&b); return NULL; }
    Py_ssize_t saved = sum_buffer;
    sum_buffer = n;
    double res = numpy_total(b.buf, b.len / (Py_ssize_t)sizeof(double));
    sum_buffer = saved;
    PyBuffer_Release(&b);
    return PyFloat_FromDouble(res);
}

/* np.maximum(a, b): a >= b or a is NaN gives a. */
static inline double np_maximum(double a, double b) { return (a >= b || isnan(a)) ? a : b; }
static inline double np_minimum(double a, double b) { return (a <= b || isnan(a)) ? a : b; }

/* kika.processing.heating.lindhard on one recoil, el and fl from the caller. */
static inline double lindhard1(double E, double el, double fl, double ed)
{
    double ep = np_maximum(E, 0.);
    ep /= el;
    double out, term;
    lindhard_powers(ep, &out, &term);
    out *= 3.4008;
    term *= 0.40244;
    out += term;
    out += ep;
    out *= fl;
    out += 1.0;
    out = E / out;
    return (out >= ed) ? out : 0.;
}

/* The active displacement model (kika.processing.heating.DisplacementModel):
 * mode 0 is MT444's damage energy, 1 NRT, 2 arc-dpa; Ed, b, c its constants. */
typedef struct { int mode; double Ed, b, c, high, coefficient; } displacement_model;

/* The constants of a model, once per call: (1 - c)/(2Ed/0.8)^b is the same value
 * NumPy forms at every recoil, so hoisting it changes no bit. */
static inline void displacement_prepare(displacement_model *m)
{
    m->high = 2. * m->Ed / 0.8;
    m->coefficient = (m->mode == 2) ? (1. - m->c) / crt_pow(m->high, m->b) : 0.;
}

/* DisplacementModel.count on one damage energy, in NumPy's order of operations. */
static inline double displacements1(double T, const displacement_model *m)
{
    double n = (0.8 * T) / (2. * m->Ed);
    if (m->mode == 2) n = n * (m->coefficient * crt_pow(T, m->b) + m->c);
    return (T < m->Ed) ? 0. : ((T < m->high) ? 1. : n);
}

/* lindhard1, or the displacements of its damage energy. */
static inline double damage1(double E, double el, double fl, double ed, const displacement_model *m)
{
    if (m->mode == 0) return lindhard1(E, el, fl, ed);
    double ep = np_maximum(E, 0.);
    ep /= el;
    double out, term;
    lindhard_powers(ep, &out, &term);
    out *= 3.4008;
    term *= 0.40244;
    out += term;
    out += ep;
    out *= fl;
    out += 1.0;
    out = E / out;
    return displacements1(out, m);
}

/* np.interp(q, x, p) for one point (finite tables, default left/right). */
static inline double np_interp1(double q, const double *x, const double *p, Py_ssize_t n)
{
    if (isnan(q)) return q;
    if (q < x[0]) return p[0];
    if (q > x[n - 1]) return p[n - 1];
    Py_ssize_t lo = 0, hi = n;          /* largest j with x[j] <= q */
    while (hi - lo > 1) {
        Py_ssize_t mid = lo + (hi - lo) / 2;
        if (x[mid] <= q) lo = mid; else hi = mid;
    }
    Py_ssize_t j = lo;
    if (j == n - 1) return p[j];
    if (x[j] == q) return p[j];
    double slope = (p[j + 1] - p[j]) / (x[j + 1] - x[j]);
    double res = slope * (q - x[j]) + p[j];
    if (isnan(res)) {
        res = slope * (q - x[j + 1]) + p[j + 1];
        if (isnan(res) && p[j] == p[j + 1]) res = p[j];
    }
    return res;
}

/* np.searchsorted(x, q, side='right'): elements <= q. */
static inline Py_ssize_t search_right(double q, const double *x, Py_ssize_t n)
{
    Py_ssize_t lo = 0, hi = n;
    while (lo < hi) {
        Py_ssize_t mid = lo + (hi - lo) / 2;
        if (x[mid] <= q) lo = mid + 1; else hi = mid;
    }
    return lo;
}

static int get_vector(PyObject *object, Py_buffer *view, const char *what)
{
    if (PyObject_GetBuffer(object, view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS) < 0) return -1;
    if (view->itemsize != sizeof(double) || !view->format ||
        (strcmp(view->format, "d") && strcmp(view->format, "=d") && strcmp(view->format, "@d")) ||
        view->len % sizeof(double) || view->ndim > 1 || (uintptr_t)view->buf % sizeof(double)) {
        PyErr_Format(PyExc_ValueError, "native heating: %s must be a contiguous float64 vector", what);
        return -1;
    }
    return 0;
}

/* kika.processing.kinematics.Boost and _emissionLaw, in the Python's order of operations. */
#define NEUTRON_REST_ENERGY (1.00866491595 * 931.49410242e6)

typedef struct { double P, rootS, available, sinh, coshLess1, masses; } boost;

static inline boost boost_of(double E, double A)
{
    boost b;
    double m = NEUTRON_REST_ENERGY, M = A * NEUTRON_REST_ENERGY;
    b.P = sqrt(E * (E + 2.0 * m));
    double excess = 2.0 * M * E;
    b.rootS = sqrt((m + M) * (m + M) + excess);
    b.available = excess / (b.rootS + m + M);
    b.sinh = b.P / b.rootS;
    b.coshLess1 = b.P * b.P / (b.rootS * (b.rootS + E + m + M));
    b.masses = m + M;
    return b;
}

/* _twoBodyRecoil: the recoil is offset - slope mu. */
static inline void two_body_recoil(double E, double A, double Q, int elastic, double *offset, double *slope)
{
    boost b = boost_of(E, A);
    if (elastic) {
        *offset = *slope = A * NEUTRON_REST_ENERGY * b.P * b.P / (b.rootS * b.rootS);
        return;
    }
    double mass = NEUTRON_REST_ENERGY;
    double kinetic = np_maximum(b.available + Q, 0.);
    double partner = b.masses - Q - mass;
    double T = kinetic * (kinetic + 2.0 * partner) / (2.0 * (kinetic + mass + partner));
    double p = sqrt(T * (T + 2.0 * mass));
    double own = kinetic - T;
    *offset = own + b.coshLess1 * (own + partner);
    *slope = b.sinh * p;
}

typedef struct { double c0, c1, c2, s, twice, rest; } emission_law;

/* mode 0: the recoil of A from a lab emission; 1: a particle given in the centre of mass; 2: in the lab. */
static inline emission_law law_of(double E, double A, double mass, int mode)
{
    emission_law l = {0., 1., 0., 0., 2. * mass, 0.};
    if (mode == 2) return l;
    boost b = boost_of(E, A);
    if (mode == 0) {
        l.c0 = b.P * b.P; l.c1 = 2. * mass; l.c2 = 1.; l.s = 2. * b.P; l.rest = A * NEUTRON_REST_ENERGY;
    } else {
        l.c0 = b.coshLess1 * mass; l.c1 = 1. + b.coshLess1; l.s = b.sinh;
    }
    return l;
}

static inline double law_centre(const emission_law *l, double e) { return l->c0 + e * (l->c1 + l->c2 * e); }
static inline double law_spread(const emission_law *l, double e) { return l->s * sqrt(e * (e + l->twice)); }
static inline double law_energy(const emission_law *l, double value)
{
    return l->rest != 0. ? value / (sqrt(l->rest * l->rest + value) + l->rest) : value;
}
static inline double law_edge(const emission_law *l, double energy)
{
    return l->rest != 0. ? energy * (energy + 2. * l->rest) : energy;
}

static inline void law_cuts(const emission_law *l, double energy, double out[2])
{
    if (l->rest == 0.) {
        double centre = l->c0 + energy * l->c1, spread = l->s * sqrt(energy * (energy + l->twice));
        out[0] = centre - spread;
        out[1] = centre + spread;
        return;
    }
    double mass = 0.5 * l->twice, root = sqrt(law_edge(l, energy));
    for (int k = 0; k < 2; ++k) {
        double p = 0.5 * l->s + (k ? 1. : -1.) * root;
        out[k] = p * p / (sqrt(mass * mass + p * p) + mass);
    }
}

/* The sums of the chunk kernels, without the GIL: the Python-facing chunk
 * functions and the batches over incident energies below share them, so both
 * give the same bits. terms holds nc*n (times 3 for the joint sums), row m
 * (times 3). */

/* emission_chunk's sum. */
static double emission_sum1(const double *cuts, Py_ssize_t nk, const double *g, const double *w, Py_ssize_t n,
                            const double *mu, const double *wm, Py_ssize_t m, const double *x, const double *p,
                            Py_ssize_t nx, double low, double width, double oldwidth, const emission_law *law,
                            double edge, double el, double fl, double ed, int hist,
                            int lab, int noRecoil, const displacement_model *model, double *terms, double *row)
{
    Py_ssize_t nc = nk - 1;
    double edgeValue = law_edge(law, edge);
    for (Py_ssize_t i = 0; i < nc; ++i) {
        double aa = sqrt(cuts[i]), bb = sqrt(cuts[i + 1]);
        double half = (bb - aa) / 2;
        double mid = (aa + bb) / 2;
        for (Py_ssize_t j = 0; j < n; ++j) {
            double v = mid + half * g[j];
            double ep = v * v;
            double source = x[0] + ((ep - low) * oldwidth) / width;
            double density;
            if (hist) {
                Py_ssize_t pos = search_right(source, x, nx) - 1;
                if (pos < 0) pos = 0;
                if (pos > nx - 2) pos = nx - 2;
                density = p[pos];
            } else {
                density = np_interp1(source, x, p, nx);
            }
            double angular;
            if (lab) {
                angular = noRecoil ? 0. : damage1(ep, el, fl, ed, model);
            } else {
                double centre = law_centre(law, ep), spread = law_spread(law, ep);
                double last = (spread > 0) ? (centre - edgeValue) / spread : 1.;
                last = np_minimum(np_maximum(last, -1.), 1.);
                for (Py_ssize_t k = 0; k < m; ++k) {
                    double angle = (last - 1) / 2 + ((last + 1) / 2) * mu[k];
                    double recoil = law_energy(law, np_maximum(0., centre - spread * angle));
                    row[k] = wm[k] * (noRecoil ? 0. : damage1(recoil, el, fl, ed, model));
                }
                angular = (pairwise_sum(row, m) * (last + 1)) / 4;
            }
            terms[i * n + j] = (((((w[j] * half) * 2) * v) * density) * oldwidth) / width * angular;
        }
    }
    return numpy_total(terms, nc * n);
}

/* twobody_chunk's sum. */
static double twobody_sum1(const double *cuts, Py_ssize_t nk, const double *u, const double *w, Py_ssize_t n,
                           const double *x, const double *p, Py_ssize_t nx, double offset, double slope, double el,
                           double fl, double ed, int hist, const displacement_model *model, double *terms)
{
    Py_ssize_t nc = nk - 1;
    for (Py_ssize_t i = 0; i < nc; ++i) {
        double half = (cuts[i + 1] - cuts[i]) / 2;
        double mid = (cuts[i] + cuts[i + 1]) / 2;
        for (Py_ssize_t j = 0; j < n; ++j) {
            double mu = mid + half * u[j];
            double density;
            if (hist) {
                Py_ssize_t pos = search_right(mu, x, nx) - 1;
                if (pos < 0) pos = 0;
                if (pos > nx - 1) pos = nx - 1;
                density = p[pos];
            } else {
                density = np_interp1(mu, x, p, nx);
            }
            double recoil = np_maximum(offset - slope * mu, 0.);
            terms[i * n + j] = ((half * w[j]) * density) * damage1(recoil, el, fl, ed, model);
        }
    }
    return numpy_total(terms, nc * n);
}

/* One chunk of _tabulatedEmissionDamage's at(E): the sum NumPy forms as
 *   np.sum(w*half[:,None]*2*v*density*oldwidth/width*angular)
 * over the panels whose sqrt-edges are sqrt(cuts[k]), sqrt(cuts[k+1]). */
static PyObject *emission_chunk(PyObject *self, PyObject *args)
{
    PyObject *objects[7];
    Py_buffer b[7] = {{0}};
    static const char *names[7] = {"cuts", "g", "w", "mu", "wm", "x", "p"};
    double low, width, oldwidth, edge, el, fl, ed;
    emission_law law;
    int hist, lab, noRecoil;
    displacement_model model = {0, 0., 0., 1., 0., 0.};
    double *terms = NULL, *row = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOdddddddddddddppp|iddd", &objects[0], &objects[1], &objects[2],
                          &objects[3], &objects[4], &objects[5], &objects[6], &low, &width, &oldwidth,
                          &law.c0, &law.c1, &law.c2, &law.s, &law.twice, &law.rest, &edge, &el, &fl, &ed,
                          &hist, &lab, &noRecoil, &model.mode, &model.Ed, &model.b, &model.c))
        return NULL;
    for (int k = 0; k < 7; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) goto done;
    const double *cuts = b[0].buf, *g = b[1].buf, *w = b[2].buf, *mu = b[3].buf, *wm = b[4].buf;
    const double *x = b[5].buf, *p = b[6].buf;
    Py_ssize_t nk = b[0].len / sizeof(double), n = b[1].len / sizeof(double);
    Py_ssize_t m = b[3].len / sizeof(double), nx = b[5].len / sizeof(double);
    if (nk < 2 || n < 1 || b[2].len != b[1].len || b[4].len != b[3].len || nx < 2 || b[6].len != b[5].len
        || (!lab && m < 1)) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent chunk buffers");
        goto done;
    }
    if (model.mode < 0 || model.mode > 2 || (model.mode && !(model.Ed > 0))) {
        PyErr_SetString(PyExc_ValueError, "native heating: invalid displacement model");
        goto done;
    }
    displacement_prepare(&model);
    Py_ssize_t nc = nk - 1;
    terms = PyMem_Malloc(sizeof(double) * (size_t)(nc * n));
    row = PyMem_Malloc(sizeof(double) * (size_t)(m > 0 ? m : 1));
    if (!terms || !row) { PyErr_NoMemory(); goto done; }
    double total;
    Py_BEGIN_ALLOW_THREADS
    total = emission_sum1(cuts, nk, g, w, n, mu, wm, m, x, p, nx, low, width, oldwidth, &law,
                          edge, el, fl, ed, hist, lab, noRecoil, &model, terms, row);
    Py_END_ALLOW_THREADS
    result = PyFloat_FromDouble(total);
 done:
    PyMem_Free(terms);
    PyMem_Free(row);
    for (int k = 0; k < 7; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}

/* One angular quadrature of _twoBodyDamage's at(E), before dividing by the
 * table's mass: np.sum(half[:,None]*w*density*lindhard(np.maximum(offset-slope*mu,0.)))
 * with mu = mid + half*u on the panels between consecutive cuts. */
static PyObject *twobody_chunk(PyObject *self, PyObject *args)
{
    PyObject *objects[5];
    Py_buffer b[5] = {{0}};
    static const char *names[5] = {"cuts", "u", "w", "x", "p"};
    double offset, slope, el, fl, ed;
    int hist;
    displacement_model model = {0, 0., 0., 1., 0., 0.};
    double *terms = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOdddddp|iddd", &objects[0], &objects[1], &objects[2], &objects[3],
                          &objects[4], &offset, &slope, &el, &fl, &ed, &hist,
                          &model.mode, &model.Ed, &model.b, &model.c))
        return NULL;
    for (int k = 0; k < 5; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) goto done;
    const double *cuts = b[0].buf, *u = b[1].buf, *w = b[2].buf, *x = b[3].buf, *p = b[4].buf;
    Py_ssize_t nk = b[0].len / sizeof(double), n = b[1].len / sizeof(double), nx = b[3].len / sizeof(double);
    if (nk < 2 || n < 1 || b[2].len != b[1].len || nx < 2 || b[4].len != b[3].len) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent two-body buffers");
        goto done;
    }
    if (model.mode < 0 || model.mode > 2 || (model.mode && !(model.Ed > 0))) {
        PyErr_SetString(PyExc_ValueError, "native heating: invalid displacement model");
        goto done;
    }
    displacement_prepare(&model);
    Py_ssize_t nc = nk - 1;
    terms = PyMem_Malloc(sizeof(double) * (size_t)(nc * n));
    if (!terms) { PyErr_NoMemory(); goto done; }
    double total;
    Py_BEGIN_ALLOW_THREADS
    total = twobody_sum1(cuts, nk, u, w, n, x, p, nx, offset, slope, el, fl, ed, hist, &model, terms);
    Py_END_ALLOW_THREADS
    result = PyFloat_FromDouble(total);
 done:
    PyMem_Free(terms);
    for (int k = 0; k < 5; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}


/* The joint damage of one recoil: MT444's damage energy (lindhard1, zero
 * below ed) and the displacements of up to two models, from one
 * evaluation of the Lindhard partition. out[0] is bit for bit lindhard1. */
static inline void damage3(double E, double el, double fl, double ed, const displacement_model *m1,
                           const displacement_model *m2, double out[3])
{
    double ep = np_maximum(E, 0.);
    ep /= el;
    double T, term;
    lindhard_powers(ep, &T, &term);
    T *= 3.4008;
    term *= 0.40244;
    T += term;
    T += ep;
    T *= fl;
    T += 1.0;
    T = E / T;
    out[0] = (T >= ed) ? T : 0.;
    out[1] = m1->mode ? displacements1(T, m1) : 0.;
    out[2] = m2->mode ? displacements1(T, m2) : 0.;
}

static int parse_models(displacement_model *m1, displacement_model *m2)
{
    for (int k = 0; k < 2; ++k) {
        displacement_model *m = k ? m2 : m1;
        if (m->mode < 0 || m->mode > 2 || (m->mode && !(m->Ed > 0))) {
            PyErr_SetString(PyExc_ValueError, "native heating: invalid displacement model");
            return -1;
        }
        displacement_prepare(m);
    }
    return 0;
}

/* emission_chunk_joint's sums; edges as the caller gives them (sorted here). */
static void emission_sum3(const double *cuts, Py_ssize_t nk, const double *g, const double *w, Py_ssize_t n,
                          const double *mu, const double *wm, Py_ssize_t m, const double *x, const double *p,
                          Py_ssize_t nx, double low, double width, double oldwidth, const emission_law *law,
                          const double edges[3], double el, double fl, double ed, int hist,
                          int lab, int noRecoil, const displacement_model *m1, const displacement_model *m2,
                          double *terms, double *row, double total[3])
{
    Py_ssize_t nc = nk - 1;
    /* The thresholds in decreasing order (the cosines then increase). */
    double thr[3] = {law_edge(law, edges[0]), law_edge(law, edges[1]), law_edge(law, edges[2])};
    for (int s = 0; s < 2; ++s)
        for (int q = 0; q < 2 - s; ++q)
            if (thr[q] < thr[q + 1]) { double tmp = thr[q]; thr[q] = thr[q + 1]; thr[q + 1] = tmp; }
    for (Py_ssize_t i = 0; i < nc; ++i) {
        double aa = sqrt(cuts[i]), bb = sqrt(cuts[i + 1]);
        double half = (bb - aa) / 2;
        double mid = (aa + bb) / 2;
        for (Py_ssize_t j = 0; j < n; ++j) {
            double v = mid + half * g[j];
            double ep = v * v;
            double source = x[0] + ((ep - low) * oldwidth) / width;
            double density;
            if (hist) {
                Py_ssize_t pos = search_right(source, x, nx) - 1;
                if (pos < 0) pos = 0;
                if (pos > nx - 2) pos = nx - 2;
                density = p[pos];
            } else {
                density = np_interp1(source, x, p, nx);
            }
            double angular[3];
            if (lab) {
                if (noRecoil) angular[0] = angular[1] = angular[2] = 0.;
                else damage3(ep, el, fl, ed, m1, m2, angular);
            } else {
                double centre = law_centre(law, ep), spread = law_spread(law, ep);
                angular[0] = angular[1] = angular[2] = 0.;
                double start = -1.;
                for (int s = 0; s < 3; ++s) {
                    if (s && thr[s] == thr[s - 1]) continue;
                    double stop = (spread > 0) ? (centre - thr[s]) / spread : 1.;
                    stop = np_minimum(np_maximum(stop, -1.), 1.);
                    if (!(stop > start)) continue;
                    for (Py_ssize_t k = 0; k < m; ++k) {
                        double angle = (start + stop) / 2 + ((stop - start) / 2) * mu[k];
                        double recoil = law_energy(law, np_maximum(0., centre - spread * angle));
                        double d[3] = {0., 0., 0.};
                        if (!noRecoil) damage3(recoil, el, fl, ed, m1, m2, d);
                        for (int c = 0; c < 3; ++c) row[c * m + k] = wm[k] * d[c];
                    }
                    for (int c = 0; c < 3; ++c) angular[c] += (pairwise_sum(row + c * m, m) * (stop - start)) / 4;
                    start = stop;
                }
            }
            double factor = (((((w[j] * half) * 2) * v) * density) * oldwidth) / width;
            for (int c = 0; c < 3; ++c) terms[c * nc * n + i * n + j] = factor * angular[c];
        }
    }
    for (int c = 0; c < 3; ++c) total[c] = numpy_total(terms + c * nc * n, nc * n);
}

/* twobody_chunk_joint's sums. */
static void twobody_sum3(const double *cuts, Py_ssize_t nk, const double *u, const double *w, Py_ssize_t n,
                         const double *x, const double *p, Py_ssize_t nx, double offset, double slope, double el,
                         double fl, double ed, int hist, const displacement_model *m1,
                         const displacement_model *m2, double *terms, double total[3])
{
    Py_ssize_t nc = nk - 1;
    for (Py_ssize_t i = 0; i < nc; ++i) {
        double half = (cuts[i + 1] - cuts[i]) / 2;
        double mid = (cuts[i] + cuts[i + 1]) / 2;
        for (Py_ssize_t j = 0; j < n; ++j) {
            double mu = mid + half * u[j];
            double density;
            if (hist) {
                Py_ssize_t pos = search_right(mu, x, nx) - 1;
                if (pos < 0) pos = 0;
                if (pos > nx - 1) pos = nx - 1;
                density = p[pos];
            } else {
                density = np_interp1(mu, x, p, nx);
            }
            double recoil = np_maximum(offset - slope * mu, 0.);
            double d[3];
            damage3(recoil, el, fl, ed, m1, m2, d);
            double factor = (half * w[j]) * density;
            for (int c = 0; c < 3; ++c) terms[c * nc * n + i * n + j] = factor * d[c];
        }
    }
    for (int c = 0; c < 3; ++c) total[c] = numpy_total(terms + c * nc * n, nc * n);
}

/* emission_chunk for MT444 and two models at once: a 3-tuple of its sums.
 * edges[c] is the recoil threshold of component c: the angular range
 * runs from -1 to the cosine where the recoil meets the lowest of them, split at
 * every other one, so that no Gauss panel holds a component's step; ed is
 * MT444's cut. */
static PyObject *emission_chunk_joint(PyObject *self, PyObject *args)
{
    PyObject *objects[7];
    Py_buffer b[7] = {{0}};
    static const char *names[7] = {"cuts", "g", "w", "mu", "wm", "x", "p"};
    double low, width, oldwidth, edges[3], el, fl, ed;
    emission_law law;
    int hist, lab, noRecoil;
    displacement_model m1 = {0, 0., 0., 1., 0., 0.}, m2 = {0, 0., 0., 1., 0., 0.};
    double *terms = NULL, *row = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOdddddddddddddddpppidddiddd", &objects[0], &objects[1], &objects[2],
                          &objects[3], &objects[4], &objects[5], &objects[6], &low, &width, &oldwidth,
                          &law.c0, &law.c1, &law.c2, &law.s, &law.twice, &law.rest,
                          &edges[0], &edges[1], &edges[2], &el, &fl, &ed, &hist, &lab, &noRecoil,
                          &m1.mode, &m1.Ed, &m1.b, &m1.c, &m2.mode, &m2.Ed, &m2.b, &m2.c))
        return NULL;
    for (int k = 0; k < 7; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) goto done;
    const double *cuts = b[0].buf, *g = b[1].buf, *w = b[2].buf, *mu = b[3].buf, *wm = b[4].buf;
    const double *x = b[5].buf, *p = b[6].buf;
    Py_ssize_t nk = b[0].len / sizeof(double), n = b[1].len / sizeof(double);
    Py_ssize_t m = b[3].len / sizeof(double), nx = b[5].len / sizeof(double);
    if (nk < 2 || n < 1 || b[2].len != b[1].len || b[4].len != b[3].len || nx < 2 || b[6].len != b[5].len
        || (!lab && m < 1)) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent chunk buffers");
        goto done;
    }
    if (parse_models(&m1, &m2) < 0) goto done;
    Py_ssize_t nc = nk - 1;
    terms = PyMem_Malloc(sizeof(double) * (size_t)(3 * nc * n));
    row = PyMem_Malloc(sizeof(double) * (size_t)(3 * (m > 0 ? m : 1)));
    if (!terms || !row) { PyErr_NoMemory(); goto done; }
    double total[3];
    Py_BEGIN_ALLOW_THREADS
    emission_sum3(cuts, nk, g, w, n, mu, wm, m, x, p, nx, low, width, oldwidth, &law, edges,
                  el, fl, ed, hist, lab, noRecoil, &m1, &m2, terms, row, total);
    Py_END_ALLOW_THREADS
    result = Py_BuildValue("(ddd)", total[0], total[1], total[2]);
 done:
    PyMem_Free(terms);
    PyMem_Free(row);
    for (int k = 0; k < 7; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}

/* twobody_chunk for MT444 and two models at once: a 3-tuple of its sums. */
static PyObject *twobody_chunk_joint(PyObject *self, PyObject *args)
{
    PyObject *objects[5];
    Py_buffer b[5] = {{0}};
    static const char *names[5] = {"cuts", "u", "w", "x", "p"};
    double offset, slope, el, fl, ed;
    int hist;
    displacement_model m1 = {0, 0., 0., 1., 0., 0.}, m2 = {0, 0., 0., 1., 0., 0.};
    double *terms = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOdddddpidddiddd", &objects[0], &objects[1], &objects[2], &objects[3],
                          &objects[4], &offset, &slope, &el, &fl, &ed, &hist,
                          &m1.mode, &m1.Ed, &m1.b, &m1.c, &m2.mode, &m2.Ed, &m2.b, &m2.c))
        return NULL;
    for (int k = 0; k < 5; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) goto done;
    const double *cuts = b[0].buf, *u = b[1].buf, *w = b[2].buf, *x = b[3].buf, *p = b[4].buf;
    Py_ssize_t nk = b[0].len / sizeof(double), n = b[1].len / sizeof(double), nx = b[3].len / sizeof(double);
    if (nk < 2 || n < 1 || b[2].len != b[1].len || nx < 2 || b[4].len != b[3].len) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent two-body buffers");
        goto done;
    }
    if (parse_models(&m1, &m2) < 0) goto done;
    Py_ssize_t nc = nk - 1;
    terms = PyMem_Malloc(sizeof(double) * (size_t)(3 * nc * n));
    if (!terms) { PyErr_NoMemory(); goto done; }
    double total[3];
    Py_BEGIN_ALLOW_THREADS
    twobody_sum3(cuts, nk, u, w, n, x, p, nx, offset, slope, el, fl, ed, hist, &m1, &m2, terms, total);
    Py_END_ALLOW_THREADS
    result = Py_BuildValue("(ddd)", total[0], total[1], total[2]);
 done:
    PyMem_Free(terms);
    for (int k = 0; k < 5; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}

/* The momenta of two independent particles, binned as _MomentumBins.moments gives them
 * (a: z, var z, p_perp, <p_perp^2>, w; b the same), added over the relative azimuth at the
 * nodes cos[k]: the points of _addMomenta, block by block of `rows` rows of a, in NumPy's
 * order (pair (i, j), then the azimuth). */
typedef struct {
    const double *az, *avz, *ap, *ap2, *aw, *bz, *bvz, *bp, *bp2, *bw, *cos;
    Py_ssize_t na, nb, nk;
} momenta_pair;

static int momenta_buffers(PyObject **objects, Py_buffer *b, momenta_pair *m)
{
    static const char *names[11] = {"az", "avz", "ap", "ap2", "aw", "bz", "bvz", "bp", "bp2", "bw", "cos"};
    for (int k = 0; k < 11; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) return -1;
    m->az = b[0].buf; m->avz = b[1].buf; m->ap = b[2].buf; m->ap2 = b[3].buf; m->aw = b[4].buf;
    m->bz = b[5].buf; m->bvz = b[6].buf; m->bp = b[7].buf; m->bp2 = b[8].buf; m->bw = b[9].buf;
    m->cos = b[10].buf;
    m->na = b[0].len / sizeof(double); m->nb = b[5].len / sizeof(double); m->nk = b[10].len / sizeof(double);
    for (int k = 1; k < 5; ++k)
        if (b[k].len != b[0].len || b[k + 5].len != b[5].len) {
            PyErr_SetString(PyExc_ValueError, "native heating: inconsistent momenta buffers");
            return -1;
        }
    if (m->na < 1 || m->nb < 1 || m->nk < 1) {
        PyErr_SetString(PyExc_ValueError, "native heating: empty momenta");
        return -1;
    }
    return 0;
}

/* _addMomenta(a, b, last=damage) of _independentRecoilDamage: the sum over every point of
 *   w * df(kineticOf((P - z)**2 + var z + p_perp**2, rest))
 * each block's np.sum (pairwise) added in order, bit for bit the NumPy reference. */
static PyObject *momenta_damage(PyObject *self, PyObject *args)
{
    PyObject *objects[11];
    Py_buffer b[11] = {{0}};
    momenta_pair m;
    double P, rest, el, fl, ed;
    Py_ssize_t rows;
    int noRecoil, joint;
    displacement_model m1 = {0, 0., 0., 1., 0., 0.}, m2 = {0, 0., 0., 1., 0., 0.};
    double *terms = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOdddddnppidddiddd", &objects[0], &objects[1], &objects[2],
                          &objects[3], &objects[4], &objects[5], &objects[6], &objects[7], &objects[8],
                          &objects[9], &objects[10], &P, &rest, &el, &fl, &ed, &rows, &noRecoil, &joint,
                          &m1.mode, &m1.Ed, &m1.b, &m1.c, &m2.mode, &m2.Ed, &m2.b, &m2.c))
        return NULL;
    if (momenta_buffers(objects, b, &m) < 0) goto done;
    if (rows < 1) { PyErr_SetString(PyExc_ValueError, "native heating: invalid block"); goto done; }
    if (parse_models(&m1, &m2) < 0) goto done;
    int ncomp = joint ? 3 : 1;
    Py_ssize_t block = rows < m.na ? rows : m.na;
    Py_ssize_t span = block * m.nb * m.nk;
    terms = PyMem_Malloc(sizeof(double) * (size_t)(ncomp * span));
    if (!terms) { PyErr_NoMemory(); goto done; }
    double total[3] = {0., 0., 0.};
    double nk = (double)m.nk;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t s = 0; s < m.na; s += rows) {
        Py_ssize_t end = (s + rows < m.na) ? s + rows : m.na, t = 0;
        for (Py_ssize_t i = s; i < end; ++i)
            for (Py_ssize_t j = 0; j < m.nb; ++j) {
                double z = m.az[i] + m.bz[j];
                double vz = m.avz[i] + m.bvz[j];
                double w = (m.aw[i] * m.bw[j]) / nk;
                double ab = 2.0 * (m.ap[i] * m.bp[j]);
                double sq = m.ap2[i] + m.bp2[j];
                double d = P - z;
                for (Py_ssize_t k = 0; k < m.nk; ++k) {
                    double perp2 = np_maximum(sq + ab * m.cos[k], 0.);
                    double square = (d * d + vz) + perp2;
                    double er = square / (sqrt(rest * rest + square) + rest);
                    double d[3] = {0., 0., 0.};
                    if (!noRecoil) {
                        if (joint) damage3(er, el, fl, ed, &m1, &m2, d);
                        else d[0] = damage1(er, el, fl, ed, &m1);
                    }
                    for (int c = 0; c < ncomp; ++c) terms[c * span + t] = w * d[c];
                    ++t;
                }
            }
        for (int c = 0; c < ncomp; ++c) total[c] += numpy_total(terms + c * span, t);
    }
    Py_END_ALLOW_THREADS
    result = joint ? Py_BuildValue("(ddd)", total[0], total[1], total[2]) : Py_BuildValue("(d)", total[0]);
 done:
    PyMem_Free(terms);
    for (int k = 0; k < 11; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}

/* _addMomenta(a, b) without `last`: the points binned into _MomentumBins, the five sums
 * (w, w z, w p_perp, w (z^2 + var z), w p_perp^2) per cell as np.bincount adds them (in the
 * points' order), block by block. Returns the (5, n*n) sums as bytes. */
static PyObject *momenta_bin(PyObject *self, PyObject *args)
{
    PyObject *objects[11];
    Py_buffer b[11] = {{0}};
    momenta_pair m;
    double zlo, zw, plo, pw;
    Py_ssize_t rows, n;
    double *sums = NULL, *block = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOddddnn", &objects[0], &objects[1], &objects[2],
                          &objects[3], &objects[4], &objects[5], &objects[6], &objects[7], &objects[8],
                          &objects[9], &objects[10], &zlo, &zw, &plo, &pw, &n, &rows))
        return NULL;
    if (momenta_buffers(objects, b, &m) < 0) goto done;
    if (rows < 1 || n < 1) {
        PyErr_SetString(PyExc_ValueError, "native heating: invalid bins");
        goto done;
    }
    Py_ssize_t cells = n * n;
    sums = PyMem_Calloc((size_t)(5 * cells), sizeof(double));
    block = PyMem_Calloc((size_t)(5 * cells), sizeof(double));
    if (!sums || !block) { PyErr_NoMemory(); goto done; }
    double nk = (double)m.nk, nn = (double)n;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t s = 0; s < m.na; s += rows) {
        Py_ssize_t end = (s + rows < m.na) ? s + rows : m.na;
        memset(block, 0, sizeof(double) * (size_t)(5 * cells));
        for (Py_ssize_t i = s; i < end; ++i)
            for (Py_ssize_t j = 0; j < m.nb; ++j) {
                double z = m.az[i] + m.bz[j];
                double vz = m.avz[i] + m.bvz[j];
                double w = (m.aw[i] * m.bw[j]) / nk;
                double ab = 2.0 * (m.ap[i] * m.bp[j]);
                double sq = m.ap2[i] + m.bp2[j];
                for (Py_ssize_t k = 0; k < m.nk; ++k) {
                    double pp = sqrt(np_maximum(sq + ab * m.cos[k], 0.));
                    double fi = ((z - zlo) / zw) * nn, fk = ((pp - plo) / pw) * nn;
                    int64_t ci = (int64_t)fi, ck = (int64_t)fk;   /* astype(int64): toward zero */
                    ci = ci < 0 ? 0 : (ci > n - 1 ? n - 1 : ci);
                    ck = ck < 0 ? 0 : (ck > n - 1 ? n - 1 : ck);
                    Py_ssize_t cell = (Py_ssize_t)(ci * n + ck);
                    block[cell] += w;
                    block[cells + cell] += w * z;
                    block[2 * cells + cell] += w * pp;
                    block[3 * cells + cell] += w * (z * z + vz);
                    block[4 * cells + cell] += w * pp * pp;
                }
            }
        for (Py_ssize_t c = 0; c < 5 * cells; ++c) sums[c] += block[c];
    }
    Py_END_ALLOW_THREADS
    result = PyBytes_FromStringAndSize((const char *)sums, (Py_ssize_t)(sizeof(double) * 5 * cells));
 done:
    PyMem_Free(sums);
    PyMem_Free(block);
    for (int k = 0; k < 11; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}

/* _recoilDamage's rows: for each outgoing energy e[i], the sum over the cosines mu[k] of
 *   weight[i, k] * df(E_R)
 * with E_R the kinetic energy of a residual of rest energy `rest` that takes the neutron's
 * momentum P less the particle's, boosted by (gamma, sinh). A row is np.sum's pairwise sum over the cosines;
 * `weights` holds one row shared by every e, or one row per e. */
static PyObject *recoil_rows(PyObject *self, PyObject *args)
{
    PyObject *objects[3];
    Py_buffer b[3] = {{0}};
    static const char *names[3] = {"e", "mu", "weights"};
    double P, gamma, sinhBoost, mass, rest, el, fl, ed;
    int noRecoil, joint;
    displacement_model m1 = {0, 0., 0., 1., 0., 0.}, m2 = {0, 0., 0., 1., 0., 0.};
    double *row = NULL, *out = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOddddddddppidddiddd", &objects[0], &objects[1], &objects[2], &P, &gamma,
                          &sinhBoost, &mass, &rest, &el, &fl, &ed, &noRecoil, &joint,
                          &m1.mode, &m1.Ed, &m1.b, &m1.c, &m2.mode, &m2.Ed, &m2.b, &m2.c))
        return NULL;
    for (int k = 0; k < 3; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) goto done;
    const double *e = b[0].buf, *mu = b[1].buf, *weights = b[2].buf;
    Py_ssize_t n = b[0].len / sizeof(double), m = b[1].len / sizeof(double), nw = b[2].len / sizeof(double);
    /* one row per e, or (when there are as many as one row) shared: the same values */
    int perRow = (nw == n * m && n > 1);
    if (m < 1 || !(nw == m || nw == n * m)) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent recoil buffers");
        goto done;
    }
    if (parse_models(&m1, &m2) < 0) goto done;
    int ncomp = joint ? 3 : 1;
    row = PyMem_Malloc(sizeof(double) * (size_t)(ncomp * m));
    out = PyMem_Malloc(sizeof(double) * (size_t)(ncomp * (n > 0 ? n : 1)));
    if (!row || !out) { PyErr_NoMemory(); goto done; }
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; ++i) {
        double ei = e[i];
        double square = ei * (ei + 2.0 * mass);
        double first = P - sinhBoost * (ei + mass), root = gamma * sqrt(square);
        const double *w = perRow ? weights + i * m : weights;
        for (Py_ssize_t k = 0; k < m; ++k) {
            double pz = first - root * mu[k];
            double total = pz * pz + square * (1.0 - mu[k] * mu[k]);
            double er = total / (sqrt(rest * rest + total) + rest);
            double d[3] = {0., 0., 0.};
            if (!noRecoil) {
                if (joint) damage3(er, el, fl, ed, &m1, &m2, d);
                else d[0] = damage1(er, el, fl, ed, &m1);
            }
            for (int c = 0; c < ncomp; ++c) row[c * m + k] = d[c] * w[k];
        }
        for (int c = 0; c < ncomp; ++c) out[c * n + i] = pairwise_sum(row + c * m, m);
    }
    Py_END_ALLOW_THREADS
    result = PyBytes_FromStringAndSize((const char *)out, (Py_ssize_t)(sizeof(double) * ncomp * n));
 done:
    PyMem_Free(row);
    PyMem_Free(out);
    for (int k = 0; k < 3; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}

/* _MomentumBins.add of points (pz, pp, w) with no variance: the five sums per cell
 * (w, w pz, w pp, w pz^2, w pp^2) as np.bincount adds them, in the points' order, onto
 * zeros. Returns the (5, n*n) sums as bytes. */
static PyObject *points_bin(PyObject *self, PyObject *args)
{
    PyObject *objects[3];
    Py_buffer b[3] = {{0}};
    static const char *names[3] = {"pz", "pp", "w"};
    double zlo, zw, plo, pw;
    Py_ssize_t n;
    double *sums = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOddddn", &objects[0], &objects[1], &objects[2], &zlo, &zw, &plo, &pw, &n))
        return NULL;
    for (int k = 0; k < 3; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) goto done;
    Py_ssize_t np_ = b[0].len / sizeof(double);
    if (b[1].len != b[0].len || b[2].len != b[0].len || n < 1) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent points");
        goto done;
    }
    const double *pz = b[0].buf, *pp = b[1].buf, *w = b[2].buf;
    Py_ssize_t cells = n * n;
    sums = PyMem_Calloc((size_t)(5 * cells), sizeof(double));
    if (!sums) { PyErr_NoMemory(); goto done; }
    double nn = (double)n;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t t = 0; t < np_; ++t) {
        double z = pz[t], q = pp[t], wt = w[t];
        int64_t ci = (int64_t)(((z - zlo) / zw) * nn), ck = (int64_t)(((q - plo) / pw) * nn);
        ci = ci < 0 ? 0 : (ci > n - 1 ? n - 1 : ci);
        ck = ck < 0 ? 0 : (ck > n - 1 ? n - 1 : ck);
        Py_ssize_t cell = (Py_ssize_t)(ci * n + ck);
        sums[cell] += wt;
        sums[cells + cell] += wt * z;
        sums[2 * cells + cell] += wt * q;
        sums[3 * cells + cell] += wt * (z * z + 0.0);
        sums[4 * cells + cell] += wt * q * q;
    }
    Py_END_ALLOW_THREADS
    result = PyBytes_FromStringAndSize((const char *)sums, (Py_ssize_t)(sizeof(double) * 5 * cells));
 done:
    PyMem_Free(sums);
    for (int k = 0; k < 3; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}

/* One quadrature of _unitBaseCMMean's at(E): with the table's support [a, a+width] mapped
 * to [qa, qa+qw] and r the Gauss nodes in sqrt(E') on each panel,
 *   np.sum((right-left)/2*ww*2*r*r*width/qw*density*angle)/norm
 * with density, and angle (mu, or Kalbach r * Langevin(a)), read lin-lin (or held) at the
 * source energy of each node. Bit for bit heating._unitBaseIntegralNumpy. */
/* unit_base_integral's quadrature; terms holds (n-1)*m, dnorm n-1. */
static double unit_base_sum(const double *x, const double *p, const double *ang, const double *sl, Py_ssize_t n,
                            const double *nodes, const double *ww, Py_ssize_t m, double a, double width, double qa,
                            double qw, int flat, int kalbach, double *terms, double *dnorm)
{
    for (Py_ssize_t i = 0; i < n - 1; ++i) {
        double dx = x[i + 1] - x[i];
        dnorm[i] = flat ? dx * p[i] : (dx * (p[i] + p[i + 1])) / 2;
        double lm = qa + (qw * (x[i] - a)) / width, rm = qa + (qw * (x[i + 1] - a)) / width;
        double left = sqrt(np_maximum(lm, 0)), right = sqrt(np_maximum(rm, 0));
        double safe_dx = np_maximum(dx, 1e-300);
        for (Py_ssize_t k = 0; k < m; ++k) {
            double r = (left + right) / 2 + ((right - left) / 2) * nodes[k];
            double original = a + (((r * r) - qa) * width) / qw;
            double frac = (original - x[i]) / safe_dx;
            double density = flat ? p[i] : p[i] + (p[i + 1] - p[i]) * frac;
            double angle;
            if (kalbach) {
                double rr = flat ? ang[i] : ang[i] + (ang[i + 1] - ang[i]) * frac;
                double aa = flat ? sl[i] : sl[i] + (sl[i + 1] - sl[i]) * frac;
                double langevin;
                if (fabs(aa) > .01) langevin = 1 / crt_tanh(aa) - 1 / aa;
                else langevin = aa * (1. / 3 + aa * aa * (-1. / 45 + aa * aa * (2. / 945 - aa * aa / 4725)));
                angle = rr * langevin;
            } else {
                angle = flat ? ang[i] : ang[i] + (ang[i + 1] - ang[i]) * frac;
            }
            double t = (right - left) / 2;
            t *= ww[k]; t *= 2; t *= r; t *= r; t *= width; t /= qw; t *= density; t *= angle;
            terms[i * m + k] = t;
        }
    }
    return numpy_total(terms, (n - 1) * m) / numpy_total(dnorm, n - 1);
}

static PyObject *unit_base_integral(PyObject *self, PyObject *args)
{
    PyObject *objects[6];
    Py_buffer b[6] = {{0}};
    static const char *names[6] = {"x", "p", "angle", "slope", "nodes", "weights"};
    double a, width, qa, qw;
    int flat, kalbach;
    double *terms = NULL, *dnorm = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOddddpp", &objects[0], &objects[1], &objects[2], &objects[3],
                          &objects[4], &objects[5], &a, &width, &qa, &qw, &flat, &kalbach))
        return NULL;
    for (int k = 0; k < 6; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) goto done;
    const double *x = b[0].buf, *p = b[1].buf, *ang = b[2].buf, *sl = b[3].buf;
    const double *nodes = b[4].buf, *ww = b[5].buf;
    Py_ssize_t n = b[0].len / sizeof(double), m = b[4].len / sizeof(double);
    if (n < 2 || b[1].len != b[0].len || b[2].len != b[0].len || (kalbach && b[3].len != b[0].len)
        || b[5].len != b[4].len || m < 1) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent unit-base buffers");
        goto done;
    }
    terms = PyMem_Malloc(sizeof(double) * (size_t)((n - 1) * m));
    dnorm = PyMem_Malloc(sizeof(double) * (size_t)(n - 1));
    if (!terms || !dnorm) { PyErr_NoMemory(); goto done; }
    double integral;
    Py_BEGIN_ALLOW_THREADS
    integral = unit_base_sum(x, p, ang, sl, n, nodes, ww, m, a, width, qa, qw, flat, kalbach, terms, dnorm);
    Py_END_ALLOW_THREADS
    result = PyFloat_FromDouble(integral);
 done:
    PyMem_Free(terms);
    PyMem_Free(dnorm);
    for (int k = 0; k < 6; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    return result;
}

/* ------------------------------------------------------------------------
 * The at(E) of _twoBodyDamage and _tabulatedEmissionDamage (and their joint
 * forms) for many incident energies in one call, without the GIL: the cuts,
 * the interpolation between the two tables around E and the doubling of the
 * Gauss orders to convergence, in the Python's order of operations, so each
 * value is the bits at(E) gives. An energy the Python handles itself (the
 * slope-0 two-body recoil, a quadrature that does not converge, a table
 * the chunk kernels refuse) gets status 1 and is left to it, which then gives
 * the value or raises as before.
 * ------------------------------------------------------------------------ */

/* np.clip(np.searchsorted(e, E, side='right') - 1, 0, n - 1). */
static inline Py_ssize_t table_below(double E, const double *e, Py_ssize_t n)
{
    Py_ssize_t j = search_right(E, e, n) - 1;
    if (j < 0) j = 0;
    if (j > n - 1) j = n - 1;
    return j;
}

static int compare_doubles(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x < y) ? -1 : (x > y) ? 1 : 0;
}

/* np.unique in place: sorted, each value once. */
static Py_ssize_t unique_sorted(double *a, Py_ssize_t n)
{
    if (n < 2) return n;
    qsort(a, (size_t)n, sizeof(double), compare_doubles);
    Py_ssize_t k = 1;
    for (Py_ssize_t i = 1; i < n; ++i)
        if (a[i] != a[i - 1]) a[k++] = a[i];
    return k;
}

/* The tables of a form, concatenated: table t is xs/ps[starts[t]:starts[t+1]]. */
typedef struct {
    const double *xs, *ps, *starts, *flags, *values, *energies;
    Py_ssize_t count, longest;
} table_set;

static int table_set_check(table_set *t, Py_ssize_t nstarts, Py_ssize_t npoints, Py_ssize_t nflags,
                           Py_ssize_t nvalues, Py_ssize_t nenergies)
{
    t->count = nstarts - 1;
    t->longest = 0;
    if (t->count < 1 || nflags != t->count || nvalues != t->count || nenergies != t->count) return -1;
    for (Py_ssize_t k = 0; k < t->count; ++k) {
        double a = t->starts[k], b = t->starts[k + 1];
        if (!(a >= 0) || !(b <= (double)npoints) || !(b > a)) return -1;
        if ((Py_ssize_t)(b - a) > t->longest) t->longest = (Py_ssize_t)(b - a);
    }
    return 0;
}

static inline Py_ssize_t table_first(const table_set *t, Py_ssize_t k) { return (Py_ssize_t)t->starts[k]; }
static inline Py_ssize_t table_length(const table_set *t, Py_ssize_t k)
{
    return (Py_ssize_t)t->starts[k + 1] - (Py_ssize_t)t->starts[k];
}

/* Whether every component agrees with the previous order's to its tolerance. */
static inline int converged(const double *now, const double *before, int ncomp, double absolute,
                            const double *scales, const double *rels)
{
    for (int c = 0; c < ncomp; ++c)
        if (!(fabs(now[c] - before[c]) <= absolute * scales[c] + rels[c] * fabs(now[c]))) return 0;
    return 1;
}

static int buffers_in(PyObject **objects, Py_buffer *b, const char **names, int count)
{
    for (int k = 0; k < count; ++k)
        if (get_vector(objects[k], &b[k], names[k]) < 0) return -1;
    return 0;
}

static int buffer_out(PyObject *object, Py_buffer *view, const char *what)
{
    if (PyObject_GetBuffer(object, view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE) < 0) return -1;
    if (view->itemsize != sizeof(double) || !view->format ||
        (strcmp(view->format, "d") && strcmp(view->format, "=d") && strcmp(view->format, "@d")) ||
        view->len % sizeof(double) || (uintptr_t)view->buf % sizeof(double)) {
        PyErr_Format(PyExc_ValueError, "native heating: %s must be a writable contiguous float64 array", what);
        return -1;
    }
    return 0;
}

#define NLEN(view) ((Py_ssize_t)((view).len / (Py_ssize_t)sizeof(double)))

/* _twoBodyDamage's at(E) (joint: _twoBodyDamageJoint's) at every energy:
 * out[i] (joint: out[3i..3i+2]), status[i] 0 when computed here. */
static PyObject *twobody_batch(PyObject *self, PyObject *args)
{
    enum { NIN = 12 };
    PyObject *objects[NIN], *outObject, *statusObject;
    Py_buffer b[NIN] = {{0}}, out = {0}, status = {0};
    static const char *names[NIN] = {"energies", "xs", "ps", "starts", "hists", "norms", "tableEnergies",
                                     "u", "w", "rcuts", "scales", "rels"};
    double A, Q, cutoff, threshold, edLast, el, fl, ed;
    int elastic, flat, joint;
    displacement_model m1 = {0, 0., 0., 1., 0., 0.}, m2 = {0, 0., 0., 1., 0., 0.};
    double *work = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOddddddddpppidddiddd", &objects[0], &outObject, &statusObject,
                          &objects[1], &objects[2], &objects[3], &objects[4], &objects[5], &objects[6],
                          &objects[7], &objects[8], &objects[9], &objects[10], &objects[11],
                          &A, &Q, &cutoff, &threshold, &edLast, &el, &fl, &ed, &elastic, &flat, &joint,
                          &m1.mode, &m1.Ed, &m1.b, &m1.c, &m2.mode, &m2.Ed, &m2.b, &m2.c))
        return NULL;
    if (buffers_in(objects, b, names, NIN) < 0) goto done;
    if (buffer_out(outObject, &out, "out") < 0 || buffer_out(statusObject, &status, "status") < 0) goto done;
    int ncomp = joint ? 3 : 1;
    const double *energies = b[0].buf, *u = b[7].buf, *w = b[8].buf, *rcuts = b[9].buf;
    const double *scales = b[10].buf, *rels = b[11].buf;
    Py_ssize_t ne = NLEN(b[0]), nr = NLEN(b[9]);
    table_set t = {b[1].buf, b[2].buf, b[3].buf, b[4].buf, b[5].buf, b[6].buf, 0, 0};
    if (table_set_check(&t, NLEN(b[3]), NLEN(b[1]), NLEN(b[4]), NLEN(b[5]), NLEN(b[6])) < 0 ||
        NLEN(b[2]) != NLEN(b[1]) || NLEN(b[7]) != 120 || NLEN(b[8]) != 120 || NLEN(b[10]) < ncomp ||
        NLEN(b[11]) < ncomp || NLEN(out) != ncomp * ne || NLEN(status) != ne) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent two-body batch buffers");
        goto done;
    }
    if (joint ? parse_models(&m1, &m2) < 0
              : (m1.mode < 0 || m1.mode > 2 || (m1.mode && !(m1.Ed > 0)))) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "native heating: invalid displacement model");
        goto done;
    }
    if (!joint) displacement_prepare(&m1);
    /* cuts: -1, the table's interior points, the recoil cuts and last; terms: 64 nodes on each panel. */
    Py_ssize_t ncutsMax = t.longest + nr + 2;
    Py_ssize_t nterms = 3 * (ncutsMax > 1 ? ncutsMax - 1 : 1) * 64;
    work = malloc(sizeof(double) * (size_t)(2 * ncutsMax + nterms));
    if (!work) { PyErr_NoMemory(); goto done; }
    double *cuts = work, *mcuts = work + ncutsMax, *terms = work + 2 * ncutsMax;
    double *values = out.buf, *flags = status.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t e = 0; e < ne; ++e) {
        double E = energies[e];
        double *value = values + ncomp * e;
        for (int c = 0; c < ncomp; ++c) value[c] = 0.;
        flags[e] = 0.;
        if (E < cutoff || E < threshold) continue;
        double offset, slope;
        two_body_recoil(E, A, Q, elastic, &offset, &slope);
        if (slope == 0) { flags[e] = 1.; continue; }
        double lastValue = (offset - edLast) / slope;
        double last = (lastValue < 1.) ? lastValue : 1.;
        if (last <= -1) continue;
        Py_ssize_t j = table_below(E, t.energies, t.count), k = (j + 1 < t.count - 1) ? j + 1 : t.count - 1;
        double f = 0.;
        if (k != j && !flat)
            f = np_minimum(np_maximum((E - t.energies[j]) / (t.energies[k] - t.energies[j]), 0.), 1.);
        Py_ssize_t nm = 0;
        for (Py_ssize_t i = 0; i < nr; ++i) {
            double mc = (offset - rcuts[i]) / slope;
            if (mc > -1 && mc < last) mcuts[nm++] = mc;
        }
        int failed = 0;
        Py_ssize_t idx[2] = {j, k};
        double weights[2] = {1 - f, f};
        for (int side = 0; side < 2 && !failed; ++side) {
            if (weights[side] == 0) continue;
            Py_ssize_t first = table_first(&t, idx[side]), nx = table_length(&t, idx[side]);
            const double *x = t.xs + first, *p = t.ps + first;
            int hist = t.flags[idx[side]] != 0.;
            double norm = t.values[idx[side]];
            if (nx < 2) { failed = 1; break; }
            Py_ssize_t nk = 0;
            cuts[nk++] = -1.;
            for (Py_ssize_t i = 0; i < nx; ++i)
                if (x[i] > -1 && x[i] < last) cuts[nk++] = x[i];
            for (Py_ssize_t i = 0; i < nm; ++i) cuts[nk++] = mcuts[i];
            cuts[nk++] = last;
            nk = unique_sorted(cuts, nk);
            if (nk < 2) { failed = 1; break; }
            double integral[3], previous[3];
            int have = 0, done = 0;
            for (int order = 8; order <= 64; order *= 2) {
                const double *uu = u + (order - 8), *ww = w + (order - 8);
                if (joint) {
                    twobody_sum3(cuts, nk, uu, ww, order, x, p, nx, offset, slope, el, fl, ed, hist, &m1, &m2,
                                 terms, integral);
                } else {
                    integral[0] = twobody_sum1(cuts, nk, uu, ww, order, x, p, nx, offset, slope, el, fl, ed, hist,
                                               &m1, terms);
                }
                for (int c = 0; c < ncomp; ++c) integral[c] = integral[c] / norm;
                if (have && converged(integral, previous, ncomp, .001, scales, rels)) { done = 1; break; }
                for (int c = 0; c < ncomp; ++c) previous[c] = integral[c];
                have = 1;
            }
            if (!done) { failed = 1; break; }
            for (int c = 0; c < ncomp; ++c) value[c] = value[c] + weights[side] * integral[c];
        }
        if (failed) flags[e] = 1.;
    }
    Py_END_ALLOW_THREADS
    result = Py_None;
    Py_INCREF(result);
 done:
    free(work);
    for (int k = 0; k < NIN; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    if (out.obj) PyBuffer_Release(&out);
    if (status.obj) PyBuffer_Release(&status);
    return result;
}

/* _tabulatedEmissionDamage's at(E) (joint: _tabulatedEmissionDamageJoint's) at every
 * energy, as twobody_batch. The tables are the prepared ones (pdf over its mass). */
static PyObject *emission_batch(PyObject *self, PyObject *args)
{
    enum { NIN = 12 };
    PyObject *objects[NIN], *outObject, *statusObject;
    Py_buffer b[NIN] = {{0}}, out = {0}, status = {0};
    static const char *names[NIN] = {"energies", "xs", "ps", "starts", "hists", "widths", "tableEnergies",
                                     "g", "w", "extra", "scales", "rels"};
    double A, mass, edges[3], el, fl, ed;
    int mode, flat, noRecoil, joint;
    displacement_model m1 = {0, 0., 0., 1., 0., 0.}, m2 = {0, 0., 0., 1., 0., 0.};
    double *work = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOddddddddipppidddiddd", &objects[0], &outObject, &statusObject,
                          &objects[1], &objects[2], &objects[3], &objects[4], &objects[5], &objects[6],
                          &objects[7], &objects[8], &objects[9], &objects[10], &objects[11],
                          &A, &mass, &edges[0], &edges[1], &edges[2], &el, &fl, &ed,
                          &mode, &flat, &noRecoil, &joint,
                          &m1.mode, &m1.Ed, &m1.b, &m1.c, &m2.mode, &m2.Ed, &m2.b, &m2.c))
        return NULL;
    if (buffers_in(objects, b, names, NIN) < 0) goto done;
    if (buffer_out(outObject, &out, "out") < 0 || buffer_out(statusObject, &status, "status") < 0) goto done;
    int ncomp = joint ? 3 : 1;
    const double *energies = b[0].buf, *g = b[7].buf, *w = b[8].buf, *extra = b[9].buf;
    const double *scales = b[10].buf, *rels = b[11].buf;
    Py_ssize_t ne = NLEN(b[0]), nr = NLEN(b[9]);
    table_set t = {b[1].buf, b[2].buf, b[3].buf, b[4].buf, b[5].buf, b[6].buf, 0, 0};
    /* g, w: Gauss-Legendre of orders 8, 16, 32, 64 and 128 one after the other. */
    if (table_set_check(&t, NLEN(b[3]), NLEN(b[1]), NLEN(b[4]), NLEN(b[5]), NLEN(b[6])) < 0 ||
        NLEN(b[2]) != NLEN(b[1]) || NLEN(b[7]) != 248 || NLEN(b[8]) != 248 || NLEN(b[10]) < ncomp ||
        NLEN(b[11]) < ncomp || NLEN(out) != ncomp * ne || NLEN(status) != ne) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent emission batch buffers");
        goto done;
    }
    if (joint ? parse_models(&m1, &m2) < 0
              : (m1.mode < 0 || m1.mode > 2 || (m1.mode && !(m1.Ed > 0)))) {
        if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "native heating: invalid displacement model");
        goto done;
    }
    if (!joint) displacement_prepare(&m1);
    Py_ssize_t ncutsMax = t.longest + 2 * nr;
    Py_ssize_t nterms = 3 * 256 * 64, nrow = 3 * 128;
    work = malloc(sizeof(double) * (size_t)(ncutsMax + t.longest + nterms + nrow));
    if (!work) { PyErr_NoMemory(); goto done; }
    double *cuts = work, *mapped = work + ncutsMax, *terms = mapped + t.longest, *row = terms + nterms;
    double *values = out.buf, *flags = status.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t e = 0; e < ne; ++e) {
        double E = energies[e];
        double *value = values + ncomp * e;
        flags[e] = 0.;
        Py_ssize_t j = table_below(E, t.energies, t.count), k = (j + 1 < t.count - 1) ? j + 1 : t.count - 1;
        double f = 0.;
        if (j != k && !flat)
            f = np_minimum(np_maximum((E - t.energies[j]) / (t.energies[k] - t.energies[j]), 0.), 1.);
        double low = (1 - f) * t.xs[table_first(&t, j)] + f * t.xs[table_first(&t, k)];
        double width = (1 - f) * t.values[j] + f * t.values[k];
        emission_law law = law_of(E, A, mass, mode);
        int lab = mode == 2;
        Py_ssize_t idx[2] = {j, k};
        double weights[2] = {1 - f, f};
        double previous[3];
        int have = 0, done = 0, failed = 0;
        for (int order = 8; order <= 64 && !failed; order *= 2) {
            const double *gg = g + (order - 8), *gw = w + (order - 8);
            const double *mu = g + (2 * order - 8), *wm = w + (2 * order - 8);
            for (int c = 0; c < ncomp; ++c) value[c] = 0.;
            for (int side = 0; side < 2; ++side) {
                if (weights[side] == 0) continue;
                Py_ssize_t first = table_first(&t, idx[side]), nx = table_length(&t, idx[side]);
                const double *x = t.xs + first, *p = t.ps + first;
                int hist = t.flags[idx[side]] != 0.;
                double oldwidth = t.values[idx[side]];
                if (nx < 2) { failed = 1; break; }
                for (Py_ssize_t i = 0; i < nx; ++i) mapped[i] = low + (x[i] - x[0]) * width / oldwidth;
                Py_ssize_t nk = 0;
                for (Py_ssize_t i = 0; i < nx; ++i) cuts[nk++] = mapped[i];
                for (Py_ssize_t i = 0; i < nr; ++i) {
                    law_cuts(&law, extra[i], cuts + nk);
                    nk += 2;
                }
                nk = unique_sorted(cuts, nk);
                Py_ssize_t kept = 0;
                for (Py_ssize_t i = 0; i < nk; ++i)
                    if (cuts[i] >= mapped[0] && cuts[i] <= mapped[nx - 1]) cuts[kept++] = cuts[i];
                for (Py_ssize_t start = 0; start < kept - 1; start += 256) {
                    Py_ssize_t stop = (start + 256 < kept - 1) ? start + 256 : kept - 1;
                    double chunk[3];
                    if (joint) {
                        emission_sum3(cuts + start, stop - start + 1, gg, gw, order, mu, wm, 2 * order, x, p, nx,
                                      low, width, oldwidth, &law, edges, el, fl, ed, hist, lab,
                                      noRecoil, &m1, &m2, terms, row, chunk);
                    } else {
                        chunk[0] = emission_sum1(cuts + start, stop - start + 1, gg, gw, order, mu, wm, 2 * order,
                                                 x, p, nx, low, width, oldwidth, &law,
                                                 edges[0], el, fl, ed, hist, lab, noRecoil, &m1, terms, row);
                    }
                    for (int c = 0; c < ncomp; ++c) value[c] = value[c] + weights[side] * chunk[c];
                }
            }
            if (failed) break;
            if (have && converged(value, previous, ncomp, .01, scales, rels)) { done = 1; break; }
            for (int c = 0; c < ncomp; ++c) previous[c] = value[c];
            have = 1;
        }
        if (!done) flags[e] = 1.;
    }
    Py_END_ALLOW_THREADS
    result = Py_None;
    Py_INCREF(result);
 done:
    free(work);
    for (int k = 0; k < NIN; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    if (out.obj) PyBuffer_Release(&out);
    if (status.obj) PyBuffer_Release(&status);
    return result;
}

/* _unitBaseCMMean's at(E) at every energy, as twobody_batch. The tables are the
 * spectrum's (pdf as stated); angle/slope its mean cosines (twice) or its Kalbach r and
 * a; lows, widths and means its (xs[0], xs[-1] - xs[0], <E'>). nodes/weights: Gauss
 * orders 4, 8, 16, 32 one after the other (only 4 without Kalbach). The centre of
 * mass's energy is boostFactor*E for a neutron, halfMass*beta^2 for a photon. */
static PyObject *unitbase_batch(PyObject *self, PyObject *args)
{
    enum { NIN = 13 };
    PyObject *objects[NIN], *outObject, *statusObject;
    Py_buffer b[NIN] = {{0}}, out = {0}, status = {0};
    static const char *names[NIN] = {"energies", "xs", "ps", "starts", "flats", "angle", "slope", "tableEnergies",
                                     "lows", "widths", "means", "nodes", "weights"};
    double awp, A, boostFactor, halfMass, restMass;
    int kalbach, photon;
    double *work = NULL;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOOOOOdddddpp", &objects[0], &outObject, &statusObject,
                          &objects[1], &objects[2], &objects[3], &objects[4], &objects[5], &objects[6],
                          &objects[7], &objects[8], &objects[9], &objects[10], &objects[11], &objects[12],
                          &awp, &A, &boostFactor, &halfMass, &restMass, &kalbach, &photon))
        return NULL;
    if (buffers_in(objects, b, names, NIN) < 0) goto done;
    if (buffer_out(outObject, &out, "out") < 0 || buffer_out(statusObject, &status, "status") < 0) goto done;
    const double *energies = b[0].buf, *angle = b[5].buf, *slope = b[6].buf;
    const double *lows = b[8].buf, *widths = b[9].buf, *means = b[10].buf, *nodes = b[11].buf, *weights = b[12].buf;
    Py_ssize_t ne = NLEN(b[0]);
    table_set t = {b[1].buf, b[2].buf, b[3].buf, b[4].buf, b[9].buf, b[7].buf, 0, 0};
    if (table_set_check(&t, NLEN(b[3]), NLEN(b[1]), NLEN(b[4]), NLEN(b[9]), NLEN(b[7])) < 0 ||
        NLEN(b[2]) != NLEN(b[1]) || NLEN(b[5]) != NLEN(b[1]) || NLEN(b[6]) != NLEN(b[1]) ||
        NLEN(b[8]) != t.count || NLEN(b[10]) != t.count || NLEN(b[11]) != (kalbach ? 60 : 4) ||
        NLEN(b[12]) != NLEN(b[11]) || NLEN(out) != ne || NLEN(status) != ne) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent unit-base batch buffers");
        goto done;
    }
    work = malloc(sizeof(double) * (size_t)(t.longest * 33));
    if (!work) { PyErr_NoMemory(); goto done; }
    double *terms = work, *dnorm = work + t.longest * 32;
    double *values = out.buf, *flags = status.buf;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t e = 0; e < ne; ++e) {
        double E = energies[e];
        flags[e] = 0.;
        Py_ssize_t j = table_below(E, t.energies, t.count), upper = (j + 1 < t.count - 1) ? j + 1 : t.count - 1;
        double theta = (t.energies[upper] > t.energies[j])
                           ? (E - t.energies[j]) / (t.energies[upper] - t.energies[j]) : 0.;
        theta = np_minimum(np_maximum(theta, 0.), 1.);
        Py_ssize_t idx[2] = {j, upper};
        double w[2] = {1 - theta, theta};
        /* sum(w*ranges[i][0] ...) from Python's int 0 */
        double qa = 0. + w[0] * lows[j];
        qa = qa + w[1] * lows[upper];
        double qw = 0. + w[0] * widths[j];
        qw = qw + w[1] * widths[upper];
        double mean = 0., cross = 0.;
        int failed = 0;
        double Em = (0 > E) ? 0. : E;   /* max(E, 0) */
        for (int side = 0; side < 2 && !failed; ++side) {
            if (w[side] == 0) continue;
            Py_ssize_t i = idx[side], first = table_first(&t, i), nx = table_length(&t, i);
            double a = lows[i], width = widths[i];
            const double *x = t.xs + first, *p = t.ps + first, *an = angle + first, *sl = slope + first;
            int flat = t.flags[i] != 0.;
            if (nx < 2) { failed = 1; break; }
            double integral = 0., previous = 0.;
            int have = 0, done = 0;
            for (int order = 4; order <= 32; order *= 2) {
                integral = unit_base_sum(x, p, an, sl, nx, nodes + (order - 4), weights + (order - 4), order, a,
                                         width, qa, qw, flat, kalbach, terms, dnorm);
                if (!kalbach) { done = 1; break; }
                if (have) {
                    double scale;
                    if (photon) {
                        double beta = Em / (Em + restMass);
                        scale = 2 * sqrt(halfMass * beta * beta);
                    } else {
                        scale = 2 * sqrt(awp * Em) / (A + 1);
                    }
                    if (scale * fabs(integral - previous) <= .001 + 1e-8 * Em) { done = 1; break; }
                }
                previous = integral;
                have = 1;
            }
            if (!done) { failed = 1; break; }
            cross = cross + w[side] * integral;
            mean = mean + w[side] * (qa + qw * (means[i] - a) / width);
        }
        if (failed) { flags[e] = 1.; values[e] = 0.; continue; }
        double boost;
        if (photon) {
            double beta = E / (E + restMass);
            boost = halfMass * beta * beta;
        } else {
            boost = boostFactor * E;
        }
        values[e] = mean + boost + 2 * sqrt(boost) * cross;
    }
    Py_END_ALLOW_THREADS
    result = Py_None;
    Py_INCREF(result);
 done:
    free(work);
    for (int k = 0; k < NIN; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    if (out.obj) PyBuffer_Release(&out);
    if (status.obj) PyBuffer_Release(&status);
    return result;
}

/* exp(-u) for u in [0, 700], to 1e-15: written out so that the compiler can take several at a time. */
static inline double exp_minus(double u)
{
    double shifted = -u * 1.4426950408889634 + 6755399441055744.0;      /* round(-u/ln 2) in the low bits */
    double k = shifted - 6755399441055744.0;
    double r = (-u - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    double p = 1. + r * (1. + r * (1. / 2 + r * (1. / 6 + r * (1. / 24 + r * (1. / 120 + r * (1. / 720 +
               r * (1. / 5040 + r * (1. / 40320 + r * (1. / 362880 + r * (1. / 3628800 + r * (1. / 39916800 +
               r * (1. / 479001600))))))))))));
    union { double d; uint64_t i; } bits, value;
    bits.d = shifted;
    value.d = p;
    value.i += bits.i << 52;
    return value.d;
}

/* The two integrals of _gasElasticHeatNumpy over nodes [from, to) where exp(-(x + y)^2) is nil. */
static void gas_block(const double *x, const double *w, const double *wf, Py_ssize_t from, Py_ssize_t to,
                      double y, double A, double *rate, double *left)
{
    double r[8] = {0.}, l[8] = {0.}, up = (A + 1.) * y, half = 0.5 * (A + 1.);
    Py_ssize_t n = from;
    for (; n + 8 <= to; n += 8)
        for (int k = 0; k < 8; ++k) {
            double d = x[n + k] - y, g = exp_minus(d * d);
            r[k] += w[n + k] * g;
            l[k] += wf[n + k] * g * (x[n + k] * (up - A * x[n + k]) - half);
        }
    for (int k = 0; n < to; ++n, ++k) {
        double d = x[n] - y, g = exp_minus(d * d);
        r[k] += w[n] * g;
        l[k] += wf[n] * g * (x[n] * (up - A * x[n]) - half);
    }
    for (int k = 0; k < 8; ++k) { *rate += r[k]; *left += l[k]; }
}

static inline void gas_node(double x, double w, double wf, double y, double A, double *rate, double *left)
{
    double down = exp(-(x - y) * (x - y)), up = exp(-(x + y) * (x + y)), minus = down - up;
    *rate += w * minus;
    *left += wf * ((A + 1.) * (x * y * (down + up) - 0.5 * minus) - A * x * x * minus);
}

/* _gasElasticHeatNumpy: for every energy, the quotient of two integrals over the relative speed x, panel by
 * panel of the 0 K cross section: the nodes of _gasNodes, or pieces of a panel too wide to have them. */
static PyObject *gas_elastic_heat(PyObject *self, PyObject *args)
{
    enum { NIN = 10 };
    PyObject *objects[NIN], *outObject;
    Py_buffer b[NIN] = {{0}}, out = {0};
    static const char *names[NIN] = {"grid", "xs", "sigma", "factor", "first", "x", "weight", "weighted",
                                     "nodes", "weights"};
    double A, kT, reach, widest;
    PyObject *result = NULL;
    if (!PyArg_ParseTuple(args, "OOOOOOOOOOOdddd", &objects[0], &outObject, &objects[1], &objects[2], &objects[3],
                          &objects[4], &objects[5], &objects[6], &objects[7], &objects[8], &objects[9],
                          &A, &kT, &reach, &widest))
        return NULL;
    if (buffers_in(objects, b, names, NIN) < 0 || buffer_out(outObject, &out, "out") < 0) goto done;
    const double *grid = b[0].buf, *xs = b[1].buf, *sigma = b[2].buf, *factor = b[3].buf, *first = b[4].buf;
    const double *px = b[5].buf, *pw = b[6].buf, *pf = b[7].buf, *t = b[8].buf, *gw = b[9].buf;
    double *values = out.buf;
    Py_ssize_t n = NLEN(b[1]), order = NLEN(b[8]);
    if (NLEN(out) != NLEN(b[0]) || n < 2 || NLEN(b[2]) != n || NLEN(b[3]) != n || NLEN(b[4]) != n ||
        NLEN(b[5]) != (Py_ssize_t)first[n - 1] || NLEN(b[6]) != NLEN(b[5]) || NLEN(b[7]) != NLEN(b[5]) ||
        NLEN(b[9]) != order || !(A > 0) || !(kT > 0) || !(widest > 0)) {
        PyErr_SetString(PyExc_ValueError, "native heating: inconsistent free-gas buffers");
        goto done;
    }
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t e = 0; e < NLEN(b[0]); ++e) {
        double y = sqrt(A * grid[e] / kT);
        double lo = (y - reach > 0.) ? y - reach : 0., hi = y + reach;
        int slow = y < reach + 1.;                      /* the other exponential counts */
        double rate = 0., left = 0.;
        Py_ssize_t i = search_right(lo, xs, n) - 1;     /* panel -1 is below the 0 K domain, n - 1 above */
        while (i < n && (i < 0 || xs[i] < hi)) {
            Py_ssize_t from = 0, to = 0, last = i;
            if (i >= 0 && i < n - 1) {                  /* the run of panels with nodes */
                while (last < n - 1 && xs[last] < hi && (first[last + 1] > first[last] || xs[last + 1] <= xs[last]))
                    ++last;
                from = (Py_ssize_t)first[i];
                to = (Py_ssize_t)first[last];
            }
            if (last > i) {
                if (slow) for (Py_ssize_t k = from; k < to; ++k) gas_node(px[k], pw[k], pf[k], y, A, &rate, &left);
                else gas_block(px, pw, pf, from, to, y, A, &rate, &left);
                i = last;
                continue;
            }
            double a = (i >= 0 && xs[i] > lo) ? xs[i] : lo, end = (i + 1 < n && xs[i + 1] < hi) ? xs[i + 1] : hi;
            double s0, ds = 0., f0, df = 0., e0 = 0.;   /* held outside the 0 K domain */
            if (i < 0) { s0 = sigma[0]; f0 = factor[0]; }
            else if (i == n - 1) { s0 = sigma[i]; f0 = factor[i]; }
            else {
                double span = xs[i + 1] * xs[i + 1] - xs[i] * xs[i];
                e0 = xs[i] * xs[i];
                s0 = sigma[i]; ds = (sigma[i + 1] - sigma[i]) / span;
                f0 = factor[i]; df = (factor[i + 1] - factor[i]) / span;
            }
            double pieces = ceil((end - a) / widest), half = 0.5 * (end - a) / pieces;
            for (double piece = 0.; piece < pieces; piece += 1.)
                for (Py_ssize_t k = 0; k < order; ++k) {
                    double x = a + half * (2. * piece + 1. + t[k]), xx = x * x;
                    double w = half * gw[k] * xx * (s0 + ds * (xx - e0));
                    gas_node(x, w, w * (f0 + df * (xx - e0)), y, A, &rate, &left);
                }
            ++i;
        }
        values[e] = rate > 0 ? 2. * kT / ((A + 1.) * (A + 1.)) * left / rate : 0.;
    }
    Py_END_ALLOW_THREADS
    result = Py_None;
    Py_INCREF(result);
 done:
    for (int k = 0; k < NIN; ++k) if (b[k].obj) PyBuffer_Release(&b[k]);
    if (out.obj) PyBuffer_Release(&out);
    return result;
}

static PyMethodDef methods[] = {
    {"gas_elastic_heat", gas_elastic_heat, METH_VARARGS,
     "The heat an elastic collision leaves in a free gas, at many energies without the GIL."},
    {"set_sum_buffer", set_sum_buffer, METH_VARARGS,
     "How the kernels' whole-array sums go: 0 pairwise over the whole array, else per buffer of n (NumPy's way)."},
    {"total", total, METH_VARARGS, "The kernels' whole-array sum of a with buffer n (0: none)."},
    {"unitbase_batch", unitbase_batch, METH_VARARGS,
     "_unitBaseCMMean's at(E) at many energies without the GIL, bit for bit the Python's."},
    {"twobody_batch", twobody_batch, METH_VARARGS,
     "_twoBodyDamage's at(E) at many energies without the GIL, bit for bit the Python's."},
    {"emission_batch", emission_batch, METH_VARARGS,
     "_tabulatedEmissionDamage's at(E) at many energies without the GIL, bit for bit the Python's."},
    {"unit_base_integral", unit_base_integral, METH_VARARGS,
     "One quadrature of the unit-base centre-of-mass cross moment, bit for bit the NumPy reference."},
    {"points_bin", points_bin, METH_VARARGS,
     "_MomentumBins.add of points with no variance, bit for bit np.bincount."},
    {"recoil_rows", recoil_rows, METH_VARARGS,
     "The one-particle recoil damage rows of _recoilDamage, bit for bit the NumPy reference."},
    {"momenta_damage", momenta_damage, METH_VARARGS,
     "The damage of the residual over two binned momenta added over the azimuth, bit for bit the NumPy reference."},
    {"momenta_bin", momenta_bin, METH_VARARGS,
     "Two binned momenta added over the azimuth and binned again, bit for bit the NumPy reference."},
    {"twobody_chunk_joint", twobody_chunk_joint, METH_VARARGS,
     "twobody_chunk for MT444 and two displacement models at once (3-tuple), bit for bit the NumPy reference."},
    {"emission_chunk_joint", emission_chunk_joint, METH_VARARGS,
     "emission_chunk for MT444 and two displacement models at once (3-tuple), bit for bit the NumPy reference."},
    {"twobody_chunk", twobody_chunk, METH_VARARGS,
     "One angular quadrature of the two-body recoil damage, bit for bit the NumPy reference."},
    {"emission_chunk", emission_chunk, METH_VARARGS,
     "One chunk of the tabulated emission-damage quadrature, bit for bit the NumPy reference."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_heating_native", NULL, -1, methods};
PyMODINIT_FUNC PyInit__heating_native(void)
{
#ifdef _WIN32
    HMODULE ucrt = GetModuleHandleW(L"ucrtbase.dll");
    if (!ucrt) ucrt = LoadLibraryW(L"ucrtbase.dll");
    FARPROC found = ucrt ? GetProcAddress(ucrt, "pow") : NULL;
    if (!found) {
        PyErr_SetString(PyExc_ImportError, "native heating: the Universal CRT's pow is not available");
        return NULL;
    }
    crt_pow = (pow_function)(void (*)(void))found;
    FARPROC root = GetProcAddress(ucrt, "cbrt");
    if (!root) {
        PyErr_SetString(PyExc_ImportError, "native heating: the Universal CRT's cbrt is not available");
        return NULL;
    }
    crt_cbrt = (cbrt_function)(void (*)(void))root;
    FARPROC hyperbolic = GetProcAddress(ucrt, "tanh");
    if (!hyperbolic) {
        PyErr_SetString(PyExc_ImportError, "native heating: the Universal CRT's tanh is not available");
        return NULL;
    }
    crt_tanh = (cbrt_function)(void (*)(void))hyperbolic;
#endif
    PyObject *mod = PyModule_Create(&module);
    if (mod && PyModule_AddIntConstant(mod, "API_VERSION", 9) < 0) { Py_DECREF(mod); return NULL; }
    return mod;
}
