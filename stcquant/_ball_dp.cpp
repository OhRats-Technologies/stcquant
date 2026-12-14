// Integer max-plus recurrence. The caller compares closed shells as rationals.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <vector>

// With end < 0 return the diagonal for every signed start. Otherwise propagate
// the midpoint ancestor of the winning prefix, using the same strict tie rule.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__)
__attribute__((target_clones("avx2", "default")))
#endif
static PyObject *run(PyObject *, PyObject *args) {
    PyObject *values, *edges;
    int budget, start, end, polarity;
    if (!PyArg_ParseTuple(args, "O!O!iiii", &PyList_Type, &values, &PyList_Type,
                          &edges, &budget, &start, &end, &polarity)) return nullptr;
    const size_t d = PyList_Size(values), states = PyList_Size(edges) / 4;
    const size_t width = size_t(budget) + 1;
    if (!d || !states || budget < 0 || states > SIZE_MAX / width / 16 ||
        size_t(start) >= states || (end != -1 && size_t(end) >= states) ||
        (polarity != 1 && polarity != -1)) {
        PyErr_SetString(PyExc_ValueError, "Invalid DP dimensions or endpoints");
        return nullptr;
    }
    try {
        std::vector<int64_t> x(d), edge(states * 4);
        int64_t max_m = 0;
        while ((max_m+1)*(max_m+2)/2 <= budget) ++max_m;
        int64_t bound = 0;
        for (size_t i = 0; i < d; ++i) {
            x[i] = PyLong_AsLongLong(PyList_GetItem(values, i));
            if (PyErr_Occurred()) return nullptr;
            const auto cap = ((INT64_MAX-1)/3 - bound)/(2*max_m+1);
            if (x[i] < -cap || x[i] > cap) {
                PyErr_SetString(PyExc_OverflowError, "DP needs arbitrary precision");
                return nullptr;
            }
            bound += std::abs(x[i])*(2*max_m+1);
        }
        for (size_t i = 0; i < edge.size(); ++i) {
            edge[i] = PyLong_AsLongLong(PyList_GetItem(edges, i));
            if (PyErr_Occurred()) return nullptr;
            if (edge[i] < 0 || size_t(edge[i]/2) >= states) {
                PyErr_SetString(PyExc_ValueError, "Invalid predecessor");
                return nullptr;
            }
        }
        const size_t cells = states * width;
        const bool trace = end >= 0;
        std::vector<int64_t> prev(cells), next(cells), closed(trace ? 0 : 2*cells);
        std::vector<size_t> parent(trace ? cells : 0), child(parent.size());
        Py_BEGIN_ALLOW_THREADS
        for (size_t r = 0; r < (trace ? 1 : 2*states); ++r) {
            const size_t s = trace ? start : r % states;
            const int sign = trace ? polarity : (r < states ? 1 : -1);
            std::fill(prev.begin(), prev.end(), -2*bound-1);
            prev[s*width] = 0;
            for (size_t i = 0; i < d; ++i) {
                const bool carry = trace && i >= d/2;
                for (size_t v = 0; v < states; ++v) {
                    for (int64_t m = 0; m <= max_m; ++m) {
                        const size_t e = m*(m+1)/2;
                        const auto a = edge[(m%4)*states+v];
                        const int64_t add = x[i]*sign*((a&1) ? -1 : 1)*(2*m+1);
                        const size_t src = (a/2)*width, dst = v*width+e;
                        auto *out = next.data()+dst;
                        const auto *in = prev.data()+src;
                        if (carry) {
                            for (size_t j = 0; j < width-e; ++j) {
                                if (!m || in[j]+add > out[j]) {
                                    out[j] = in[j]+add;
                                    child[dst+j] = i == d/2 ? src+j : parent[src+j];
                                }
                            }
                        } else if (!m) {
                            for (size_t j = 0; j < width; ++j) out[j] = in[j]+add;
                        } else {
                            for (size_t j = 0; j < width-e; ++j)
                                out[j] = std::max(out[j], in[j]+add);
                        }
                    }
                }
                prev.swap(next);
                if (carry) parent.swap(child);
            }
            if (!trace) std::copy_n(prev.data()+s*width, width, closed.data()+r*width);
        }
        Py_END_ALLOW_THREADS
        if (trace) {
            const size_t last = end*width+budget;
            return Py_BuildValue("Lnn", (long long)prev[last],
                                 Py_ssize_t(parent[last]/width), Py_ssize_t(parent[last]%width));
        }
        return PyBytes_FromStringAndSize(reinterpret_cast<const char *>(closed.data()),
                                         closed.size()*sizeof(int64_t));
    } catch (const std::exception &) {
        return PyErr_NoMemory();
    }
}

static PyMethodDef methods[] = {{"run", run, METH_VARARGS, nullptr}, {nullptr}};
static PyModuleDef module = {PyModuleDef_HEAD_INIT, "_ball_dp", nullptr, -1, methods};
PyMODINIT_FUNC PyInit__ball_dp() { return PyModule_Create(&module); }
