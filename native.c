// Optional little-endian ARM64/AVX2 kernels. Only the kernels may use AVX2.
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <fenv.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef __linux__
#include <sys/mman.h>
#include <sys/uio.h>
#endif

#if defined(__aarch64__) && !defined(__AARCH64EB__)
#include <arm_neon.h>
#define VECTOR
#elif defined(__x86_64__)
#include <immintrin.h>
#define VECTOR __attribute__((target("avx2")))
#else
#error "Native edfio requires little-endian ARM64 or x86-64"
#endif

VECTOR static void unpack(const uint8_t *p, uint8_t *q, size_t n) {
#ifdef __aarch64__
    for (; n >= 16; n -= 16, p += 48, q += 64) {
        uint8x16x3_t a = vld3q_u8(p);
        uint8x16_t sign = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(a.val[2]), 7));
        uint8x16x4_t b = {{a.val[0], a.val[1], a.val[2], sign}};
        vst4q_u8(q, b);
    }
#else
    // Each 128-bit lane consumes 12 bytes. Leave room for the last 16-byte load.
    const __m256i idx = _mm256_setr_epi8(0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11, 0, 0, 1,
                                         2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11);
    for (; n >= 10; n -= 8, p += 24, q += 32) {
        __m256i v = _mm256_loadu2_m128i((const __m128i *)(p + 12), (const __m128i *)p);
        _mm256_storeu_si256((__m256i *)q, _mm256_srai_epi32(_mm256_shuffle_epi8(v, idx), 8));
    }
#endif
    for (; n; --n, p += 3, q += 4) {
        memcpy(q, p, 3);
        q[3] = -(p[2] >> 7);
    }
}

VECTOR static void pack(const uint8_t *p, uint8_t *q, size_t n) {
#ifdef __aarch64__
    for (; n >= 16; n -= 16, p += 64, q += 48) {
        uint8x16x4_t a = vld4q_u8(p);
        uint8x16x3_t b = {{a.val[0], a.val[1], a.val[2]}};
        vst3q_u8(q, b);
    }
#else
    const __m256i idx = _mm256_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, 0,
                                         1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    // The next iteration or the scalar tail replaces the four padding bytes.
    for (; n >= 10; n -= 8, p += 32, q += 24) {
        __m256i v = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i *)p), idx);
        _mm_storeu_si128((__m128i *)q, _mm256_castsi256_si128(v));
        _mm_storeu_si128((__m128i *)(q + 12), _mm256_extracti128_si256(v, 1));
    }
#endif
    for (; n; --n, p += 4, q += 3)
        memcpy(q, p, 3);
}

#define MAX_THREADS 32
#define BYTES_PER_THREAD (2 * 1024 * 1024)

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    size_t rows, stride, channels, width, item, first, stop;
    const size_t *widths;
    size_t offset;
    int fd, error;
} Group;

#ifdef __linux__
// Many short channels exhaust the iovec limit in just a few records.
// Buffer up to 1 MiB per worker in that case and copy contiguous channel runs.
static void read_file_rows(Group *g) {
    if (g->channels >= 128 && g->stride <= 65536) {
        const size_t block = 16;
        uint8_t *tmp = malloc(block * g->stride);
        if (tmp) {
            for (size_t i = g->first; i < g->stop; i += block) {
                size_t n = g->stop - i < block ? g->stop - i : block;
                ssize_t got;
                do {
                    got = pread(g->fd, tmp, n * g->stride, g->offset + i * g->stride);
                } while (got < 0 && errno == EINTR);
                if (got < 0 || (size_t)got != n * g->stride) {
                    g->error = got < 0 ? errno : EIO;
                    break;
                }
                size_t pos = 0;
                for (size_t c = 0; c < g->channels; ++c) {
                    size_t len = g->widths[c];
                    uint8_t *q = g->dst + pos * g->rows + i * len;
                    for (size_t r = 0; r < n; ++r)
                        memcpy(q + r * len, tmp + pos + r * g->stride, len);
                    pos += len;
                }
            }
            free(tmp);
            return;
        }
    }
    struct iovec vec[1024];
    const size_t batch = 1024 / g->channels;
    for (size_t i = g->first; i < g->stop; i += batch) {
        size_t n = g->stop - i < batch ? g->stop - i : batch;
        size_t k = 0;
        for (size_t r = i; r < i + n; ++r) {
            uint8_t *p = g->dst;
            for (size_t c = 0; c < g->channels; ++c) {
                size_t len = g->widths[c];
                vec[k++] = (struct iovec){p + r * len, len};
                p += g->rows * len;
            }
        }
        ssize_t got;
        do {
            got = preadv(g->fd, vec, k, g->offset + i * g->stride);
        } while (got < 0 && errno == EINTR);
        if (got < 0 || (size_t)got != n * g->stride) {
            g->error = got < 0 ? errno : EIO;
            return;
        }
    }
}
#endif

VECTOR static void *read_rows(void *arg) {
    const Group *g = arg;
#ifdef __linux__
    if (g->widths) {
        read_file_rows(arg);
        return NULL;
    }
#endif
    size_t in_bytes = g->width * (g->item == 4 ? 3 : 2);
    size_t out_bytes = g->width * g->item;
    for (size_t base = g->first; base < g->stop; base += 64) {
        size_t stop = base + 64 < g->stop ? base + 64 : g->stop;
        for (size_t c = 0; c < g->channels; ++c) {
            const uint8_t *p = g->src + c * in_bytes;
            uint8_t *q = g->dst + c * g->rows * out_bytes;
            for (size_t r = base; r < stop; ++r) {
                const uint8_t *src = p + r * g->stride;
                uint8_t *dst = q + r * out_bytes;
                if (g->item == 4)
                    unpack(src, dst, g->width);
                else
                    memcpy(dst, src, in_bytes);
            }
        }
    }
    return NULL;
}

// Workers own disjoint record ranges. The caller handles one range and any
// range for which a thread could not be started.
static int parallel_read(Group group, size_t count) {
    pthread_t threads[MAX_THREADS];
    Group tasks[MAX_THREADS];
    size_t started = 0;
    for (size_t i = 0; i < count; ++i) {
        tasks[i] = group;
        tasks[i].first = group.rows * i / count;
        tasks[i].stop = group.rows * (i + 1) / count;
        if (i + 1 == count || pthread_create(&threads[started], NULL, read_rows, &tasks[i]))
            read_rows(&tasks[i]);
        else
            ++started;
    }
    for (size_t i = 0; i < started; ++i)
        pthread_join(threads[i], NULL);
    for (size_t i = 0; i < count; ++i)
        if (tasks[i].error) return tasks[i].error;
    return 0;
}

static void prepare_pages(uint8_t *dst, size_t len) {
#ifdef MADV_NOHUGEPAGE
    // Avoid contended huge-page faults on first write. Advise only
    // complete pages inside the destination.
    long page = sysconf(_SC_PAGESIZE);
    if (page > 0 && (size_t)page <= len) {
        size_t skip = (-(uintptr_t)dst) % (size_t)page;
        madvise(dst + skip, (len - skip) / page * page, MADV_NOHUGEPAGE);
    }
#endif
}

#ifdef __linux__
static PyObject *read_edf(PyObject *self, PyObject *args) {
    Group g = {0};
    Py_ssize_t offset;
    PyObject *out, *lens;
    if (!PyArg_ParseTuple(args, "inOO!", &g.fd, &offset, &out, &PyList_Type, &lens)) return NULL;
    g.channels = PyList_GET_SIZE(lens);
    size_t widths[1024];
    if (!g.channels || g.channels > 1024 || offset < 0) Py_RETURN_FALSE;
    for (size_t i = 0; i < g.channels; ++i) {
        Py_ssize_t n = PyLong_AsSsize_t(PyList_GET_ITEM(lens, i));
        if (PyErr_Occurred()) return NULL;
        if (n <= 0 || n > 1048576) Py_RETURN_FALSE;
        widths[i] = 2 * n;
        g.stride += widths[i];
    }
    Py_buffer dst;
    if (PyObject_GetBuffer(out, &dst, PyBUF_WRITABLE)) return NULL;
    if (!dst.len || dst.len % g.stride || dst.len > PY_SSIZE_T_MAX - offset ||
        g.stride > (1 << 30) / (1024 / g.channels)) {
        PyBuffer_Release(&dst);
        Py_RETURN_FALSE;
    }
    g.widths = widths;
    g.offset = offset;
    g.rows = dst.len / g.stride;
    g.dst = dst.buf;
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    size_t count = cpus < 1 ? 1 : (cpus < MAX_THREADS ? cpus : MAX_THREADS);
    while (count > 1 && (g.rows < count || dst.len / count < 16 * 1024 * 1024))
        --count;
    int error;
    Py_BEGIN_ALLOW_THREADS
    prepare_pages(g.dst, dst.len);
    error = parallel_read(g, count);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&dst);
    if (error) {
        errno = error;
        return PyErr_SetFromErrno(PyExc_OSError);
    }
    Py_RETURN_TRUE;
}
#endif

static PyObject *read_group(PyObject *self, PyObject *args) {
    Py_buffer src, dst;
    PyObject *out;
    Py_ssize_t offset;
    if (!PyArg_ParseTuple(args, "y*On", &src, &out, &offset)) return NULL;
    if (PyObject_GetBuffer(out, &dst, PyBUF_C_CONTIGUOUS | PyBUF_WRITABLE)) {
        PyBuffer_Release(&src);
        return NULL;
    }
    int ok = 0;
    if (dst.ndim == 3 && dst.len && (dst.itemsize == 2 || dst.itemsize == 4)) {
        size_t channels = dst.shape[0], rows = dst.shape[1], width = dst.shape[2];
        size_t stride = src.len / rows;
        if (src.len % rows == 0 && offset >= 0 && (size_t)offset <= stride &&
            width <= (stride - offset) / channels / (dst.itemsize == 4 ? 3 : 2)) {
            Group g = {.src = (uint8_t *)src.buf + offset, .dst = dst.buf, .rows = rows,
                       .stride = stride, .channels = channels, .width = width, .item = dst.itemsize};
            long cpus = sysconf(_SC_NPROCESSORS_ONLN);
            size_t count = cpus < 1 ? 1 : (cpus < 8 ? cpus : 8);
            while (count > 1 && (rows < count || dst.len / count < BYTES_PER_THREAD))
                --count;
            Py_BEGIN_ALLOW_THREADS
            if (count > 1) prepare_pages(g.dst, dst.len);
            parallel_read(g, count);
            Py_END_ALLOW_THREADS
            ok = 1;
        }
    }
    PyBuffer_Release(&dst);
    PyBuffer_Release(&src);
    return PyBool_FromLong(ok);
}

static PyObject *write_channel(PyObject *self, PyObject *args) {
    Py_buffer src, dst;
    Py_ssize_t rows, offset;
    if (!PyArg_ParseTuple(args, "y*w*nn", &src, &dst, &rows, &offset)) return NULL;
    int ok = src.len > 0 && rows > 0 && src.len % rows == 0 && dst.len % rows == 0 &&
             (src.len / rows) % 4 == 0 && offset >= 0 &&
             src.len / rows / 4 * 3 <= dst.len / rows - offset;
    if (ok) {
        Py_ssize_t stride = src.len / rows;
        Py_BEGIN_ALLOW_THREADS
        for (Py_ssize_t i = 0; i < rows; ++i)
            pack((uint8_t *)src.buf + i * stride,
                 (uint8_t *)dst.buf + i * (dst.len / rows) + offset, stride / 4);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&dst);
    PyBuffer_Release(&src);
    return PyBool_FromLong(ok);
}

// Keep division, subtraction and ties-to-even rounding in NumPy's order.
// Reject exceptional results so NumPy can apply its normal error policy.
VECTOR static int quantize(const double *p, void *q, size_t n, int item, double gain,
                           double offset) {
    size_t i = 0;
    double limit = item == 2 ? 32768.0 : 2147483648.0;
#ifdef __aarch64__
    float64x2_t a = vdupq_n_f64(gain), b = vdupq_n_f64(offset);
    uint64x2_t valid = vdupq_n_u64(UINT64_MAX);
    for (; i + 4 <= n; i += 4) {
        float64x2_t x = vsubq_f64(vdivq_f64(vld1q_f64(p + i), a), b);
        float64x2_t y = vsubq_f64(vdivq_f64(vld1q_f64(p + i + 2), a), b);
        valid = vandq_u64(valid, vcgeq_f64(vminq_f64(x, y), vdupq_n_f64(-limit - 0.5)));
        valid = vandq_u64(valid, vcltq_f64(vmaxq_f64(x, y), vdupq_n_f64(limit - 0.5)));
        int32x4_t v = vmovn_high_s64(vmovn_s64(vcvtnq_s64_f64(x)), vcvtnq_s64_f64(y));
        if (item == 2)
            vst1_s16((int16_t *)q + i, vmovn_s32(v));
        else
            vst1q_s32((int32_t *)q + i, v);
    }
    if (!vminvq_u32(vreinterpretq_u32_u64(valid))) return 0;
#else
    __m256d a = _mm256_set1_pd(gain), b = _mm256_set1_pd(offset);
    __m256d valid = _mm256_castsi256_pd(_mm256_set1_epi32(-1));
    for (; i + 4 <= n; i += 4) {
        __m256d x = _mm256_sub_pd(_mm256_div_pd(_mm256_loadu_pd(p + i), a), b);
        valid = _mm256_and_pd(valid, _mm256_cmp_pd(x, _mm256_set1_pd(-limit - 0.5), _CMP_GE_OQ));
        valid = _mm256_and_pd(valid, _mm256_cmp_pd(x, _mm256_set1_pd(limit - 0.5), _CMP_LT_OQ));
        __m128i v = _mm256_cvtpd_epi32(x);
        if (item == 2)
            _mm_storel_epi64((__m128i *)((int16_t *)q + i), _mm_packs_epi32(v, v));
        else
            _mm_storeu_si128((__m128i *)((int32_t *)q + i), v);
    }
    if (_mm256_movemask_pd(valid) != 15) return 0;
#endif
    for (; i < n; ++i) {
        double x = nearbyint(p[i] / gain - offset);
        if (!(x >= -limit && x < limit)) return 0;
        if (item == 2)
            ((int16_t *)q)[i] = (int16_t)x;
        else
            ((int32_t *)q)[i] = (int32_t)x;
    }
    return 1;
}

VECTOR static void calibrate(const void *p, double *out, size_t n, int item, double gain,
                             double offset) {
    if (item == 2) {
        const int16_t *in = p;
        for (size_t i = 0; i < n; ++i)
            out[i] = (in[i] + offset) * gain;
    } else {
        const int32_t *in = p;
        for (size_t i = 0; i < n; ++i)
            out[i] = (in[i] + offset) * gain;
    }
}

static PyObject *convert(PyObject *self, PyObject *args) {
    Py_buffer src, dst;
    double gain, offset;
    int digital;
    if (!PyArg_ParseTuple(args, "y*w*ddp", &src, &dst, &gain, &offset, &digital)) return NULL;
    Py_buffer *floats = digital ? &src : &dst, *ints = digital ? &dst : &src;
    Py_ssize_t n = floats->len / 8;
    int ok = n > 0 && floats->len % 8 == 0 && (ints->len == n * 2 || ints->len == n * 4) &&
             (uintptr_t)floats->buf % 8 == 0 && (uintptr_t)ints->buf % (ints->len / n) == 0 &&
             isfinite(gain) && gain != 0 && isfinite(offset) && fegetround() == FE_TONEAREST;
    if (ok) {
        int item = (int)(ints->len / n);
        Py_BEGIN_ALLOW_THREADS
        fenv_t env;
        feholdexcept(&env);
        if (digital)
            ok = quantize(src.buf, dst.buf, n, item, gain, offset);
        else
            calibrate(src.buf, dst.buf, n, item, gain, offset);
        if (fetestexcept(FE_OVERFLOW | FE_UNDERFLOW | FE_INVALID)) ok = 0;
        fesetenv(&env);
        Py_END_ALLOW_THREADS
    }
    PyBuffer_Release(&dst);
    PyBuffer_Release(&src);
    return PyBool_FromLong(ok);
}

static PyMethodDef methods[] = {
#ifdef __linux__
    {"read_edf", read_edf, METH_VARARGS, NULL},
#endif
    {"read_group", read_group, METH_VARARGS, NULL},
    {"write_channel", write_channel, METH_VARARGS, NULL},
    {"convert", convert, METH_VARARGS, NULL},
    {NULL, NULL, 0, NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_native", NULL, -1, methods};

PyMODINIT_FUNC PyInit__native(void) {
#ifdef __x86_64__
    if (!__builtin_cpu_supports("avx2")) {
        PyErr_SetString(PyExc_ImportError, "edfio native module requires AVX2");
        return NULL;
    }
#endif
    return PyModule_Create(&module);
}
