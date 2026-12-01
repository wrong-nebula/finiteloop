/* Native Apple Silicon M1+ Extended-ABI MAP_JIT Verifier & dudect Auditor (`extended_jit_verifier.c`).
 *
 * Breaks the pure single-register leaf-ABI ceiling with 3 native Apple Silicon ABIs:
 *   1. `EVAL_U128`:  struct { uint64_t r0, r1; } fn(x0..x5)         -- __uint128_t, NSRange, divmod
 *   2. `EVAL_HFA4`:  uint64x2x4_t fn(v0..v5)                        -- 256-bit NEON pairs, CGRect (d0..d3)
 *   3. `EVAL_MEM64`: uint64_t fn(const uint8_t *in64, uint8_t *out64, uint64_t x2, uint64_t x3)
 *                    with PROT_NONE guard pages + read-only in_buf (SIGSEGV on any OOB / write-to-in!)
 *   4. `DUDECT_MEM64`: live Apple Silicon Welch's t-test on 64-byte secret buffers (`in_buf`).
 */

#include <arm_neon.h>
#include <errno.h>
#include <inttypes.h>
#include <libkern/OSCacheControl.h>
#include <mach/mach_time.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#define MAX_CODE_BYTES 4096
#define MAX_VECTORS 32
#define BUF_BYTES 64

typedef struct {
    uint64_t r0;
    uint64_t r1;
} U128Pair;

typedef U128Pair (*fn_u128_t)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
typedef uint64x2x4_t (*fn_hfa4_t)(uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t);
typedef uint64_t (*fn_mem64_t)(const uint8_t *, uint8_t *, uint64_t, uint64_t);

typedef struct {
    int ok;
    int crashed;
    int sig;
    int passed;
    int total;
    double ns_per_call;
    uint64_t out_r0[MAX_VECTORS];
    uint64_t out_r1[MAX_VECTORS];
} U128Result;

typedef struct {
    int ok;
    int crashed;
    int sig;
    int passed;
    int total;
    double ns_per_call;
    uint64_t out_v[MAX_VECTORS][8]; /* 4 x (lo, hi) */
} Hfa4Result;

typedef struct {
    int ok;
    int crashed;
    int sig;
    int passed;
    int total;
    double ns_per_call;
    uint64_t out_ret[MAX_VECTORS];
    uint8_t out_buf[MAX_VECTORS][BUF_BYTES];
    uint8_t out_in_buf[MAX_VECTORS][BUF_BYTES];
} Mem64Result;

typedef struct {
    int ok;
    int crashed;
    int sig;
    int rounds;
    double mean_a_ns;
    double mean_b_ns;
    double welch_t;
} DudectMemResult;

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex(const char *hex, uint8_t *out, size_t max_len) {
    size_t n = 0;
    int hi = -1;
    for (const char *p = hex; *p; p++) {
        if (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n' || *p == ',' || *p == ':')
            continue;
        int v = hex_val(*p);
        if (v < 0) return -1;
        if (hi < 0) {
            hi = v;
        } else {
            if (n >= max_len) return -1;
            out[n++] = (uint8_t)((hi << 4) | v);
            hi = -1;
        }
    }
    if (hi >= 0) return -1;
    return (int)n;
}

static double mach_ticks_to_ns(uint64_t ticks) {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return ((double)ticks * (double)tb.numer) / (double)tb.denom;
}

static uint64x2_t make_u64x2(uint64_t lo, uint64_t hi) {
    uint64_t arr[2] = {lo, hi};
    return vld1q_u64(arr);
}

static void *map_jit_code(const uint8_t *code, size_t code_len) {
    size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
    void *mem = mmap(
        NULL,
        page_sz,
        PROT_READ | PROT_WRITE | PROT_EXEC,
        MAP_PRIVATE | MAP_ANON | MAP_JIT,
        -1,
        0
    );
    if (mem == MAP_FAILED) return NULL;
    pthread_jit_write_protect_np(0);
    memcpy(mem, code, code_len);
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(mem, code_len);
    return mem;
}

/* Allocate 3 pages: [PROT_NONE][RW][PROT_NONE]; return pointer to middle page */
static uint8_t *alloc_guarded_page(size_t *out_page_sz) {
    size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
    *out_page_sz = page_sz;
    uint8_t *base = mmap(NULL, 3 * page_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (base == MAP_FAILED) return NULL;
    if (mprotect(base, page_sz, PROT_NONE) != 0) return NULL;
    if (mprotect(base + 2 * page_sz, page_sz, PROT_NONE) != 0) return NULL;
    return base + page_sz;
}

/* ---------------- 1. EVAL_U128 (x0, x1 pair return) ---------------- */
static int run_isolated_u128(
    const uint8_t *code,
    size_t code_len,
    const uint64_t (*inputs)[6],
    const uint64_t (*expected)[2],
    int has_expected,
    int num_vectors,
    int bench_iters,
    U128Result *res
) {
    memset(res, 0, sizeof(*res));
    res->total = num_vectors;
    if (code_len == 0 || (code_len % 4) != 0 || code_len > MAX_CODE_BYTES) return 0;

    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        alarm(1);
        void *mem = map_jit_code(code, code_len);
        if (!mem) _exit(120);
        fn_u128_t fn = (fn_u128_t)mem;
        U128Result child;
        memset(&child, 0, sizeof(child));
        child.ok = 1;
        child.total = num_vectors;
        for (int i = 0; i < num_vectors; i++) {
            U128Pair p = fn(inputs[i][0], inputs[i][1], inputs[i][2], inputs[i][3], inputs[i][4], inputs[i][5]);
            child.out_r0[i] = p.r0;
            child.out_r1[i] = p.r1;
            if (!has_expected || (p.r0 == expected[i][0] && p.r1 == expected[i][1])) {
                child.passed++;
            }
        }
        if (bench_iters > 0 && num_vectors > 0) {
            volatile uint64_t sink = 0;
            for (int w = 0; w < 64; w++) {
                U128Pair p = fn(inputs[0][0], inputs[0][1], inputs[0][2], inputs[0][3], inputs[0][4], inputs[0][5]);
                sink ^= p.r0 ^ p.r1;
            }
            uint64_t t0 = mach_absolute_time();
            for (int b = 0; b < bench_iters; b++) {
                int idx = b % num_vectors;
                U128Pair p = fn(inputs[idx][0], inputs[idx][1], inputs[idx][2], inputs[idx][3], inputs[idx][4], inputs[idx][5]);
                sink ^= p.r0 ^ p.r1;
            }
            uint64_t t1 = mach_absolute_time();
            child.ns_per_call = mach_ticks_to_ns(t1 - t0) / (double)bench_iters;
            (void)sink;
        }
        ssize_t wr = write(pipefd[1], &child, sizeof(child));
        (void)wr;
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    ssize_t got = read(pipefd[0], res, sizeof(*res));
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        res->ok = 0;
        res->crashed = 1;
        res->sig = WTERMSIG(status);
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || got != (ssize_t)sizeof(*res)) {
        res->ok = 0;
        res->crashed = 1;
    }
    return 0;
}

/* ---------------- 2. EVAL_HFA4 (v0..v3 / CGRect d0..d3 return) ---------------- */
static int run_isolated_hfa4(
    const uint8_t *code,
    size_t code_len,
    const uint64_t (*inputs)[12], /* 6 x (lo, hi) */
    const uint64_t (*expected)[8], /* 4 x (lo, hi) */
    int has_expected,
    int compare_mask_u64, /* bitmask of which of the 8 u64 halves to check (e.g. 0x0f for v0..v1, 0x55 for d0..d3, 0xff for all) */
    int num_vectors,
    int bench_iters,
    Hfa4Result *res
) {
    memset(res, 0, sizeof(*res));
    res->total = num_vectors;
    if (code_len == 0 || (code_len % 4) != 0 || code_len > MAX_CODE_BYTES) return 0;

    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        alarm(1);
        void *mem = map_jit_code(code, code_len);
        if (!mem) _exit(120);
        fn_hfa4_t fn = (fn_hfa4_t)mem;
        Hfa4Result child;
        memset(&child, 0, sizeof(child));
        child.ok = 1;
        child.total = num_vectors;
        for (int i = 0; i < num_vectors; i++) {
            uint64x2_t v0 = make_u64x2(inputs[i][0], inputs[i][1]);
            uint64x2_t v1 = make_u64x2(inputs[i][2], inputs[i][3]);
            uint64x2_t v2 = make_u64x2(inputs[i][4], inputs[i][5]);
            uint64x2_t v3 = make_u64x2(inputs[i][6], inputs[i][7]);
            uint64x2_t v4 = make_u64x2(inputs[i][8], inputs[i][9]);
            uint64x2_t v5 = make_u64x2(inputs[i][10], inputs[i][11]);
            uint64x2x4_t r = fn(v0, v1, v2, v3, v4, v5);
            uint64_t out[8];
            vst1q_u64(&out[0], r.val[0]);
            vst1q_u64(&out[2], r.val[1]);
            vst1q_u64(&out[4], r.val[2]);
            vst1q_u64(&out[6], r.val[3]);
            memcpy(child.out_v[i], out, sizeof(out));
            int match = 1;
            if (has_expected) {
                for (int k = 0; k < 8; k++) {
                    if ((compare_mask_u64 & (1 << k)) && out[k] != expected[i][k]) {
                        match = 0;
                        break;
                    }
                }
            }
            if (match) child.passed++;
        }
        if (bench_iters > 0 && num_vectors > 0) {
            volatile uint64_t sink = 0;
            uint64x2_t v0 = make_u64x2(inputs[0][0], inputs[0][1]);
            uint64x2_t v1 = make_u64x2(inputs[0][2], inputs[0][3]);
            uint64x2_t v2 = make_u64x2(inputs[0][4], inputs[0][5]);
            uint64x2_t v3 = make_u64x2(inputs[0][6], inputs[0][7]);
            uint64x2_t v4 = make_u64x2(inputs[0][8], inputs[0][9]);
            uint64x2_t v5 = make_u64x2(inputs[0][10], inputs[0][11]);
            for (int w = 0; w < 64; w++) {
                uint64x2x4_t r = fn(v0, v1, v2, v3, v4, v5);
                sink ^= vgetq_lane_u64(r.val[0], 0);
            }
            uint64_t t0 = mach_absolute_time();
            for (int b = 0; b < bench_iters; b++) {
                uint64x2x4_t r = fn(v0, v1, v2, v3, v4, v5);
                sink ^= vgetq_lane_u64(r.val[0], 0);
            }
            uint64_t t1 = mach_absolute_time();
            child.ns_per_call = mach_ticks_to_ns(t1 - t0) / (double)bench_iters;
            (void)sink;
        }
        ssize_t wr = write(pipefd[1], &child, sizeof(child));
        (void)wr;
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    ssize_t got = read(pipefd[0], res, sizeof(*res));
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        res->ok = 0;
        res->crashed = 1;
        res->sig = WTERMSIG(status);
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || got != (ssize_t)sizeof(*res)) {
        res->ok = 0;
        res->crashed = 1;
    }
    return 0;
}

static uint64_t canonicalize_mem64_ret(uint64_t rv, const uint8_t *in_ptr, const uint8_t *out_ptr) {
    uint64_t ib = (uint64_t)(uintptr_t)in_ptr;
    uint64_t ob = (uint64_t)(uintptr_t)out_ptr;
    if (rv >= ib && rv <= ib + BUF_BYTES) return 0x10000000ULL + (rv - ib);
    if (rv >= ob && rv <= ob + BUF_BYTES) return 0x20000000ULL + (rv - ob);
    return rv;
}

/* ---------------- 3. EVAL_MEM64 (Guard-paged 64B in_buf/out_buf + loops) ---------------- */
static void fill_deterministic_aux(uint8_t *dst, uint64_t seed) {
    uint64_t z = seed ^ 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < BUF_BYTES; i++) {
        z += 0x9e3779b97f4a7c15ULL;
        uint64_t t = z;
        t = (t ^ (t >> 30)) * 0xbf58476d1ce4e5b9ULL;
        t = (t ^ (t >> 27)) * 0x94d049bb133111ebULL;
        t = t ^ (t >> 31);
        dst[i] = (uint8_t)(t & 0xffu);
    }
}

static int run_isolated_mem64(
    const uint8_t *code,
    size_t code_len,
    const uint8_t (*in_bufs)[BUF_BYTES],
    const uint8_t (*init_outs)[BUF_BYTES],
    const uint64_t *x2s,
    const uint64_t *x3s,
    const uint64_t *exp_rets,
    const uint8_t (*exp_outs)[BUF_BYTES],
    const uint8_t (*exp_ins)[BUF_BYTES],
    int has_expected,
    int in_rw,
    int x2_is_buf,
    int num_vectors,
    int bench_iters,
    Mem64Result *res
) {
    memset(res, 0, sizeof(*res));
    res->total = num_vectors;
    if (code_len == 0 || (code_len % 4) != 0 || code_len > MAX_CODE_BYTES) return 0;

    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        alarm(1);
        void *mem = map_jit_code(code, code_len);
        if (!mem) _exit(120);
        size_t page_sz = 0;
        uint8_t *in_page = alloc_guarded_page(&page_sz);
        uint8_t *out_page = alloc_guarded_page(&page_sz);
        uint8_t *aux_page = x2_is_buf ? alloc_guarded_page(&page_sz) : NULL;
        if (!in_page || !out_page || (x2_is_buf && !aux_page)) _exit(121);

        /* Place 64B buffers flush against the upper PROT_NONE guard page (16B aligned) */
        uint8_t *in_ptr = in_page + page_sz - BUF_BYTES;
        uint8_t *out_ptr = out_page + page_sz - BUF_BYTES;
        uint8_t *aux_ptr = aux_page ? (aux_page + page_sz - BUF_BYTES) : NULL;
        fn_mem64_t fn = (fn_mem64_t)mem;

        Mem64Result child;
        memset(&child, 0, sizeof(child));
        child.ok = 1;
        child.total = num_vectors;

        for (int i = 0; i < num_vectors; i++) {
            if (mprotect(in_page, page_sz, PROT_READ | PROT_WRITE) != 0) _exit(122);
            memcpy(in_ptr, in_bufs[i], BUF_BYTES);
            if (!in_rw) {
                /* Make in_buf strictly read-only so any accidental write traps immediately */
                if (mprotect(in_page, page_sz, PROT_READ) != 0) _exit(123);
            }
            memcpy(out_ptr, init_outs[i], BUF_BYTES);
            uint64_t x2_arg = x2s[i];
            if (x2_is_buf && aux_page && aux_ptr) {
                if (mprotect(aux_page, page_sz, PROT_READ | PROT_WRITE) != 0) _exit(124);
                fill_deterministic_aux(aux_ptr, x2s[i] ^ ((uint64_t)i * 0x10001ULL));
                if (mprotect(aux_page, page_sz, PROT_READ) != 0) _exit(125);
                x2_arg = (uint64_t)(uintptr_t)aux_ptr;
            }

            uint64_t raw_rv = fn((const uint8_t *)in_ptr, out_ptr, x2_arg, x3s[i]);
            uint64_t rv = canonicalize_mem64_ret(raw_rv, in_ptr, out_ptr);
            child.out_ret[i] = rv;
            memcpy(child.out_buf[i], out_ptr, BUF_BYTES);
            memcpy(child.out_in_buf[i], in_ptr, BUF_BYTES);
            int in_match = (!in_rw || exp_ins == NULL || memcmp(in_ptr, exp_ins[i], BUF_BYTES) == 0);
            if (!has_expected || (rv == exp_rets[i] && memcmp(out_ptr, exp_outs[i], BUF_BYTES) == 0 && in_match)) {
                child.passed++;
            }
        }
        if (bench_iters > 0 && num_vectors > 0) {
            if (mprotect(in_page, page_sz, PROT_READ | PROT_WRITE) != 0) _exit(122);
            memcpy(in_ptr, in_bufs[0], BUF_BYTES);
            if (!in_rw) {
                if (mprotect(in_page, page_sz, PROT_READ) != 0) _exit(123);
            }
            memcpy(out_ptr, init_outs[0], BUF_BYTES);
            uint64_t x2_arg = x2s[0];
            if (x2_is_buf && aux_page && aux_ptr) {
                if (mprotect(aux_page, page_sz, PROT_READ | PROT_WRITE) != 0) _exit(124);
                fill_deterministic_aux(aux_ptr, x2s[0]);
                if (mprotect(aux_page, page_sz, PROT_READ) != 0) _exit(125);
                x2_arg = (uint64_t)(uintptr_t)aux_ptr;
            }
            volatile uint64_t sink = 0;
            for (int w = 0; w < 64; w++) {
                sink ^= fn((const uint8_t *)in_ptr, out_ptr, x2_arg, x3s[0]);
            }
            uint64_t t0 = mach_absolute_time();
            for (int b = 0; b < bench_iters; b++) {
                sink ^= fn((const uint8_t *)in_ptr, out_ptr, x2_arg, x3s[0]);
            }
            uint64_t t1 = mach_absolute_time();
            child.ns_per_call = mach_ticks_to_ns(t1 - t0) / (double)bench_iters;
            (void)sink;
        }
        ssize_t wr = write(pipefd[1], &child, sizeof(child));
        (void)wr;
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    ssize_t got = read(pipefd[0], res, sizeof(*res));
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        res->ok = 0;
        res->crashed = 1;
        res->sig = WTERMSIG(status);
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || got != (ssize_t)sizeof(*res)) {
        res->ok = 0;
        res->crashed = 1;
    }
    return 0;
}

/* ---------------- 4. DUDECT_MEM64 (Live Secret-Buffer Timing Leak Detector) ---------------- */
static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int run_isolated_dudect_mem64(
    const uint8_t *code,
    size_t code_len,
    int rounds,
    int batch_iters,
    uint64_t x2,
    uint64_t x3,
    int in_rw,
    int x2_is_buf,
    DudectMemResult *res
) {
    memset(res, 0, sizeof(*res));
    if (rounds < 20) rounds = 20;
    if (rounds > 1000) rounds = 1000;
    if (batch_iters < 32) batch_iters = 32;
    if (batch_iters > 4096) batch_iters = 4096;

    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]);
        close(pipefd[1]);
        return -1;
    }
    if (pid == 0) {
        close(pipefd[0]);
        alarm(3);
        void *mem = map_jit_code(code, code_len);
        if (!mem) _exit(120);
        size_t page_sz = 0;
        uint8_t *in_page_a = alloc_guarded_page(&page_sz);
        uint8_t *in_page_b = alloc_guarded_page(&page_sz);
        uint8_t *out_page = alloc_guarded_page(&page_sz);
        uint8_t *aux_page = x2_is_buf ? alloc_guarded_page(&page_sz) : NULL;
        if (!in_page_a || !in_page_b || !out_page || (x2_is_buf && !aux_page)) _exit(121);

        uint8_t *in_a = in_page_a + page_sz - BUF_BYTES;
        uint8_t *in_b = in_page_b + page_sz - BUF_BYTES;
        uint8_t *out_p = out_page + page_sz - BUF_BYTES;
        if (x2_is_buf && aux_page) {
            uint8_t *aux_p = aux_page + page_sz - BUF_BYTES;
            fill_deterministic_aux(aux_p, x2 ^ 0x5A5A5A5AULL);
            mprotect(aux_page, page_sz, PROT_READ);
            x2 = (uint64_t)(uintptr_t)aux_p;
        }

        /* Class A: identical halves (worst-case for memcmp / all-matching branches) */
        for (int i = 0; i < 32; i++) {
            in_a[i] = (uint8_t)(0x42 ^ i);
            in_a[32 + i] = (uint8_t)(0x42 ^ i);
        }
        /* Class B: differs at byte 0 + high-entropy bytes (best-case early exit / random secret) */
        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < BUF_BYTES; i++) {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            in_b[i] = (uint8_t)((rng * 0x2545F4914F6CDD1DULL) >> 56);
        }
        in_b[0] = (uint8_t)(in_b[32] ^ 0xFF);
        if (!in_rw) {
            mprotect(in_page_a, page_sz, PROT_READ);
            mprotect(in_page_b, page_sz, PROT_READ);
        }

        fn_mem64_t fn = (fn_mem64_t)mem;
        double *ta = (double *)calloc((size_t)rounds, sizeof(double));
        double *tb = (double *)calloc((size_t)rounds, sizeof(double));
        volatile uint64_t sink = 0;

        /* Warmup */
        for (int w = 0; w < 64; w++) {
            sink ^= fn(in_a, out_p, x2, x3);
            sink ^= fn(in_b, out_p, x2, x3);
        }

        for (int r = 0; r < rounds; r++) {
            int order = (r & 1);
            for (int step = 0; step < 2; step++) {
                int cls = order ^ step;
                const uint8_t *inp = cls == 0 ? in_a : in_b;
                uint64_t t0 = mach_absolute_time();
                for (int k = 0; k < batch_iters; k++) {
                    sink ^= fn(inp, out_p, x2, x3);
                }
                uint64_t t1 = mach_absolute_time();
                double ns = mach_ticks_to_ns(t1 - t0) / (double)batch_iters;
                if (cls == 0) ta[r] = ns;
                else tb[r] = ns;
            }
        }
        (void)sink;

        /* Trim top/bottom 5% outliers */
        qsort(ta, (size_t)rounds, sizeof(double), cmp_double);
        qsort(tb, (size_t)rounds, sizeof(double), cmp_double);
        int lo = rounds / 20;
        int hi = rounds - lo;
        int n = hi - lo;
        double ma = 0.0, mb = 0.0;
        for (int i = lo; i < hi; i++) {
            ma += ta[i];
            mb += tb[i];
        }
        ma /= (double)n;
        mb /= (double)n;
        double va = 0.0, vb = 0.0;
        for (int i = lo; i < hi; i++) {
            double da = ta[i] - ma;
            double db = tb[i] - mb;
            va += da * da;
            vb += db * db;
        }
        va /= (double)(n - 1);
        vb /= (double)(n - 1);
        double denom = sqrt((va + vb) / (double)n);
        double tstat = (denom > 1e-12) ? ((ma - mb) / denom) : 0.0;

        DudectMemResult child;
        memset(&child, 0, sizeof(child));
        child.ok = 1;
        child.rounds = n;
        child.mean_a_ns = ma;
        child.mean_b_ns = mb;
        child.welch_t = tstat;
        free(ta);
        free(tb);
        ssize_t wr = write(pipefd[1], &child, sizeof(child));
        (void)wr;
        close(pipefd[1]);
        _exit(0);
    }
    close(pipefd[1]);
    ssize_t got = read(pipefd[0], res, sizeof(*res));
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        res->ok = 0;
        res->crashed = 1;
        res->sig = WTERMSIG(status);
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || got != (ssize_t)sizeof(*res)) {
        res->ok = 0;
        res->crashed = 1;
    }
    return 0;
}

static void print_hex_bytes(const uint8_t *buf, size_t n) {
    putchar('"');
    for (size_t i = 0; i < n; i++) {
        printf("%02x", buf[i]);
    }
    putchar('"');
}

int main(void) {
    static char line[65536];
    while (fgets(line, sizeof(line), stdin)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '\n') continue;

        if (strncmp(p, "QUIT", 4) == 0) {
            printf("{\"ok\":true,\"quit\":true}\n");
            fflush(stdout);
            break;
        }

        if (strncmp(p, "EVAL_U128 ", 10) == 0) {
            char *tok = strtok(p + 10, " \t\r\n");
            if (!tok) continue;
            uint8_t code[MAX_CODE_BYTES];
            int clen = parse_hex(tok, code, sizeof(code));
            char *t_bi = strtok(NULL, " \t\r\n");
            char *t_ro = strtok(NULL, " \t\r\n");
            char *t_he = strtok(NULL, " \t\r\n");
            char *t_nv = strtok(NULL, " \t\r\n");
            if (clen <= 0 || !t_bi || !t_ro || !t_he || !t_nv) {
                printf("{\"ok\":false,\"error\":\"bad_args\"}\n");
                fflush(stdout);
                continue;
            }
            int bench_iters = atoi(t_bi);
            int return_outputs = atoi(t_ro);
            int has_expected = atoi(t_he);
            int nv = atoi(t_nv);
            if (nv < 0 || nv > MAX_VECTORS) nv = MAX_VECTORS;
            uint64_t inputs[MAX_VECTORS][6];
            uint64_t expected[MAX_VECTORS][2];
            int bad = 0;
            for (int i = 0; i < nv; i++) {
                for (int j = 0; j < 6; j++) {
                    char *t = strtok(NULL, " \t\r\n");
                    if (!t) { bad = 1; break; }
                    inputs[i][j] = strtoull(t, NULL, 16);
                }
                if (has_expected && !bad) {
                    for (int j = 0; j < 2; j++) {
                        char *t = strtok(NULL, " \t\r\n");
                        if (!t) { bad = 1; break; }
                        expected[i][j] = strtoull(t, NULL, 16);
                    }
                }
            }
            if (bad) {
                printf("{\"ok\":false,\"error\":\"truncated_vectors\"}\n");
                fflush(stdout);
                continue;
            }
            U128Result r;
            run_isolated_u128(code, (size_t)clen, inputs, expected, has_expected, nv, bench_iters, &r);
            printf("{\"ok\":%s,\"crashed\":%s,\"sig\":%d,\"passed\":%d,\"total\":%d,\"ns_per_call\":%.4f",
                   r.ok ? "true" : "false", r.crashed ? "true" : "false", r.sig, r.passed, r.total, r.ns_per_call);
            if (return_outputs && r.ok) {
                printf(",\"outputs\":[");
                for (int i = 0; i < nv; i++) {
                    if (i) putchar(',');
                    printf("[\"%" PRIx64 "\",\"%" PRIx64 "\"]", r.out_r0[i], r.out_r1[i]);
                }
                putchar(']');
            }
            printf("}\n");
            fflush(stdout);
            continue;
        }

        if (strncmp(p, "EVAL_HFA4 ", 10) == 0) {
            char *tok = strtok(p + 10, " \t\r\n");
            if (!tok) continue;
            uint8_t code[MAX_CODE_BYTES];
            int clen = parse_hex(tok, code, sizeof(code));
            char *t_bi = strtok(NULL, " \t\r\n");
            char *t_ro = strtok(NULL, " \t\r\n");
            char *t_he = strtok(NULL, " \t\r\n");
            char *t_cm = strtok(NULL, " \t\r\n");
            char *t_nv = strtok(NULL, " \t\r\n");
            if (clen <= 0 || !t_bi || !t_ro || !t_he || !t_cm || !t_nv) {
                printf("{\"ok\":false,\"error\":\"bad_args\"}\n");
                fflush(stdout);
                continue;
            }
            int bench_iters = atoi(t_bi);
            int return_outputs = atoi(t_ro);
            int has_expected = atoi(t_he);
            int cmp_mask = (int)strtol(t_cm, NULL, 16);
            int nv = atoi(t_nv);
            if (nv < 0 || nv > MAX_VECTORS) nv = MAX_VECTORS;
            uint64_t inputs[MAX_VECTORS][12];
            uint64_t expected[MAX_VECTORS][8];
            int bad = 0;
            for (int i = 0; i < nv; i++) {
                for (int j = 0; j < 12; j++) {
                    char *t = strtok(NULL, " \t\r\n");
                    if (!t) { bad = 1; break; }
                    inputs[i][j] = strtoull(t, NULL, 16);
                }
                if (has_expected && !bad) {
                    for (int j = 0; j < 8; j++) {
                        char *t = strtok(NULL, " \t\r\n");
                        if (!t) { bad = 1; break; }
                        expected[i][j] = strtoull(t, NULL, 16);
                    }
                }
            }
            if (bad) {
                printf("{\"ok\":false,\"error\":\"truncated_vectors\"}\n");
                fflush(stdout);
                continue;
            }
            Hfa4Result r;
            run_isolated_hfa4(code, (size_t)clen, inputs, expected, has_expected, cmp_mask, nv, bench_iters, &r);
            printf("{\"ok\":%s,\"crashed\":%s,\"sig\":%d,\"passed\":%d,\"total\":%d,\"ns_per_call\":%.4f",
                   r.ok ? "true" : "false", r.crashed ? "true" : "false", r.sig, r.passed, r.total, r.ns_per_call);
            if (return_outputs && r.ok) {
                printf(",\"outputs\":[");
                for (int i = 0; i < nv; i++) {
                    if (i) putchar(',');
                    putchar('[');
                    for (int k = 0; k < 8; k++) {
                        if (k) putchar(',');
                        printf("\"%" PRIx64 "\"", r.out_v[i][k]);
                    }
                    putchar(']');
                }
                putchar(']');
            }
            printf("}\n");
            fflush(stdout);
            continue;
        }

        if (strncmp(p, "EVAL_MEM64 ", 11) == 0 || strncmp(p, "EVAL_MEM64_RW ", 14) == 0 || strncmp(p, "EVAL_MEM64_RW3 ", 15) == 0) {
            int x2_is_buf = (strncmp(p, "EVAL_MEM64_RW3 ", 15) == 0);
            int in_rw = x2_is_buf || (strncmp(p, "EVAL_MEM64_RW ", 14) == 0);
            int off = x2_is_buf ? 15 : (in_rw ? 14 : 11);
            char *tok = strtok(p + off, " \t\r\n");
            if (!tok) continue;
            uint8_t code[MAX_CODE_BYTES];
            int clen = parse_hex(tok, code, sizeof(code));
            char *t_bi = strtok(NULL, " \t\r\n");
            char *t_ro = strtok(NULL, " \t\r\n");
            char *t_he = strtok(NULL, " \t\r\n");
            char *t_nv = strtok(NULL, " \t\r\n");
            if (clen <= 0 || !t_bi || !t_ro || !t_he || !t_nv) {
                printf("{\"ok\":false,\"error\":\"bad_args\"}\n");
                fflush(stdout);
                continue;
            }
            int bench_iters = atoi(t_bi);
            int return_outputs = atoi(t_ro);
            int has_expected = atoi(t_he);
            int nv = atoi(t_nv);
            if (nv < 0 || nv > MAX_VECTORS) nv = MAX_VECTORS;
            uint8_t in_bufs[MAX_VECTORS][BUF_BYTES];
            uint8_t init_outs[MAX_VECTORS][BUF_BYTES];
            uint64_t x2s[MAX_VECTORS], x3s[MAX_VECTORS], exp_rets[MAX_VECTORS];
            uint8_t exp_outs[MAX_VECTORS][BUF_BYTES];
            uint8_t exp_ins[MAX_VECTORS][BUF_BYTES];
            int bad = 0;
            for (int i = 0; i < nv; i++) {
                char *ti = strtok(NULL, " \t\r\n");
                char *to = strtok(NULL, " \t\r\n");
                char *t2 = strtok(NULL, " \t\r\n");
                char *t3 = strtok(NULL, " \t\r\n");
                if (!ti || !to || !t2 || !t3) { bad = 1; break; }
                if (parse_hex(ti, in_bufs[i], BUF_BYTES) != BUF_BYTES) { bad = 1; break; }
                if (parse_hex(to, init_outs[i], BUF_BYTES) != BUF_BYTES) { bad = 1; break; }
                x2s[i] = strtoull(t2, NULL, 16);
                x3s[i] = strtoull(t3, NULL, 16);
                if (has_expected) {
                    char *ter = strtok(NULL, " \t\r\n");
                    char *teo = strtok(NULL, " \t\r\n");
                    if (!ter || !teo) { bad = 1; break; }
                    exp_rets[i] = strtoull(ter, NULL, 16);
                    if (parse_hex(teo, exp_outs[i], BUF_BYTES) != BUF_BYTES) { bad = 1; break; }
                    if (in_rw) {
                        char *tei = strtok(NULL, " \t\r\n");
                        if (!tei || parse_hex(tei, exp_ins[i], BUF_BYTES) != BUF_BYTES) { bad = 1; break; }
                    }
                }
            }
            if (bad) {
                printf("{\"ok\":false,\"error\":\"truncated_mem_vectors\"}\n");
                fflush(stdout);
                continue;
            }
            Mem64Result r;
            run_isolated_mem64(
                code, (size_t)clen, in_bufs, init_outs, x2s, x3s,
                exp_rets, exp_outs, in_rw ? exp_ins : NULL,
                has_expected, in_rw, x2_is_buf, nv, bench_iters, &r
            );
            printf("{\"ok\":%s,\"crashed\":%s,\"sig\":%d,\"passed\":%d,\"total\":%d,\"ns_per_call\":%.4f",
                   r.ok ? "true" : "false", r.crashed ? "true" : "false", r.sig, r.passed, r.total, r.ns_per_call);
            if (return_outputs && r.ok) {
                printf(",\"outputs\":[");
                for (int i = 0; i < nv; i++) {
                    if (i) putchar(',');
                    printf("{\"ret\":\"%" PRIx64 "\",\"out_hex\":", r.out_ret[i]);
                    print_hex_bytes(r.out_buf[i], BUF_BYTES);
                    if (in_rw) {
                        printf(",\"in_hex\":");
                        print_hex_bytes(r.out_in_buf[i], BUF_BYTES);
                    }
                    putchar('}');
                }
                putchar(']');
            }
            printf("}\n");
            fflush(stdout);
            continue;
        }

        if (strncmp(p, "DUDECT_MEM64 ", 13) == 0 || strncmp(p, "DUDECT_MEM64_RW ", 16) == 0 || strncmp(p, "DUDECT_MEM64_RW3 ", 17) == 0) {
            int x2_is_buf = (strncmp(p, "DUDECT_MEM64_RW3 ", 17) == 0);
            int in_rw = x2_is_buf || (strncmp(p, "DUDECT_MEM64_RW ", 16) == 0);
            int off = x2_is_buf ? 17 : (in_rw ? 16 : 13);
            char *tok = strtok(p + off, " \t\r\n");
            char *tr = strtok(NULL, " \t\r\n");
            char *tb = strtok(NULL, " \t\r\n");
            char *t2 = strtok(NULL, " \t\r\n");
            char *t3 = strtok(NULL, " \t\r\n");
            uint8_t code[MAX_CODE_BYTES];
            int clen = tok ? parse_hex(tok, code, sizeof(code)) : -1;
            if (clen <= 0 || !tr || !tb || !t2 || !t3) {
                printf("{\"ok\":false,\"error\":\"bad_dudect_args\"}\n");
                fflush(stdout);
                continue;
            }
            DudectMemResult r;
            run_isolated_dudect_mem64(
                code, (size_t)clen, atoi(tr), atoi(tb),
                strtoull(t2, NULL, 16), strtoull(t3, NULL, 16), in_rw, x2_is_buf, &r
            );
            printf("{\"ok\":%s,\"crashed\":%s,\"sig\":%d,\"rounds\":%d,\"mean_a_ns\":%.4f,\"mean_b_ns\":%.4f,\"welch_t\":%.4f}\n",
                   r.ok ? "true" : "false", r.crashed ? "true" : "false", r.sig, r.rounds, r.mean_a_ns, r.mean_b_ns, r.welch_t);
            fflush(stdout);
            continue;
        }

        printf("{\"ok\":false,\"error\":\"unknown_cmd\"}\n");
        fflush(stdout);
    }
    return 0;
}
