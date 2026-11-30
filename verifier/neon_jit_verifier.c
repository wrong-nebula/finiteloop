/* Native Apple Silicon M1+ 128-bit NEON SIMD MAP_JIT Verifier & dudect Auditor (`neon_jit_verifier.c`).
 *
 * ABI (`arm64-neon-v128`):
 *   uint8x16_t fn(uint8x16_t v0, uint8x16_t v1, uint8x16_t v2, uint8x16_t v3)
 *
 * Wire protocol (line-oriented stdin -> JSON stdout, mirrors `arm64_jit_verifier.c`):
 *   EVAL <hex_code> <bench_iters> <return_outputs> <has_expected> <num_vectors> <v0_lo> <v0_hi> ... <v3_hi> [<exp_lo> <exp_hi>] ...
 *   DUDECT <hex_code> <rounds> <batch_iters>
 *   QUIT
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
#define MAX_VECTORS 64

typedef uint64x2_t (*fn_neon_t)(uint64x2_t, uint64x2_t, uint64x2_t, uint64x2_t);

typedef struct {
    int ok;
    int crashed;
    int sig;
    int passed;
    int total;
    double ns_per_call;
    uint64_t out_lo[MAX_VECTORS];
    uint64_t out_hi[MAX_VECTORS];
} NeonRunResult;

typedef struct {
    int ok;
    int crashed;
    int sig;
    int rounds;
    double mean_a_ns;
    double mean_b_ns;
    double welch_t;
} NeonDudectResult;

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

static int run_isolated_neon(
    const uint8_t *code,
    size_t code_len,
    const uint64_t (*inputs)[8], /* 4 x (lo, hi) = 8 u64s */
    const uint64_t (*expected)[2],
    int has_expected,
    int num_vectors,
    int bench_iters,
    NeonRunResult *res
) {
    memset(res, 0, sizeof(*res));
    res->total = num_vectors;
    if (code_len == 0 || (code_len % 4) != 0 || code_len > MAX_CODE_BYTES) {
        return 0;
    }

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

        size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
        void *mem = mmap(NULL, page_sz, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        if (mem == MAP_FAILED) _exit(120);

        pthread_jit_write_protect_np(0);
        memcpy(mem, code, code_len);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(mem, code_len);

        fn_neon_t fn = (fn_neon_t)mem;
        NeonRunResult child_res;
        memset(&child_res, 0, sizeof(child_res));
        child_res.total = num_vectors;
        child_res.ok = 1;

        int passed = 0;
        for (int i = 0; i < num_vectors; i++) {
            uint64x2_t v0 = make_u64x2(inputs[i][0], inputs[i][1]);
            uint64x2_t v1 = make_u64x2(inputs[i][2], inputs[i][3]);
            uint64x2_t v2 = make_u64x2(inputs[i][4], inputs[i][5]);
            uint64x2_t v3 = make_u64x2(inputs[i][6], inputs[i][7]);
            uint64x2_t out = fn(v0, v1, v2, v3);
            uint64_t lo = vgetq_lane_u64(out, 0);
            uint64_t hi = vgetq_lane_u64(out, 1);
            child_res.out_lo[i] = lo;
            child_res.out_hi[i] = hi;
            if (!has_expected || (lo == expected[i][0] && hi == expected[i][1])) {
                passed++;
            }
        }
        child_res.passed = passed;

        if (bench_iters > 0 && num_vectors > 0 && (!has_expected || passed == num_vectors)) {
            uint64x2_t v0 = make_u64x2(inputs[0][0], inputs[0][1]);
            uint64x2_t v1 = make_u64x2(inputs[0][2], inputs[0][3]);
            uint64x2_t v2 = make_u64x2(inputs[0][4], inputs[0][5]);
            uint64x2_t v3 = make_u64x2(inputs[0][6], inputs[0][7]);
            volatile uint64_t sink = 0;
            for (int w = 0; w < 32; w++) {
                uint64x2_t r = fn(v0, v1, v2, v3);
                sink ^= vgetq_lane_u64(r, 0);
            }
            uint64_t t0 = mach_absolute_time();
            for (int it = 0; it < bench_iters; it++) {
                uint64x2_t r = fn(v0, v1, v2, v3);
                v0 = veorq_u64(v0, r);
            }
            uint64_t t1 = mach_absolute_time();
            sink ^= vgetq_lane_u64(v0, 0);
            (void)sink;
            child_res.ns_per_call = mach_ticks_to_ns(t1 - t0) / (double)bench_iters;
        }

        ssize_t wr = write(pipefd[1], &child_res, sizeof(child_res));
        (void)wr;
        close(pipefd[1]);
        _exit(0);
    }

    close(pipefd[1]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}

    ssize_t rd = read(pipefd[0], res, sizeof(*res));
    close(pipefd[0]);
    if (rd != (ssize_t)sizeof(*res) || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        memset(res, 0, sizeof(*res));
        res->crashed = 1;
        res->sig = WIFSIGNALED(status) ? WTERMSIG(status) : -1;
        res->total = num_vectors;
    }
    return 0;
}

static int run_isolated_neon_dudect(
    const uint8_t *code,
    size_t code_len,
    int rounds,
    int batch_iters,
    NeonDudectResult *res
) {
    memset(res, 0, sizeof(*res));
    res->rounds = rounds;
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
        alarm(3);
        size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
        void *mem = mmap(NULL, page_sz, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0);
        if (mem == MAP_FAILED) _exit(120);
        pthread_jit_write_protect_np(0);
        memcpy(mem, code, code_len);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(mem, code_len);

        fn_neon_t fn = (fn_neon_t)mem;
        uint64_t rng = 0x9e3779b97f4a7c15ULL;
        double mean_a = 0.0, m2_a = 0.0, mean_b = 0.0, m2_b = 0.0;
        int n_a = 0, n_b = 0;
        volatile uint64_t sink = 0;

        for (int r = 0; r < rounds; r++) {
            for (int c = 0; c < 2; c++) {
                int cls = (r & 1) ? (1 - c) : c;
                uint64x2_t v0, v1, v2, v3;
                if (cls == 0) {
                    v0 = make_u64x2(0, 0);
                    v1 = make_u64x2(0, 0);
                    v2 = make_u64x2(0, 0);
                    v3 = make_u64x2(0, 0);
                } else {
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    v0 = make_u64x2(rng | 1ULL, ~rng);
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    v1 = make_u64x2(rng, rng * 0xbf58476d1ce4e5b9ULL);
                    v2 = make_u64x2(0x0123456789abcdefULL, 0xfedcba9876543210ULL);
                    v3 = make_u64x2(0xffffffffffffffffULL, 0x8000000000000000ULL);
                }
                uint64_t t0 = mach_absolute_time();
                uint64x2_t acc = v0;
                for (int it = 0; it < batch_iters; it++) {
                    acc = fn(acc, v1, v2, v3);
                }
                uint64_t t1 = mach_absolute_time();
                sink ^= vgetq_lane_u64(acc, 0);
                double ns = mach_ticks_to_ns(t1 - t0) / (double)batch_iters;
                if (cls == 0) {
                    n_a++;
                    double d = ns - mean_a;
                    mean_a += d / n_a;
                    m2_a += d * (ns - mean_a);
                } else {
                    n_b++;
                    double d = ns - mean_b;
                    mean_b += d / n_b;
                    m2_b += d * (ns - mean_b);
                }
            }
        }
        (void)sink;
        double var_a = (n_a > 1) ? (m2_a / (n_a - 1)) : 0.0;
        double var_b = (n_b > 1) ? (m2_b / (n_b - 1)) : 0.0;
        double denom = sqrt((var_a / n_a) + (var_b / n_b));
        NeonDudectResult cr;
        memset(&cr, 0, sizeof(cr));
        cr.ok = 1;
        cr.rounds = rounds;
        cr.mean_a_ns = mean_a;
        cr.mean_b_ns = mean_b;
        cr.welch_t = (denom > 1e-12) ? ((mean_a - mean_b) / denom) : 0.0;
        ssize_t wr = write(pipefd[1], &cr, sizeof(cr));
        (void)wr;
        close(pipefd[1]);
        _exit(0);
    }

    close(pipefd[1]);
    int status = 0;
    while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    ssize_t rd = read(pipefd[0], res, sizeof(*res));
    close(pipefd[0]);
    if (rd != (ssize_t)sizeof(*res) || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        memset(res, 0, sizeof(*res));
        res->crashed = 1;
        res->sig = WIFSIGNALED(status) ? WTERMSIG(status) : -1;
    }
    return 0;
}

int main(void) {
    static char line[131072];
    static uint8_t code[MAX_CODE_BYTES];
    static uint64_t inputs[MAX_VECTORS][8];
    static uint64_t expected[MAX_VECTORS][2];

    while (fgets(line, sizeof(line), stdin) != NULL) {
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (strncmp(p, "QUIT", 4) == 0) break;

        if (strncmp(p, "DUDECT ", 7) == 0) {
            char *tok = strtok(p + 7, " \t\r\n");
            if (!tok) { printf("{\"ok\":false,\"error\":\"bad_dudect\"}\n"); fflush(stdout); continue; }
            int clen = parse_hex(tok, code, MAX_CODE_BYTES);
            char *t_rounds = strtok(NULL, " \t\r\n");
            char *t_iters = strtok(NULL, " \t\r\n");
            int rounds = t_rounds ? atoi(t_rounds) : 200;
            int iters = t_iters ? atoi(t_iters) : 128;
            if (clen <= 0) { printf("{\"ok\":false,\"error\":\"bad_hex\"}\n"); fflush(stdout); continue; }
            NeonDudectResult dr;
            run_isolated_neon_dudect(code, (size_t)clen, rounds, iters, &dr);
            printf(
                "{\"ok\":%s,\"crashed\":%s,\"signal\":%d,\"rounds\":%d,\"mean_a_ns\":%.4f,\"mean_b_ns\":%.4f,\"welch_t\":%.4f}\n",
                dr.ok ? "true" : "false",
                dr.crashed ? "true" : "false",
                dr.sig,
                dr.rounds,
                dr.mean_a_ns,
                dr.mean_b_ns,
                dr.welch_t
            );
            fflush(stdout);
            continue;
        }

        if (strncmp(p, "EVAL ", 5) != 0) {
            printf("{\"ok\":false,\"error\":\"unknown_cmd\"}\n");
            fflush(stdout);
            continue;
        }

        char *hex_tok = strtok(p + 5, " \t\r\n");
        char *t_bench = strtok(NULL, " \t\r\n");
        char *t_ret = strtok(NULL, " \t\r\n");
        char *t_hasexp = strtok(NULL, " \t\r\n");
        char *t_nvec = strtok(NULL, " \t\r\n");
        if (!hex_tok || !t_bench || !t_ret || !t_hasexp || !t_nvec) {
            printf("{\"ok\":false,\"error\":\"bad_eval_header\"}\n");
            fflush(stdout);
            continue;
        }
        int clen = parse_hex(hex_tok, code, MAX_CODE_BYTES);
        int bench_iters = atoi(t_bench);
        int ret_out = atoi(t_ret);
        int has_exp = atoi(t_hasexp);
        int nvec = atoi(t_nvec);
        if (clen <= 0 || nvec < 0 || nvec > MAX_VECTORS) {
            printf("{\"ok\":false,\"error\":\"bad_eval_args\"}\n");
            fflush(stdout);
            continue;
        }

        int parse_ok = 1;
        for (int i = 0; i < nvec && parse_ok; i++) {
            for (int k = 0; k < 8; k++) {
                char *tk = strtok(NULL, " \t\r\n");
                if (!tk) { parse_ok = 0; break; }
                inputs[i][k] = strtoull(tk, NULL, 10);
            }
            if (parse_ok && has_exp) {
                char *el = strtok(NULL, " \t\r\n");
                char *eh = strtok(NULL, " \t\r\n");
                if (!el || !eh) { parse_ok = 0; break; }
                expected[i][0] = strtoull(el, NULL, 10);
                expected[i][1] = strtoull(eh, NULL, 10);
            }
        }
        if (!parse_ok) {
            printf("{\"ok\":false,\"error\":\"truncated_vectors\"}\n");
            fflush(stdout);
            continue;
        }

        NeonRunResult res;
        run_isolated_neon(code, (size_t)clen, inputs, expected, has_exp, nvec, bench_iters, &res);

        printf(
            "{\"ok\":%s,\"crashed\":%s,\"signal\":%d,\"passed\":%d,\"total\":%d,\"ns_per_call\":%.4f",
            res.ok ? "true" : "false",
            res.crashed ? "true" : "false",
            res.sig,
            res.passed,
            res.total,
            res.ns_per_call
        );
        if (ret_out && res.ok && !res.crashed) {
            printf(",\"outputs\":[");
            for (int i = 0; i < res.total; i++) {
                printf("%s[%" PRIu64 ",%" PRIu64 "]", (i > 0 ? "," : ""), res.out_lo[i], res.out_hi[i]);
            }
            printf("]");
        }
        printf("}\n");
        fflush(stdout);
    }
    return 0;
}
