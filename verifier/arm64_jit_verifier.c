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
#define MAX_VECTORS 128

typedef uint64_t (*fn_u64_t)(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
typedef double (*fn_f64_t)(double, double, double, double);

typedef struct {
    int ok;
    int crashed;
    int sig;
    int passed;
    int total;
    double ns_per_call;
    uint64_t outputs[MAX_VECTORS];
} RunResult;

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
        if (*p == '0' && (*(p + 1) == 'x' || *(p + 1) == 'X')) {
            p++;
            continue;
        }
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

static int run_isolated_u64(
    const uint8_t *code,
    size_t code_len,
    const uint64_t (*inputs)[6],
    const uint64_t *expected,
    int has_expected,
    int num_vectors,
    int bench_iters,
    RunResult *res
) {
    memset(res, 0, sizeof(*res));
    res->total = num_vectors;

    if (code_len == 0 || (code_len % 4) != 0 || code_len > MAX_CODE_BYTES) {
        return 0;
    }

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        return -1;
    }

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
        void *mem = mmap(
            NULL,
            page_sz,
            PROT_READ | PROT_WRITE | PROT_EXEC,
            MAP_PRIVATE | MAP_ANON | MAP_JIT,
            -1,
            0
        );
        if (mem == MAP_FAILED) {
            _exit(120);
        }

        pthread_jit_write_protect_np(0);
        memcpy(mem, code, code_len);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(mem, code_len);

        fn_u64_t fn = (fn_u64_t)mem;
        RunResult child_res;
        memset(&child_res, 0, sizeof(child_res));
        child_res.total = num_vectors;
        child_res.ok = 1;

        int passed = 0;
        for (int i = 0; i < num_vectors; i++) {
            uint64_t out = fn(
                inputs[i][0], inputs[i][1], inputs[i][2],
                inputs[i][3], inputs[i][4], inputs[i][5]
            );
            child_res.outputs[i] = out;
            if (has_expected) {
                if (out == expected[i]) passed++;
            } else {
                passed++;
            }
        }
        child_res.passed = passed;

        if (bench_iters > 0 && passed == num_vectors && num_vectors > 0) {
            // Warmup
            volatile uint64_t sink = 0;
            for (int w = 0; w < 64; w++) {
                int idx = w % num_vectors;
                sink ^= fn(
                    inputs[idx][0], inputs[idx][1], inputs[idx][2],
                    inputs[idx][3], inputs[idx][4], inputs[idx][5]
                );
            }
            uint64_t t0 = mach_absolute_time();
            for (int b = 0; b < bench_iters; b++) {
                int idx = b % num_vectors;
                sink ^= fn(
                    inputs[idx][0], inputs[idx][1], inputs[idx][2],
                    inputs[idx][3], inputs[idx][4], inputs[idx][5]
                );
            }
            uint64_t t1 = mach_absolute_time();
            (void)sink;
            child_res.ns_per_call = mach_ticks_to_ns(t1 - t0) / (double)bench_iters;
        }

        ssize_t wr = write(pipefd[1], &child_res, sizeof(child_res));
        (void)wr;
        close(pipefd[1]);
        munmap(mem, page_sz);
        _exit(0);
    }

    close(pipefd[1]);
    ssize_t rd = 0;
    uint8_t *buf = (uint8_t *)res;
    while (rd < (ssize_t)sizeof(*res)) {
        ssize_t n = read(pipefd[0], buf + rd, sizeof(*res) - (size_t)rd);
        if (n <= 0) break;
        rd += n;
    }
    close(pipefd[0]);

    int status = 0;
    waitpid(pid, &status, 0);

    if (WIFSIGNALED(status)) {
        res->ok = 0;
        res->crashed = 1;
        res->sig = WTERMSIG(status);
        res->passed = 0;
        res->ns_per_call = 0.0;
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || rd != (ssize_t)sizeof(*res)) {
        res->ok = 0;
        res->crashed = 1;
        res->sig = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        res->passed = 0;
        res->ns_per_call = 0.0;
    }
    return 0;
}

typedef struct {
    int ok;
    int crashed;
    int sig;
    int rounds;
    double mean_a_ns;
    double mean_b_ns;
    double welch_t;
} DudectResult;

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static int run_isolated_dudect(
    const uint8_t *code,
    size_t code_len,
    int rounds,
    int batch_iters,
    DudectResult *res
) {
    memset(res, 0, sizeof(*res));
    if (rounds > 2048) rounds = 2048;
    res->rounds = rounds;
    if (code_len == 0 || (code_len % 4) != 0 || code_len > MAX_CODE_BYTES || rounds < 10 || batch_iters < 1) {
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
        alarm(2);

        size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
        void *mem = mmap(
            NULL, page_sz, PROT_READ | PROT_WRITE | PROT_EXEC,
            MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0
        );
        if (mem == MAP_FAILED) _exit(120);

        pthread_jit_write_protect_np(0);
        memcpy(mem, code, code_len);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(mem, code_len);

        fn_u64_t fn = (fn_u64_t)mem;
        volatile uint64_t sink = 0;
        uint64_t rng = 0x20261130deadbeefULL;

        // Warmup both classes
        for (int w = 0; w < 64; w++) {
            sink ^= fn(0, 0, 0, 0, 0, 0);
            sink ^= fn(splitmix64(&rng), splitmix64(&rng), splitmix64(&rng),
                       splitmix64(&rng), splitmix64(&rng), splitmix64(&rng));
        }

        // Pre-generate identically-shaped Class A (fixed) & Class B (random 64-bit) pools
        // so both classes execute the exact same memory-load & loop instructions (zero harness bias!).
        uint64_t fixed_pool[64][6];
        uint64_t rand_pool[64][6];
        for (int i = 0; i < 64; i++) {
            for (int j = 0; j < 6; j++) {
                fixed_pool[i][j] = 0ULL;
                rand_pool[i][j] = splitmix64(&rng);
            }
        }

        double samples_a[2048];
        double samples_b[2048];
        int na = 0, nb = 0;

        for (int r = 0; r < rounds; r++) {
            int cls = (int)(splitmix64(&rng) & 1ULL);
            const uint64_t (*pool)[6] = (cls == 0) ? fixed_pool : rand_pool;
            uint64_t t0 = mach_absolute_time();
            for (int b = 0; b < batch_iters; b++) {
                int idx = (r + b) & 63;
                sink ^= fn(
                    pool[idx][0], pool[idx][1], pool[idx][2],
                    pool[idx][3], pool[idx][4], pool[idx][5]
                );
            }
            uint64_t t1 = mach_absolute_time();
            double ns = mach_ticks_to_ns(t1 - t0) / (double)batch_iters;
            if (cls == 0 && na < 2048) {
                samples_a[na++] = ns;
            } else if (cls == 1 && nb < 2048) {
                samples_b[nb++] = ns;
            }
        }
        (void)sink;

        // Classic dudect 90th-percentile cropping to suppress macOS scheduler/IRQ outliers
        qsort(samples_a, (size_t)na, sizeof(double), cmp_double);
        qsort(samples_b, (size_t)nb, sizeof(double), cmp_double);
        int ca = (na * 9) / 10;
        int cb = (nb * 9) / 10;
        if (ca < 2) ca = na;
        if (cb < 2) cb = nb;

        double mean_a = 0.0, mean_b = 0.0;
        for (int i = 0; i < ca; i++) mean_a += samples_a[i];
        for (int i = 0; i < cb; i++) mean_b += samples_b[i];
        mean_a = (ca > 0) ? (mean_a / (double)ca) : 0.0;
        mean_b = (cb > 0) ? (mean_b / (double)cb) : 0.0;

        double var_a = 0.0, var_b = 0.0;
        for (int i = 0; i < ca; i++) {
            double d = samples_a[i] - mean_a;
            var_a += d * d;
        }
        for (int i = 0; i < cb; i++) {
            double d = samples_b[i] - mean_b;
            var_b += d * d;
        }
        var_a = (ca > 1) ? (var_a / (double)(ca - 1)) : 0.0;
        var_b = (cb > 1) ? (var_b / (double)(cb - 1)) : 0.0;

        DudectResult child_res;
        memset(&child_res, 0, sizeof(child_res));
        child_res.ok = 1;
        child_res.rounds = rounds;
        child_res.mean_a_ns = mean_a;
        child_res.mean_b_ns = mean_b;
        double denom = sqrt((ca > 0 ? var_a / (double)ca : 0.0) + (cb > 0 ? var_b / (double)cb : 0.0));
        child_res.welch_t = (denom > 1e-12) ? ((mean_a - mean_b) / denom) : 0.0;

        ssize_t wr = write(pipefd[1], &child_res, sizeof(child_res));
        (void)wr;
        close(pipefd[1]);
        munmap(mem, page_sz);
        _exit(0);
    }

    close(pipefd[1]);
    ssize_t rd = 0;
    uint8_t *buf = (uint8_t *)res;
    while (rd < (ssize_t)sizeof(*res)) {
        ssize_t n = read(pipefd[0], buf + rd, sizeof(*res) - (size_t)rd);
        if (n <= 0) break;
        rd += n;
    }
    close(pipefd[0]);

    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFSIGNALED(status)) {
        res->ok = 0;
        res->crashed = 1;
        res->sig = WTERMSIG(status);
    } else if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || rd != (ssize_t)sizeof(*res)) {
        res->ok = 0;
        res->crashed = 1;
        res->sig = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    }
    return 0;
}

static void print_result_json(const RunResult *r, int print_outputs) {
    printf(
        "{\"ok\":%s,\"crashed\":%s,\"signal\":%d,\"passed\":%d,\"total\":%d,\"ns_per_call\":%.4f",
        r->ok ? "true" : "false",
        r->crashed ? "true" : "false",
        r->sig,
        r->passed,
        r->total,
        r->ns_per_call
    );
    if (print_outputs && r->ok) {
        printf(",\"outputs\":[");
        for (int i = 0; i < r->total; i++) {
            if (i > 0) putchar(',');
            printf("\"%" PRIu64 "\"", r->outputs[i]);
        }
        printf("]");
    }
    printf("}\n");
    fflush(stdout);
}

/*
 * Line-oriented protocol on stdin (one job per line):
 *   EVAL <bench_iters> <has_expected:0|1> <print_outputs:0|1> <num_vectors> <code_hex_no_spaces>
 *   followed by <num_vectors> lines of:
 *     <x0> <x1> <x2> <x3> <x4> <x5> [expected_out]
 *   (decimal uint64 values)
 * Responds with one JSON object line per EVAL.
 */
int main(int argc, char **argv) {
    (void)argc;
    (void)argv;

    char line[16384];
    uint8_t code[MAX_CODE_BYTES];
    uint64_t inputs[MAX_VECTORS][6];
    uint64_t expected[MAX_VECTORS];

    while (fgets(line, sizeof(line), stdin) != NULL) {
        if (strncmp(line, "QUIT", 4) == 0) break;
        if (strncmp(line, "DUDECT ", 7) == 0) {
            int rounds = 0, batch_iters = 0;
            char hex_buf[MAX_CODE_BYTES * 2 + 16];
            if (sscanf(line + 7, "%d %d %8200s", &rounds, &batch_iters, hex_buf) != 3) {
                printf("{\"ok\":false,\"crashed\":false,\"signal\":0,\"welch_t\":0.0,\"error\":\"bad_dudect_header\"}\n");
                fflush(stdout);
                continue;
            }
            int code_len = parse_hex(hex_buf, code, sizeof(code));
            DudectResult dres;
            memset(&dres, 0, sizeof(dres));
            if (code_len > 0 && (code_len % 4) == 0) {
                run_isolated_dudect(code, (size_t)code_len, rounds, batch_iters, &dres);
            }
            printf(
                "{\"ok\":%s,\"crashed\":%s,\"signal\":%d,\"rounds\":%d,\"mean_a_ns\":%.4f,\"mean_b_ns\":%.4f,\"welch_t\":%.4f}\n",
                dres.ok ? "true" : "false",
                dres.crashed ? "true" : "false",
                dres.sig,
                dres.rounds,
                dres.mean_a_ns,
                dres.mean_b_ns,
                dres.welch_t
            );
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "EVAL ", 5) != 0) continue;

        int bench_iters = 0, has_expected = 0, print_outputs = 0, num_vectors = 0;
        char hex_buf[MAX_CODE_BYTES * 2 + 16];
        if (sscanf(line + 5, "%d %d %d %d %8200s",
                   &bench_iters, &has_expected, &print_outputs, &num_vectors, hex_buf) != 5) {
            printf("{\"ok\":false,\"crashed\":false,\"signal\":0,\"passed\":0,\"total\":0,\"ns_per_call\":0.0,\"error\":\"bad_header\"}\n");
            fflush(stdout);
            continue;
        }
        if (num_vectors < 0 || num_vectors > MAX_VECTORS) {
            printf("{\"ok\":false,\"crashed\":false,\"signal\":0,\"passed\":0,\"total\":0,\"ns_per_call\":0.0,\"error\":\"bad_num_vectors\"}\n");
            fflush(stdout);
            continue;
        }

        for (int i = 0; i < num_vectors; i++) {
            if (fgets(line, sizeof(line), stdin) == NULL) {
                return 0;
            }
            if (has_expected) {
                sscanf(line, "%" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64,
                       &inputs[i][0], &inputs[i][1], &inputs[i][2],
                       &inputs[i][3], &inputs[i][4], &inputs[i][5],
                       &expected[i]);
            } else {
                sscanf(line, "%" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64 " %" SCNu64,
                       &inputs[i][0], &inputs[i][1], &inputs[i][2],
                       &inputs[i][3], &inputs[i][4], &inputs[i][5]);
                expected[i] = 0;
            }
        }

        int code_len = parse_hex(hex_buf, code, sizeof(code));
        RunResult res;
        if (code_len <= 0 || (code_len % 4) != 0) {
            memset(&res, 0, sizeof(res));
            res.total = num_vectors;
            print_result_json(&res, 0);
            continue;
        }

        run_isolated_u64(code, (size_t)code_len, inputs, expected, has_expected, num_vectors, bench_iters, &res);
        print_result_json(&res, print_outputs);
    }
    return 0;
}
