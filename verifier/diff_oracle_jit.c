/*
 * Native Apple Silicon ARM64 Full-State Differential Oracle (`verifier/diff_oracle_jit.c`).
 *
 * Executes arbitrary straight-line or subroutine ARM64 instruction sequences natively
 * inside a `MAP_JIT` page and captures the FULL post-execution architectural state:
 *   - GPRs `x0..x15`
 *   - 128-bit NEON registers `v0..v7`
 *   - Direct hardware PSTATE flags `NZCV` via `msr nzcv` (before) / `mrs nzcv` (after)
 *   - Stack pointer delta (`sp_after - sp_before`)
 *   - Scratch memory window (`up to 512 bytes`, supporting disjoint, overlapping, and aliased pointers)
 *
 * Crash isolation uses `sigsetjmp` + `sigaction` (`SIGILL`, `SIGSEGV`, `SIGBUS`, `SIGFPE`,
 * `SIGTRAP`, `SIGALRM`) for microsecond-scale fuzzing throughput (~100k+ checks in seconds).
 *
 * Line-oriented protocol on stdin -> stdout (one JSON object per line):
 *   Request (tab-separated fields for zero-overhead parsing):
 *     EXEC <code_hex> <has_ret:0|1> <mem_len:0..512> <mem_hex_or_-> <nzcv_in:0..15> <ptr_mask_hex> <x0..x15 hex> <v0_lo v0_hi ... v7_lo v7_hi hex>
 *   Where for any bit `i` set in `ptr_mask_hex` (bits 0..15), `x[i]` is treated as a signed byte offset
 *   added to `buf_base` (whose concrete 64-bit address is returned as `buf_addr`).
 *   Reply (JSON line):
 *     {"ok":true,"crashed":false,"sig":0,"buf_addr":...,"nzcv":...,"sp_delta":...,"x":[...],"v":[...],"mem":"..."}
 */

#include <errno.h>
#include <inttypes.h>
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <setjmp.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define MAX_CODE_BYTES 4096
#define MAX_MEM_BYTES 512
#define ARM64_RET_WORD 0xD65F03C0U

typedef struct __attribute__((aligned(16))) {
    uint64_t x[16];     /* offset 0   (128B) */
    uint64_t v[16];     /* offset 128 (128B: 8 x 128-bit lo/hi) */
    uint32_t nzcv_in;   /* offset 256 */
    uint32_t nzcv_out;  /* offset 260 */
    int64_t  sp_delta;  /* offset 264 */
    uint64_t pad;       /* offset 272 */
} CpuState;

_Static_assert(__builtin_offsetof(CpuState, x) == 0, "x offset");
_Static_assert(__builtin_offsetof(CpuState, v) == 128, "v offset");
_Static_assert(__builtin_offsetof(CpuState, nzcv_in) == 256, "nzcv_in offset");
_Static_assert(__builtin_offsetof(CpuState, nzcv_out) == 260, "nzcv_out offset");
_Static_assert(__builtin_offsetof(CpuState, sp_delta) == 264, "sp_delta offset");

extern void arm64_run_jit_trampoline(CpuState *st, void *jit_fn);

/*
 * Assembler-verified ARM64 trampoline:
 *   - Saves callee-saved GPRs x19..x22, x29, x30 and preserves SP in x21.
 *   - Loads v0..v7, hardware NZCV (`msr nzcv`), and x0..x15 from `st`.
 *   - Calls `jit_fn` via `blr x20`.
 *   - Immediately reads hardware NZCV (`mrs nzcv`) and SP delta before restoring.
 *   - Stores post-state x0..x15 and v0..v7 back to `st`.
 */
__asm__(
    ".text\n"
    ".p2align 4\n"
    ".globl _arm64_run_jit_trampoline\n"
    "_arm64_run_jit_trampoline:\n"
    "  stp x29, x30, [sp, #-48]!\n"
    "  stp x19, x20, [sp, #16]\n"
    "  stp x21, x22, [sp, #32]\n"
    "  mov x19, x0\n"
    "  mov x20, x1\n"
    "  mov x21, sp\n"
    "  ldp q0, q1, [x19, #128]\n"
    "  ldp q2, q3, [x19, #160]\n"
    "  ldp q4, q5, [x19, #192]\n"
    "  ldp q6, q7, [x19, #224]\n"
    "  ldr w16, [x19, #256]\n"
    "  lsl x16, x16, #28\n"
    "  msr nzcv, x16\n"
    "  ldp x0,  x1,  [x19, #0]\n"
    "  ldp x2,  x3,  [x19, #16]\n"
    "  ldp x4,  x5,  [x19, #32]\n"
    "  ldp x6,  x7,  [x19, #48]\n"
    "  ldp x8,  x9,  [x19, #64]\n"
    "  ldp x10, x11, [x19, #80]\n"
    "  ldp x12, x13, [x19, #96]\n"
    "  ldp x14, x15, [x19, #112]\n"
    "  blr x20\n"
    "  mrs x16, nzcv\n"
    "  lsr x16, x16, #28\n"
    "  str w16, [x19, #260]\n"
    "  mov x17, sp\n"
    "  sub x17, x17, x21\n"
    "  str x17, [x19, #264]\n"
    "  mov sp, x21\n"
    "  stp x0,  x1,  [x19, #0]\n"
    "  stp x2,  x3,  [x19, #16]\n"
    "  stp x4,  x5,  [x19, #32]\n"
    "  stp x6,  x7,  [x19, #48]\n"
    "  stp x8,  x9,  [x19, #64]\n"
    "  stp x10, x11, [x19, #80]\n"
    "  stp x12, x13, [x19, #96]\n"
    "  stp x14, x15, [x19, #112]\n"
    "  stp q0, q1, [x19, #128]\n"
    "  stp q2, q3, [x19, #160]\n"
    "  stp q4, q5, [x19, #192]\n"
    "  stp q6, q7, [x19, #224]\n"
    "  ldp x21, x22, [sp, #32]\n"
    "  ldp x19, x20, [sp, #16]\n"
    "  ldp x29, x30, [sp], #48\n"
    "  ret\n"
);

static sigjmp_buf g_jmp;
static volatile sig_atomic_t g_in_jit = 0;
static volatile sig_atomic_t g_last_sig = 0;

static void crash_handler(int sig) {
    if (g_in_jit) {
        g_in_jit = 0;
        g_last_sig = sig;
        siglongjmp(g_jmp, sig);
    }
    _exit(128 + sig);
}

static void install_signal_handlers(void) {
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = crash_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_NODEFER;
    int sigs[] = {SIGILL, SIGSEGV, SIGBUS, SIGFPE, SIGTRAP, SIGALRM};
    for (size_t i = 0; i < sizeof(sigs) / sizeof(sigs[0]); i++) {
        sigaction(sigs[i], &sa, NULL);
    }
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int parse_hex_bytes(const char *s, uint8_t *out, size_t max_len) {
    if (strcmp(s, "-") == 0) return 0;
    size_t len = strlen(s);
    if ((len & 1) != 0 || (len / 2) > max_len) return -1;
    for (size_t i = 0; i < len / 2; i++) {
        int hi = hex_nibble(s[2 * i]);
        int lo = hex_nibble(s[2 * i + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (uint8_t)((hi << 4) | lo);
    }
    return (int)(len / 2);
}

static void emit_hex_bytes(const uint8_t *buf, size_t n, FILE *fp) {
    static const char HEX[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        fputc(HEX[(buf[i] >> 4) & 0xF], fp);
        fputc(HEX[buf[i] & 0xF], fp);
    }
}

int main(void) {
    install_signal_handlers();

    size_t page_sz = (size_t)sysconf(_SC_PAGESIZE);
    void *jit_mem = mmap(
        NULL,
        page_sz,
        PROT_READ | PROT_WRITE | PROT_EXEC,
        MAP_PRIVATE | MAP_ANON | MAP_JIT,
        -1,
        0
    );
    if (jit_mem == MAP_FAILED) {
        fprintf(stderr, "diff_oracle_jit: MAP_JIT mmap failed: %s\n", strerror(errno));
        return 2;
    }

    /* 3-page guarded scratch region: [PROT_NONE][RW][PROT_NONE] */
    uint8_t *guard_region = (uint8_t *)mmap(
        NULL,
        3 * page_sz,
        PROT_NONE,
        MAP_PRIVATE | MAP_ANON,
        -1,
        0
    );
    if (guard_region == MAP_FAILED) {
        fprintf(stderr, "diff_oracle_jit: guard mmap failed: %s\n", strerror(errno));
        return 2;
    }
    uint8_t *rw_page = guard_region + page_sz;
    if (mprotect(rw_page, page_sz, PROT_READ | PROT_WRITE) != 0) {
        fprintf(stderr, "diff_oracle_jit: mprotect RW failed: %s\n", strerror(errno));
        return 2;
    }
    /* Place active 512-byte buffer inside RW page with guard space on both sides */
    uint8_t *buf_base = rw_page + 4096;

    static char line[32768];
    uint8_t code_buf[MAX_CODE_BYTES + 4];
    uint8_t mem_in[MAX_MEM_BYTES];

    while (fgets(line, sizeof(line), stdin) != NULL) {
        size_t slen = strlen(line);
        while (slen > 0 && (line[slen - 1] == '\n' || line[slen - 1] == '\r')) {
            line[--slen] = '\0';
        }
        if (slen == 0) continue;
        if (strcmp(line, "QUIT") == 0) break;

        /* Parse whitespace-delimited fields */
        char *toks[64];
        int ntok = 0;
        char *saveptr = NULL;
        for (char *p = strtok_r(line, " \t", &saveptr); p != NULL && ntok < 64; p = strtok_r(NULL, " \t", &saveptr)) {
            toks[ntok++] = p;
        }
        /* EXEC code_hex has_ret mem_len mem_hex nzcv_in ptr_mask x0..x15 (16) v0_lo..v7_hi (16) = 39 tokens */
        if (ntok != 39 || strcmp(toks[0], "EXEC") != 0) {
            printf("{\"ok\":false,\"error\":\"bad_request_tokens\",\"ntok\":%d}\n", ntok);
            fflush(stdout);
            continue;
        }

        int code_len = parse_hex_bytes(toks[1], code_buf, MAX_CODE_BYTES);
        int has_ret = atoi(toks[2]);
        int mem_len = atoi(toks[3]);
        if (code_len <= 0 || (code_len % 4) != 0 || mem_len < 0 || mem_len > MAX_MEM_BYTES) {
            printf("{\"ok\":false,\"error\":\"bad_lengths\"}\n");
            fflush(stdout);
            continue;
        }
        int parsed_mem = parse_hex_bytes(toks[4], mem_in, MAX_MEM_BYTES);
        if (parsed_mem < 0 || (mem_len > 0 && parsed_mem != mem_len)) {
            printf("{\"ok\":false,\"error\":\"bad_mem_hex\"}\n");
            fflush(stdout);
            continue;
        }

        uint32_t nzcv_in = (uint32_t)strtoul(toks[5], NULL, 0) & 0xFU;
        uint32_t ptr_mask = (uint32_t)strtoul(toks[6], NULL, 16) & 0xFFFFU;

        CpuState st;
        memset(&st, 0, sizeof(st));
        st.nzcv_in = nzcv_in;
        for (int i = 0; i < 16; i++) {
            uint64_t val = strtoull(toks[7 + i], NULL, 16);
            if ((ptr_mask >> i) & 1U) {
                /* Signed offset relative to buf_base */
                st.x[i] = (uint64_t)((uintptr_t)buf_base + (intptr_t)(int64_t)val);
            } else {
                st.x[i] = val;
            }
        }
        for (int i = 0; i < 16; i++) {
            st.v[i] = strtoull(toks[23 + i], NULL, 16);
        }

        /* Initialize scratch memory window */
        if (mem_len > 0) {
            memcpy(buf_base, mem_in, (size_t)mem_len);
        }

        /* Append ARM64 RET if snippet is straight-line without trailing ret */
        size_t total_code = (size_t)code_len;
        if (!has_ret) {
            uint32_t ret_w = ARM64_RET_WORD;
            memcpy(code_buf + total_code, &ret_w, 4);
            total_code += 4;
        }

        pthread_jit_write_protect_np(0);
        memcpy(jit_mem, code_buf, total_code);
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(jit_mem, total_code);

        g_last_sig = 0;
        int caught_sig = sigsetjmp(g_jmp, 1);
        if (caught_sig == 0) {
            g_in_jit = 1;
            alarm(1);
            arm64_run_jit_trampoline(&st, jit_mem);
            alarm(0);
            g_in_jit = 0;
        } else {
            alarm(0);
            g_in_jit = 0;
        }

        if (caught_sig != 0) {
            printf("{\"ok\":true,\"crashed\":true,\"sig\":%d,\"buf_addr\":%" PRIu64 "}\n",
                   caught_sig, (uint64_t)(uintptr_t)buf_base);
            fflush(stdout);
            continue;
        }

        printf("{\"ok\":true,\"crashed\":false,\"sig\":0,\"buf_addr\":%" PRIu64
               ",\"nzcv\":%u,\"sp_delta\":%" PRId64 ",\"x\":[",
               (uint64_t)(uintptr_t)buf_base, st.nzcv_out & 0xFU, st.sp_delta);
        for (int i = 0; i < 16; i++) {
            printf("%s\"%016" PRIx64 "\"", (i ? "," : ""), st.x[i]);
        }
        printf("],\"v\":[");
        for (int i = 0; i < 16; i++) {
            printf("%s\"%016" PRIx64 "\"", (i ? "," : ""), st.v[i]);
        }
        printf("],\"mem\":\"");
        if (mem_len > 0) {
            emit_hex_bytes(buf_base, (size_t)mem_len, stdout);
        }
        printf("\"}\n");
        fflush(stdout);
    }

    return 0;
}
