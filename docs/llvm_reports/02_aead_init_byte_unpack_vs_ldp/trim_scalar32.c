#include <stdint.h>

/* Portable little-endian load/store idiom used across Monocypher (crypto_aead_init_djb /
 * crypto_eddsa_trim_scalar). Apple Clang -O2 fails to fold byte loads/stores into 64/128-bit
 * `ldp`/`stp`, emitting 280B-336B of scalar byte instructions instead of 28B-36B (5.9x-7.2x slower).
 */
static inline uint32_t load32_le(const uint8_t s[4]) {
    return ((uint32_t)s[0] <<  0)
         | ((uint32_t)s[1] <<  8)
         | ((uint32_t)s[2] << 16)
         | ((uint32_t)s[3] << 24);
}

static inline void store32_le(uint8_t out[4], uint32_t in) {
    out[0] = (uint8_t)(in & 0xffU);
    out[1] = (uint8_t)((in >>  8) & 0xffU);
    out[2] = (uint8_t)((in >> 16) & 0xffU);
    out[3] = (uint8_t)((in >> 24) & 0xffU);
}

void trim_scalar32(uint8_t out[32], const uint8_t in[32]) {
    uint32_t w[8];
    for (int i = 0; i < 8; i++) w[i] = load32_le(in + 4 * i);
    w[0] &= 0xfffffff8U;
    w[7] &= 0x7fffffffU;
    w[7] |= 0x40000000U;
    for (int i = 0; i < 8; i++) store32_le(out + 4 * i, w[i]);
}
