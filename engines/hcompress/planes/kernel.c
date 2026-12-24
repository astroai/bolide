// hcompress_boxes, the fast version. This file picks the decoder that suits the processor. All of them come from
// decode.h, which explains how they work.
#define BOXES hcompress_boxes_any
#include "decode.h"

uint32_t hcompress_codes[4096];

__attribute__((constructor)) static void fill_codes(void) {
    static const uint8_t bits[16] = {6, 3, 3, 4, 3, 4, 5, 5, 3, 5, 4, 5, 4, 5, 6, 4};
    static const uint8_t code[16] = {0x3e, 0, 1, 8, 2, 9, 0x1a, 0x1b, 3, 0x1c, 0xa, 0x1d, 0xb, 0x1e, 0x3f, 0xc};
    for (uint32_t i = 0; i < 4096; i++) {
        uint32_t found = 0;
        int n = 0, used = 0;
        for (int v = 0; v < 16 && n < 4; v++)
            if (used + bits[v] <= 12 && (i >> (12 - used - bits[v]) & ((1u << bits[v]) - 1)) == code[v]) {
                found |= (uint32_t)v << (16 + 4 * n++);
                used += bits[v];
                v = -1; // on to the next code
            }
        hcompress_codes[i] = found | (uint32_t)n << 8 | (uint32_t)used;
    }
}

int32_t hcompress_boxes_avx2(const rl_box *boxes, int64_t n_boxes, int32_t flags, uint32_t *to);
int32_t hcompress_boxes_avx512(const rl_box *boxes, int64_t n_boxes, int32_t flags, uint32_t *to);

int32_t hcompress_boxes(const rl_box *boxes, int64_t n_boxes, int32_t flags, uint32_t *to) {
#ifdef __x86_64__
    if (__builtin_cpu_supports("avx512bitalg") && __builtin_cpu_supports("avx512vbmi2") &&
        __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("gfni") && __builtin_cpu_supports("bmi2"))
        return hcompress_boxes_avx512(boxes, n_boxes, flags, to);
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2"))
        return hcompress_boxes_avx2(boxes, n_boxes, flags, to);
#endif
    return hcompress_boxes_any(boxes, n_boxes, flags, to);
}
