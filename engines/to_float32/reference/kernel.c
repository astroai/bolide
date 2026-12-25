/* The reference for to_float32: the formula of docs/contract.md, one pixel and one operation at a time. */
#include <math.h>

#include "bolide.h"

int32_t to_float32(const int32_t *in, int64_t n, const rl_scaling *how, float *out) {
    for (int64_t i = 0; i < n; i++) {
        if (how->flags & RL_HAS_BLANK && in[i] == how->blank) {
            out[i] = NAN;
        } else if (how->flags & RL_EXACT_ZERO && in[i] == RL_ZERO_CODE) {
            out[i] = 0;
        } else {
            double value = in[i];
            if (how->dither) {
                value = value - how->dither[i];
                value = value + 0.5;
            }
            value = value * how->scale;
            value = value + how->zero;
            out[i] = (float)value;
        }
    }
    return 0;
}
