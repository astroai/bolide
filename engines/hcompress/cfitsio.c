// CFITSIO's own decoder behind the interface of hcompress.h. bench.py compiles it together with fits_hdecompress.c.
#include "hcompress.h"
#include <stdlib.h>
#include <string.h>

int fits_hdecompress(unsigned char *in, long len, int smooth, int *a, int n, int *ny, int *nx, int *scale, int *status);
int fits_hdecompress64(unsigned char *in, long len, int smooth, long long *a, int n, int *ny, int *nx, int *scale,
                       int *status);

void ffpmsg(const char *message) {
    (void)message;
}

int32_t hcompress_boxes(const rl_box *boxes, int64_t n_boxes, int32_t flags, uint32_t *to) {
    int32_t bad = 0;
    for (int64_t i = 0; i < n_boxes; i++) {
        const rl_box *b = &boxes[i];
        const int n = b->rows * b->cols, smooth = flags & RL_SMOOTH;
        int ny, nx, scale, status = 0;
        int *a = malloc((size_t)n * (flags & RL_WIDE ? sizeof(long long) : sizeof(int))); // int32 at the end
        if (flags & RL_WIDE)
            fits_hdecompress64((unsigned char *)b->src, b->len, smooth, (long long *)a, n, &ny, &nx, &scale, &status);
        else
            fits_hdecompress((unsigned char *)b->src, b->len, smooth, a, n, &ny, &nx, &scale, &status);
        for (int y = 0; y < b->height; y++)
            memcpy(b->out + y * b->pitch, a + (int64_t)(b->y + y) * b->cols + b->x, (size_t)b->width * 4);
        free(a);
        to[i] = status ? 0 : b->len * 8;
        bad |= status != 0;
    }
    return -bad;
}
