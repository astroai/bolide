/* bolide: the contract between the planner and the kernels, version 1.
 *
 * A kernel is one C function in a shared library. Any language that can export a C function can compete. The rules that
 * go with these types are in docs/contract.md, and the gate checks every one of them.
 */
#ifndef BOLIDE_H
#define BOLIDE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RL_CONTRACT 1
#define RL_PADDING 8 /* bytes after every stream that a kernel may read, but that must not change its answer */

/* ---- operation rice_cells: compressed bytes to stored integers -------------------------------------------------- */

/* A point between two pixels of one compressed tile, from which decoding can start. */
typedef struct {
    uint32_t bit; /* position in the tile's stream, in bits from its start */
    int32_t last; /* the pixel before this point */
} rl_state;

/* A cell is a run of pixels that can be decoded on its own. It starts where a Rice block starts. */
typedef struct {
    const uint8_t *src; /* the tile's stream, from its first byte */
    uint32_t len;       /* the length of the stream in bytes */
    rl_state from;      /* where this cell starts */
} rl_cell;

/* Decode n_cells cells of n_px pixels each. Pixel k of cell i goes to out[i * n_px + k], and to[i] receives the state
 * after the last pixel of cell i. bytepix is 1, 2 or 4, block is 16 or 32, and n_px is at least 1. Returns 0, or -1 if
 * the kernel noticed damage.
 */
typedef int32_t (*rl_rice_cells)(const rl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px,
                                 int32_t *out, rl_state *to);

/* ---- operation to_float32: stored integers to physical values --------------------------------------------------- */

#define RL_HAS_BLANK 1  /* pixels equal to `blank` are missing, and become NaN */
#define RL_EXACT_ZERO 2 /* pixels equal to RL_ZERO_CODE are exactly 0, as SUBTRACTIVE_DITHER_2 defines */
#define RL_ZERO_CODE (-2147483646)

typedef struct {
    double scale, zero;  /* value = stored * scale + zero */
    const float *dither; /* NULL, or one number per pixel: value = (stored - dither + 0.5) * scale + zero */
    int32_t blank;
    int32_t flags;
} rl_scaling;

/* Convert n stored integers. All arithmetic is in float64, one operation at a time, and each value is rounded to
 * float32 once, at the end. Multiplication and addition are never fused. Returns 0.
 */
typedef int32_t (*rl_to_float32)(const int32_t *in, int64_t n, const rl_scaling *how, float *out);

#ifdef __cplusplus
}
#endif
#endif
