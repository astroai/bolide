/* hcompress: a proposal for one more operation in the contract of bolide.h.
 *
 * Operation hcompress_boxes: rectangles of tiles compressed with HCOMPRESS_1 to stored integers. The rules are in
 * docs/hcompress.md. They follow those of rice_cells wherever they can.
 */
#ifndef RL_HCOMPRESS_H
#define RL_HCOMPRESS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RL_SMOOTH 1 /* the file asks for smoothing: its keyword ZVAL2 is not 0 */
#define RL_WIDE 2   /* coefficients have 64 bits. CFITSIO does this for every ZBITPIX except 8 and 16 */

/* Larger tiles count as damaged, so that a wrong header cannot ask for all memory. */
#define RL_TILE_PIXELS (1 << 28)
#define RL_TILE_ROWS (1 << 22)

/* A rectangle of one compressed tile. */
typedef struct {
    const uint8_t *src;    /* the tile's stream, from its first byte, followed by RL_PADDING readable bytes */
    uint32_t len;          /* the length of the stream in bytes */
    int32_t rows, cols;    /* the size of the tile in pixels, each at least 2 */
    int32_t y, x;          /* the lowest pixel of the box, counted from the first pixel of the tile */
    int32_t height, width; /* the size of the box, which lies inside the tile */
    int32_t *out;          /* where pixel (y, x) goes */
    int64_t pitch;         /* pixels between two rows of out */
} rl_box;

/* Decode n_boxes boxes. to[i] receives the position in bits just after the last sign bit of box i's stream, or 0 when
 * the kernel noticed damage. The stream is intact as far as anyone can tell when to[i], rounded up to bytes, equals
 * len. flags is a sum of RL_SMOOTH and RL_WIDE. Returns 0, or -1 if any to[i] is 0.
 */
typedef int32_t (*rl_hcompress_boxes)(const rl_box *boxes, int64_t n_boxes, int32_t flags, uint32_t *to);

#ifdef __cplusplus
}
#endif
#endif
