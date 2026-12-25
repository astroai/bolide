/* bolide as a C library: open a FITS image, compressed or not, read cutouts, and choose the kernels.
 *
 * Every function that returns an int32_t returns one of the codes below, and rl_error() describes the last failure in
 * the calling thread. Any number of threads may use an image at the same time, until one of them closes it.
 */
#ifndef BOLIDE_CORE_H
#define BOLIDE_CORE_H

#include "bolide.h"

#ifdef __cplusplus
extern "C" {
#endif

#define RL_OK 0
#define RL_ARGUMENT 1 /* the request makes no sense */
#define RL_FILE 2     /* a file cannot be read or written, is damaged, or needs something that is not supported */
#define RL_INTERNAL 3 /* a bug in bolide */

typedef struct rl_image rl_image;

/* The text of the last failure in this thread. It is valid until the next failure. */
const char *rl_error(void);

/* Open an image. This reads the header and the table, and everything else is read when it is first needed. The files
 * must not change while the image is open. Many changes would go unnoticed and give wrong pixels, and when a file is
 * cut off, the system can end the process, because bolide maps files into memory.
 *
 * hdu       counted from 0, or -1 for the one that the index is about, or for the first image with two axes. More axes
 *           are no problem when their length is 1
 * index     an index that rl_save_index wrote, or NULL. Then a tile is decoded from its start when it is needed, and
 *           after the second time the index knows it.
 * cell_px   pixels per cell, a multiple of the block size, or 0 for an automatic choice. A saved index has its own.
 * keep      0 to read from the file always. Otherwise the compressed image is read once and kept in memory, as soon as
 *           the requests have cost about as much as that. When the page cache has the file, it is mapped instead.
 * readers   the number of reads at the same time, for every thread of a request, or 0 to let the time of the last reads
 *           decide: 1 when the page cache has the file, 8 on a disk, and 64 on shared storage
 * gap       ranges of the file that are closer than this many bytes are read as one, or -1 for 4 KB, 32 KB or 256 KB
 */
int32_t rl_open(const char *path, int64_t hdu, const char *index, int64_t cell_px, int32_t keep, int32_t readers,
                int64_t gap, rl_image **image);
void rl_close(rl_image *image);

/* Complete the index at once, on so many threads. rl_save_index does this too, before it writes. If the caller did not
 * choose cell_px, the file gets larger cells where that is needed to stay below a tenth of the image.
 */
int32_t rl_build_index(const rl_image *image, int32_t threads);
int32_t rl_save_index(const rl_image *image, const char *path);

typedef struct {
    int64_t hdu;
    int64_t height, width;
    int64_t tile_height, tile_width; /* tiles at the far edges can be smaller */
    int64_t tiles;
    int64_t cell_px;
    int32_t bytepix, block;
} rl_layout;

void rl_describe(const rl_image *image, rl_layout *layout);

/* Read n cutouts of height x width pixels into out[n][height][width]. corners holds the lowest pixel of each one as a
 * pair (y, x), counted from 0. Every cutout must lie inside the image. After a failure, `out` can hold anything.
 */
int32_t rl_cutouts(const rl_image *image, const int64_t *corners, int64_t n, int64_t height, int64_t width,
                   int32_t threads, float *out);

typedef struct {
    int64_t bytes;    /* compressed bytes that are read */
    int64_t requests; /* ranges of the file in which they are */
    int64_t cells;    /* a tile that holds floats counts as one cell */
    int64_t pixels;   /* pixels in these cells, wanted or not */
} rl_cost;

/* What a request takes when the index is complete and the image is not in memory. To find out, tiles that the
 * index does not know yet are added to it. */
int32_t rl_explain(const rl_image *image, const int64_t *corners, int64_t n, int64_t height, int64_t width,
                   rl_cost *cost);

/* What the built-in kernels for this processor are made for: "avx512", "avx2", "neon" or "scalar". */
const char *rl_built_in_kernels(void);

/* Use other kernels, or the built-in ones again with NULL. They must stay loaded as long as the image is open. */
int32_t rl_use_rice_cells(rl_image *image, rl_rice_cells kernel);
int32_t rl_use_to_float32(rl_image *image, rl_to_float32 kernel);
int32_t rl_use_hcompress_boxes(rl_image *image, rl_hcompress_boxes kernel);

/* The built-in kernels that run on every processor. */
int32_t rl_rice_cells_scalar(const rl_cell *cells, int64_t n_cells, int32_t bytepix, int32_t block, int32_t n_px,
                             int32_t *out, rl_state *to);
int32_t rl_to_float32_scalar(const int32_t *in, int64_t n, const rl_scaling *how, float *out);

/* One compressed tile. Cell i starts in states[i] and ends in states[i + 1]. A tile that the index does
 * not know yet is added to it. */
typedef struct {
    int64_t pixels;
    int64_t bytes;
    int64_t cells;          /* 0 for a tile that is not compressed with RICE_1. It has no states either */
    const rl_state *states; /* cells + 1 of them, valid until the image is closed */
} rl_tile;

int32_t rl_describe_tile(const rl_image *image, int64_t tile, rl_tile *description);
int32_t rl_read_tile(const rl_image *image, int64_t tile, uint8_t *stream);

#ifdef __cplusplus
}
#endif
#endif
