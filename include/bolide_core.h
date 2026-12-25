/* bolide as a C library: open a FITS image, compressed or not, read all or parts of it, and choose the kernels.
 * compat/include/fitsio.h is for everything else, such as headers, tables, and writing.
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

/* How to open an image. NULL stands for the values in brackets.
 *
 * hdu       counted from 0, or -1 for the one that the index is about, or for the first one that holds pixels of an
 *           image (-1)
 * header    the first byte of the header of this HDU, if the caller knows it, or -1. Then no other header is read (-1)
 * index     an index that rl_save_index wrote, or NULL. Then a tile is decoded from its start when it is needed, and
 *           after the second time the index knows it (NULL)
 * cell_px   pixels per cell, a multiple of the block size, or 0 for an automatic choice. A saved index has its own (0)
 * keep      0 to read from the file always. Otherwise the compressed image is read once and kept in memory, as soon as
 *           the requests have cost about as much as that. When the page cache has the file, it is mapped instead, and
 *           with 2 nothing but that happens, so that an image that stays open takes little memory (1)
 * readers   the number of reads at the same time, for every thread of a request, or 0 to let the time of the last reads
 *           decide: 1 when the page cache has the file, 8 on a disk, and 64 on shared storage (0)
 * gap       ranges of the file that are closer than this many bytes are read as one, or -1 for 4 KB, 32 KB or 256 KB
 *           (-1)
 * checked   1 if the caller asks the system before each request whether the file has changed. Otherwise rl_read asks for
 *           the size of a mapped file itself (0)
 */
typedef struct {
    int64_t hdu;
    int64_t header;
    const char *index;
    int64_t cell_px;
    int32_t keep;
    int32_t readers;
    int64_t gap;
    int32_t checked;
} rl_options;

/* Open an image. This reads the header and the table, and everything else is read when it is first needed. The files
 * must not change while the image is open. Many changes would go unnoticed and give wrong pixels, and when a file is
 * cut off, the system can end the process, because bolide maps files into memory.
 *
 * The file is given by its name, by a descriptor, or by all of its bytes. bolide has a descriptor of its own
 * afterwards, and never moves the position in the file. The bytes stay with the caller, who must not change or free
 * them before the image is closed.
 */
int32_t rl_open(const char *path, const rl_options *options, rl_image **image);
int32_t rl_open_file(int file, const rl_options *options, rl_image **image);
int32_t rl_open_memory(const void *bytes, int64_t n, const rl_options *options, rl_image **image);
void rl_close(rl_image *image);

/* The descriptor through which the image is read, to ask the system about the file, or -1 for bytes in memory. */
int rl_descriptor(const rl_image *image);
/* About how many bytes of memory the image takes: its index, buffers, and a copy of the compressed image. */
int64_t rl_memory(const rl_image *image);

/* Complete the index at once, on so many threads. rl_save_index does this too, before it writes. If the caller did not
 * choose cell_px, the file gets larger cells where that is needed to stay below a tenth of the image.
 */
int32_t rl_build_index(const rl_image *image, int32_t threads);
int32_t rl_save_index(const rl_image *image, const char *path);

/* The type of a number in memory. */
typedef enum { RL_U8 = 1, RL_I8, RL_U16, RL_I16, RL_U32, RL_I32, RL_U64, RL_I64, RL_F32, RL_F64 } rl_type;

#define RL_MOST_AXES 9

/* What the header says. An HDU without an image (NAXIS = 0) has one axis of length 0. */
typedef struct {
    int64_t hdu;
    int32_t bitpix; /* BITPIX, or ZBITPIX of a compressed image */
    int32_t stored; /* the type of the numbers in the file */
    int32_t values; /* the type that holds their values: an integer when BZERO only changes the sign of the type,
                       and a float when anything else scales them, or when BLANK marks missing pixels */
    int32_t is_compressed;
    int32_t bytepix, block; /* of RICE_1 */
    int64_t cell_px;
    int64_t tiles;
    int64_t axes;
    int64_t shape[RL_MOST_AXES]; /* the fastest axis comes last */
    int64_t tile[RL_MOST_AXES];  /* tiles at the far edges can be smaller */
} rl_about;

void rl_describe(const rl_image *image, rl_about *about);

/* Read n boxes of the same shape into out[n][shape...]. starts[n][axes] holds the lowest pixel of each one, counted
 * from 0, with the axes in the order of rl_about. Every box must lie inside the image, which itself is one box, and a
 * cutout of a cube is a box with all planes. After a failure, `out` can hold anything.
 *
 * type      RL_F32, RL_F64, or `values` of the image. Missing pixels are NaN in a float, and any number in an integer
 * raw       1 for the numbers before BSCALE and BZERO are applied. Then the type is `stored`
 * threads   the calling one is among them. Small requests take fewer
 *
 * A caller with threads of its own can read parts of an image with one thread each, all at the same time. The parts
 * should end between two rows of tiles, because most codecs decode a tile that belongs to two of them twice.
 */
int32_t rl_read(const rl_image *image, int32_t type, int32_t raw, const int64_t *starts, int64_t n,
                const int64_t *shape, int32_t threads, void *out);

typedef struct {
    int64_t bytes;    /* compressed bytes that are read */
    int64_t requests; /* ranges of the file in which they are */
    int64_t cells;    /* a tile without cells counts as one */
    int64_t pixels;   /* pixels in these cells, wanted or not */
} rl_cost;

/* What such a request takes when the index is complete and the image is not in memory. To find out, tiles that the
 * index does not know yet are added to it. */
int32_t rl_explain(const rl_image *image, const int64_t *starts, int64_t n, const int64_t *shape, rl_cost *cost);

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

/* The codecs of compressed tables, for one block of bytes at a time. The bytes are those of the file, so the numbers in
 * them are big-endian, and RICE_1 has blocks of 32 numbers of 1, 2 or 4 bytes.
 *
 * Unpacking fills `out`, and it is an error (RL_FILE) when fewer bytes come out, or more in the case of gzip. A zlib
 * stream is fine for rl_gunzip as well. Packing needs room, of which RL_PACKED_ROOM is always enough, and says how much
 * of it is in use then.
 */
#define RL_PACKED_ROOM(n) ((n) + (n) / 7 + 64)

int32_t rl_gunzip(const uint8_t *packed, int64_t n, uint8_t *out, int64_t n_out);
int32_t rl_gzip(const uint8_t *bytes, int64_t n, uint8_t *packed, int64_t room, int64_t *n_packed);
int32_t rl_rice_decode(const uint8_t *stream, int64_t n, int32_t bytepix, uint8_t *out, int64_t n_out);
int32_t rl_rice_encode(const uint8_t *bytes, int64_t n, int32_t bytepix, uint8_t *stream, int64_t room,
                       int64_t *n_stream);

#ifdef __cplusplus
}
#endif
#endif
