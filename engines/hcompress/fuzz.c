// Damages streams, gives them to several engines, and stops at the first difference. Built with the sanitizers, it also
// finds every read and write outside a buffer. tests/test_hcompress.py builds and runs it.
//
//     fuzz FILE SEED ROUNDS LIBRARY:SYMBOL LIBRARY:SYMBOL ...
//
// FILE holds intact streams: int32 len, rows and cols, and then the stream, again and again.
#include "hcompress.h"
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define PADDING 8 // RL_PADDING of bolide.h

typedef struct {
    int32_t len, rows, cols;
    uint8_t *src;
} tile;

static uint64_t state;

static uint32_t any(uint32_t n) { // 0 to n - 1, splitmix64
    uint64_t z = state += 0x9e3779b97f4a7c15;
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9;
    z = (z ^ z >> 27) * 0x94d049bb133111eb;
    return (uint32_t)((z ^ z >> 31) >> 32) % n;
}

static void *room(size_t bytes) {
    void *p = malloc(bytes);
    if (!p)
        exit(2);
    return p;
}

static void put32(uint8_t *p, uint32_t v) {
    for (int i = 0; i < 4; i++)
        p[i] = (uint8_t)(v >> (24 - 8 * i));
}

// A copy of a stream with 0 to 3 kinds of damage, followed by random bytes.
static tile damaged(const tile *from) {
    tile t = *from;
    const int longer = any(4) ? 0 : (int)any(40);
    t.src = room((size_t)(t.len + longer) + PADDING);
    memcpy(t.src, from->src, (size_t)t.len);
    for (int i = t.len; i < t.len + longer + PADDING; i++)
        t.src[i] = (uint8_t)any(256);
    t.len += longer;
    for (int i = (int)any(4); i > 0; i--) {
        const int at = (int)any((uint32_t)t.len), n = (int)any((uint32_t)(t.len - at)) % 50, value = (int)any(256);
        switch (any(9)) {
        case 0:
            t.src[at] ^= (uint8_t)(1 << any(8));
            break;
        case 1:
            t.src[at] = (uint8_t)value;
            break;
        case 2: // zeros are bitmaps and long zero codes, ones are empty planes
            memset(t.src + at, any(3) ? (int)any(2) * 255 : value, (size_t)n);
            break;
        case 3:
            memmove(t.src + at, t.src + any((uint32_t)(t.len - n)), (size_t)n);
            break;
        case 4:
            if (t.len > 25)
                t.src[22 + any(3)] = (uint8_t)any(any(4) ? 20 : 256);
            break;
        case 5: // the scale and the sum of all pixels
            if (t.len > 25)
                t.src[10 + any(12)] = (uint8_t)value;
            break;
        case 6: // another shape, that the caller and the stream agree on
            if (t.len > 25) {
                t.rows = 2 + (int)any(any(3) ? 40 : 300);
                t.cols = 2 + (int)any(any(3) ? 40 : 1500);
                put32(t.src + 2, (uint32_t)t.rows);
                put32(t.src + 6, (uint32_t)t.cols);
            }
            break;
        case 7: // the end is missing, and a sanitizer watches the bytes after it
            t.len = at;
            t.src = realloc(t.src, (size_t)at + PADDING);
            if (!t.src)
                exit(2);
            break;
        default: // only the start and the end change place
            for (int k = 0; k < n; k++)
                t.src[at + k] = (uint8_t)any(256);
        }
        if (t.len == 0)
            break;
    }
    return t;
}

int main(int argc, char **argv) {
    FILE *f = argc > 5 ? fopen(argv[1], "rb") : NULL;
    if (!f)
        return 2;
    tile tiles[256];
    int n_tiles = 0;
    while (n_tiles < 256 && fread(&tiles[n_tiles], 4, 3, f) == 3) {
        tile *t = &tiles[n_tiles++];
        t->src = room((size_t)t->len);
        if (fread(t->src, 1, (size_t)t->len, f) != (size_t)t->len)
            return 2;
    }
    fclose(f);
    rl_hcompress_boxes engine[8];
    const int n_engines = argc - 4;
    for (int i = 0; i < n_engines && i < 8; i++) {
        char *symbol = strrchr(argv[4 + i], ':');
        *symbol++ = 0;
        void *library = dlopen(argv[4 + i], RTLD_NOW);
        engine[i] = library ? (rl_hcompress_boxes)dlsym(library, symbol) : NULL;
        symbol[-1] = ':';
        if (!engine[i]) {
            printf("%s: %s\n", argv[4 + i], dlerror());
            return 2;
        }
    }

    const int rounds = atoi(argv[3]);
    int good = 0;
    for (int round = 0; round < rounds; round++) {
        state = strtoull(argv[2], NULL, 0) << 32 | (uint32_t)round;
        tile t = damaged(&tiles[any((uint32_t)n_tiles)]);
        const int32_t flags = (int32_t)any(4);
        rl_box box = {t.src, (uint32_t)t.len, t.rows, t.cols, 0, 0, 0, 0, NULL, 0};
        box.height = 1 + (int)any((uint32_t)(any(2) ? t.rows : 1 + t.rows / 8));
        box.width = 1 + (int)any((uint32_t)(any(2) ? t.cols : 1 + t.cols / 8));
        box.y = (int)any((uint32_t)(t.rows - box.height + 1));
        box.x = (int)any((uint32_t)(t.cols - box.width + 1));
        box.pitch = box.width + (int)any(4);
        const size_t bytes = ((size_t)(box.height - 1) * (size_t)box.pitch + (size_t)box.width) * 4;
        int32_t *out[2] = {room(bytes), room(bytes)};
        uint32_t to[2] = {0, 0};
        for (int i = 0; i < 2 * n_engines; i++) { // each engine twice, with other bytes after the stream
            const int k = i > 0;
            memset(out[k], 0x55, bytes);
            for (int j = 0; j < PADDING; j++)
                t.src[t.len + j] = (uint8_t)any(256);
            box.out = out[k];
            const int32_t answer = engine[i / 2](&box, 1, flags, &to[k]);
            if (answer != -(to[k] == 0) || to[k] != to[0] || (to[0] && memcmp(out[0], out[k], bytes))) {
                printf("seed %s, round %d: %s answers %d, %u. The first engine says %u\n", argv[2], round,
                       argv[4 + i / 2], answer, to[k], to[0]);
                return 1;
            }
        }
        good += to[0] != 0;
        free(out[0]);
        free(out[1]);
        free(t.src);
    }
    printf("%d rounds, %d without visible damage\n", rounds, good);
    for (int i = 0; i < n_tiles; i++)
        free(tiles[i].src);
    return 0;
}
