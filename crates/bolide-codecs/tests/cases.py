"""Make `cases.zst`: about 1370 small chunks of random kinds that other programs have packed, for `cases.rs`.

    pip install numpy blosc2 imagecodecs lz4 zstandard
    python cases.py cases.zst

Where Python has no function for a parameter, this calls the C libraries that come with imagecodecs. Two encoders are
written here from their descriptions, because no library makes all that they allow: VBZ, and JPEG-LS with any thresholds.
Each case is what the original library unpacks from its own chunk. `vectors.py` has chunks as HDF5 writes them.
"""

import bz2
import ctypes as C
import glob
import gzip
import os
import struct
import sys
import zlib

import blosc2
import imagecodecs
import lz4.block
import numpy as np
import zstandard

ZLIB, GZIP, ZSTD, BZIP2, LZ4, LZF, BLOSC, BLOSC_FILE, SZIP, ZFP, JPEGLS, VBZ, SHUFFLE, BITS = range(14)
rng = np.random.default_rng(28)
cases = []


def library(name):
    folder = os.path.join(os.path.dirname(imagecodecs.__file__), "..", "imagecodecs.libs")
    return C.CDLL(glob.glob(f"{folder}/{name}-*.so*")[0], mode=C.RTLD_GLOBAL)


def add(codec, how, packed, out):
    cases.append((codec, how, bytes(packed), bytes(out)))


def any_of(*those):
    return those[rng.integers(len(those))]


def whole(least, most):
    return int(rng.integers(least, most + 1))


def some_bytes(n):
    """Noise, one byte again and again, a pattern, steps of numbers, a curve, nearly nothing, or all of that."""
    how = whole(0, 6)
    if how == 0:
        return rng.integers(0, 256, n, np.uint8)
    if how == 1:
        return np.full(n, whole(0, 255), np.uint8)
    if how == 2:
        return np.resize(rng.integers(0, 256, whole(1, 40), np.uint8), n)
    if how == 3:
        return np.resize(np.cumsum(rng.integers(-3, 4, n // 4 + 1)).astype("<i4").view(np.uint8), n)
    if how == 4:
        return np.resize(np.round(np.sin(np.arange(n // 8 + 1) / 50), 2).astype("<f8").view(np.uint8), n)
    if how == 5:
        return (rng.random(n) < 0.02).astype(np.uint8) * rng.integers(1, 256, n).astype(np.uint8)
    out = rng.integers(0, 256, n, np.uint8)
    out[n // 5 :] = 7
    return out


def simple(count):
    for _ in range(count):
        data = some_bytes(whole(1, 700)).tobytes()
        add(ZLIB, (), zlib.compress(data, whole(0, 9)), data)
        add(GZIP, (), gzip.compress(data, whole(0, 9), mtime=0), data)
        add(ZSTD, (), zstandard.compress(data, whole(1, 19)), data)
        add(BZIP2, (), bz2.compress(data, whole(1, 9)), data)
        add(LZ4, (), lz4.block.compress(data, mode=any_of("default", "high_compression"), store_size=False), data)
        packed = imagecodecs.lzf_encode(data)
        if len(packed) < len(data):
            add(LZF, (), packed, data)
        size = any_of(1, 2, 3, 4, 6, 8, 12, 16)
        rows = np.frombuffer(data, np.uint8)[: len(data) // size * size].reshape(-1, size)
        add(SHUFFLE, (size,), rows.T.tobytes() + data[rows.size :], data)
        if n := len(rows) // 8 * 8:
            packed = imagecodecs.bitshuffle_encode(rows[:n].reshape(-1), itemsize=size, blocksize=n)
            add(BITS, (size,), packed, rows[:n])


def lz4_by_hand():
    """Every distance that has a loop of its own, with copies that end anywhere."""

    def more(n):
        return b"" if n < 15 else b"\xff" * ((n - 15) // 255) + bytes([(n - 15) % 255])

    for distance in (*range(1, 34), 63, 64, 65, 255, 256, 257):
        for length, tail in ((whole(4, 40), 40), (any_of(18, 19, 20, 150, 280), whole(0, 20))):
            first = rng.integers(0, 256, distance + whole(0, 4), np.uint8).tobytes()
            last = rng.integers(0, 256, tail, np.uint8).tobytes()
            packed = bytes([min(15, len(first)) << 4 | min(15, length - 4)]) + more(len(first)) + first
            packed += distance.to_bytes(2, "little") + more(length - 4)
            packed += bytes([min(15, tail) << 4]) + more(tail) + last
            out = bytearray(first)
            for _ in range(length):
                out.append(out[-distance])
            add(LZ4, (), packed, out + last)


class Pack(C.Structure):
    """`blosc2_cparams`."""

    _fields_ = [("codec", C.c_uint8), ("codec_meta", C.c_uint8), ("level", C.c_uint8), ("use_dict", C.c_int)]
    _fields_ += [("size", C.c_int32), ("threads", C.c_int16), ("block", C.c_int32), ("split", C.c_int32)]
    _fields_ += [("schunk", C.c_void_p), ("filters", C.c_uint8 * 6), ("meta", C.c_uint8 * 6)]
    _fields_ += [("rest", C.c_byte * 256)]


class Unpack(C.Structure):
    """`blosc2_dparams`."""

    _fields_ = [("threads", C.c_int16), ("rest", C.c_byte * 256)]


def chunks_of_blosc(count):
    blosc, blosc2_ = library("libblosc"), library("libblosc2")
    blosc.blosc_init()
    blosc2_.blosc2_init()
    blosc.blosc_compress_ctx.argtypes = [C.c_int, C.c_int, C.c_size_t, C.c_size_t, C.c_char_p, C.c_void_p]
    blosc.blosc_compress_ctx.argtypes += [C.c_size_t, C.c_char_p, C.c_size_t, C.c_int]
    for name in ("blosc2_create_cctx", "blosc2_create_dctx"):
        getattr(blosc2_, name).restype = C.c_void_p
    blosc2_.blosc2_create_cctx.argtypes, blosc2_.blosc2_create_dctx.argtypes = [Pack], [Unpack]
    for name in ("blosc2_compress_ctx", "blosc2_decompress_ctx"):
        getattr(blosc2_, name).argtypes = [C.c_void_p, C.c_char_p, C.c_int32, C.c_void_p, C.c_int32]
    blosc2_.blosc2_free_ctx.argtypes = [C.c_void_p]

    def data_of(size):
        # Most are short, and a few that pack well are longer than one block.
        n = whole(1, 1500) if rng.random() < 0.9 else whole(20_000, 60_000)
        n = max(n // size, 1) * size if rng.random() < 0.8 else n
        if n > 1500:
            return np.resize(np.arange(n // 4 + 1, dtype="<i4").view(np.uint8) // 3, n).tobytes()
        return some_bytes(n).tobytes()

    for _ in range(count):
        size = any_of(1, 2, 3, 4, 7, 8, 12, 16, 17, 33, 255)
        data, room = data_of(size), C.create_string_buffer(70_000)
        name = any_of(b"blosclz", b"lz4", b"lz4hc", b"zlib", b"zstd")
        how = (
            whole(0, 9),
            whole(0, 2),
            size,
            len(data),
            data,
            room,
            len(data) + 16,
            name,
            any_of(0, 0, whole(1, 900)),
            1,
        )
        n = blosc.blosc_compress_ctx(*how)
        assert n > 0
        add(BLOSC, (), room.raw[:n], data)
    for _ in range(2 * count):
        size = any_of(1, 2, 3, 4, 6, 7, 8, 12, 16, 17, 24, 33)
        data, room = data_of(size), C.create_string_buffer(70_000)
        if size in (4, 8) and rng.random() < 0.05:
            data = np.full(40, np.nan, f"<f{size}").tobytes()
        if rng.random() < 0.1:
            data = data[:size] * 30
        # Sorted bytes, sorted bits, differences, and fewer bits.
        filters = [any_of(0, 0, 1, 2, 3, 4 if size in (4, 8) else 0) for _ in range(6)]
        if rng.random() < 0.5:
            filters = [0, 0, 0, 0, any_of(0, 0, 3), whole(0, 2)]
        meta = [whole(1, 19) if one == 4 else any_of(0, 0, 0, whole(1, 19)) if one == 1 else 0 for one in filters]
        pack = Pack(any_of(0, 1, 2, 4, 5), 0, whole(0, 9), 0, size, 1, any_of(0, 0, whole(1, 900)), whole(1, 4))
        pack.filters, pack.meta = (C.c_uint8 * 6)(*filters), (C.c_uint8 * 6)(*meta)
        context = blosc2_.blosc2_create_cctx(pack)
        n = blosc2_.blosc2_compress_ctx(context, data, len(data), room, len(data) + 32)
        blosc2_.blosc2_free_ctx(context)
        out, context = C.create_string_buffer(len(data)), blosc2_.blosc2_create_dctx(Unpack(1))
        done = blosc2_.blosc2_decompress_ctx(context, room.raw[: max(n, 0)], max(n, 0), out, len(data))
        blosc2_.blosc2_free_ctx(context)
        if n > 0 and done == len(data):
            add(BLOSC, (), room.raw[:n], out.raw)


def files_of_blosc(count):
    filters = blosc2.Filter
    for _ in range(count):
        axes = whole(1, 4)
        shape = tuple(whole(1, {1: 300, 2: 20, 3: 8, 4: 5}[axes]) for _ in range(axes))
        blocks = tuple(whole(1, side) for side in shape)
        kind = any_of("u1", "<i2", "<i4", "<f4", "<f8", "S3", "<c16")
        size, n = np.dtype(kind).itemsize, int(np.prod(shape))
        data = some_bytes(n * size).tobytes()
        if rng.random() < 0.2:
            data = np.full(n, np.nan, kind).tobytes() if "f" in kind else data[:size] * n
        chosen = any_of([filters.NOFILTER], [filters.SHUFFLE], [filters.BITSHUFFLE], [filters.DELTA, filters.SHUFFLE])
        codec = any_of(blosc2.Codec.BLOSCLZ, blosc2.Codec.LZ4, blosc2.Codec.ZLIB, blosc2.Codec.ZSTD)
        how = {
            "codec": codec,
            "clevel": whole(0, 9),
            "filters": chosen,
            "filters_meta": [0] * len(chosen),
            "nthreads": 1,
        }
        if rng.random() < 0.7:
            array = np.frombuffer(data, kind).reshape(shape)
            file = blosc2.asarray(array, chunks=shape, blocks=blocks, cparams=blosc2.CParams(**how))
        else:
            how = blosc2.CParams(**how, typesize=size)
            file = blosc2.SChunk(chunksize=len(data), data=data, contiguous=True, cparams=how)
        add(BLOSC_FILE, (whole(1, 3),), file.to_cframe(), data)


class SzipHow(C.Structure):
    _fields_ = [(name, C.c_int) for name in ("options", "bits", "block", "line")]


def szip(count):
    library("libaec")
    lib = library("libsz")

    def call(function, how, data, room):
        out, n = np.zeros(room, np.uint8), C.c_size_t(room)
        code = function(out.ctypes.data_as(C.c_void_p), C.byref(n), data, C.c_size_t(len(data)), C.byref(SzipHow(*how)))
        return None if code else out[: n.value].tobytes()

    for _ in range(count):
        bits, block = any_of(*range(1, 25), 8, 16, 32, 64), 2 * any_of(1, 4, 8, 16, whole(1, 16))
        line = min(any_of(whole(1, 40), block * whole(1, 6), 128 * block, whole(1, 128 * block)), 600)
        size = 1 if bits <= 8 else 2 if bits <= 16 else 4 if bits <= 32 else 8
        n = any_of(line * whole(1, 3), whole(1, 500))
        numbers = rng.integers(0, 1 << 62, n)
        how = whole(0, 5)
        if how == 1:
            numbers = np.cumsum(rng.integers(-3, 4, n)) + 1000
        elif how == 2:
            numbers[:] = 0
        elif how == 3:
            numbers = np.where(rng.random(n) < 0.02, numbers, 0)
        elif how == 4:
            numbers = np.where(np.arange(n) // 70 % 3 == 0, numbers % 16, 5)
        elif how == 5:
            numbers = rng.integers(0, 3, n)
        is_big, has_differences = whole(0, 1), whole(0, 1)
        numbers = (numbers.astype("<u8") & np.uint64((1 << bits) - 1)).astype(f"{'<>'[is_big]}u{size}").tobytes()
        options = ((32 if has_differences else 4) | (16 if is_big else 8) | any_of(0, 1, 128, 129), bits, block, line)
        packed = call(lib.SZ_BufftoBuffCompress, options, numbers, 3 * len(numbers) + 10_000)
        if packed and call(lib.SZ_BufftoBuffDecompress, options, packed, len(numbers)) == numbers:
            add(SZIP, (bits, block, line, has_differences, is_big), packed, numbers)


class Field(C.Structure):
    """`zfp_field`."""

    _fields_ = [("type", C.c_int), *((name, C.c_size_t) for name in ("nx", "ny", "nz", "nw"))]
    _fields_ += [*((name, C.c_ssize_t) for name in ("sx", "sy", "sz", "sw")), ("data", C.c_void_p)]


def zfp_numbers(kind, n):
    how, bits = whole(0, 7), 8 * int(kind[2])
    if kind[1] == "i":
        if how < 4:
            return (np.cumsum(rng.integers(-50, 51, n)) << whole(0, 14)).astype(kind)
        limit = 0 if how == 4 else any_of(30, 20, 5, bits - 1)
        return rng.integers(-(1 << limit), 1 << limit, n).astype(kind)
    numbers = np.cumsum(rng.normal(size=n)) * 10.0 ** whole(-20, 20)
    if how == 1:
        numbers[:] = 0
    elif how == 2:
        numbers[rng.random(n) < 0.3] = 0
    elif how == 3:
        numbers *= 10.0 ** (-290 if bits == 64 else -30)
    elif how == 4:
        numbers = np.round(numbers / np.abs(numbers).max() * 100)
    elif how == 5:
        numbers[rng.random(n) < 0.5] *= -0.0
    elif how == 6:
        numbers[rng.random(n) < 0.1] = any_of(np.nan, np.inf)
    return numbers.astype(kind)


def zfp(count):
    lib, pointer, field_pointer = library("libzfp"), C.c_void_p, C.POINTER(Field)
    size, real, number = C.c_size_t, C.c_double, C.c_uint
    for name, back, given in (
        ("zfp_stream_open", pointer, [pointer]),
        ("stream_open", pointer, [pointer, size]),
        ("zfp_stream_set_bit_stream", None, [pointer, pointer]),
        ("zfp_stream_rewind", None, [pointer]),
        ("zfp_stream_set_params", C.c_int, [pointer, number, number, number, C.c_int]),
        ("zfp_stream_set_rate", real, [pointer, real, C.c_int, number, C.c_int]),
        ("zfp_stream_set_precision", number, [pointer, number]),
        ("zfp_stream_set_accuracy", real, [pointer, real]),
        ("zfp_stream_set_reversible", None, [pointer]),
        ("zfp_compress", size, [pointer, field_pointer]),
        ("zfp_decompress", size, [pointer, field_pointer]),
        ("zfp_write_header", size, [pointer, field_pointer, number]),
        ("zfp_stream_flush", size, [pointer]),
        ("zfp_stream_maximum_size", size, [pointer, field_pointer]),
    ):
        function = getattr(lib, name)
        function.restype, function.argtypes = back, given
    kinds = {"<i4": 1, "<i8": 2, "<f4": 3, "<f8": 4}
    for _ in range(count):
        axes = whole(1, 4)
        shape = [whole(1, {1: 90, 2: 13, 3: 7, 4: 5}[axes]) for _ in range(axes)]
        kind = any_of(*kinds)
        numbers = zfp_numbers(kind, int(np.prod(shape)))
        mode = any_of("rate", "precision", "accuracy", "exact", "any")
        if mode != "exact" and kind[1] == "f":
            numbers = np.clip(np.nan_to_num(numbers, posinf=1, neginf=-1), -1e30, 1e30).astype(kind)

        def field(numbers, kind=kind, shape=shape):
            return Field(kinds[kind], *(shape + [0] * 3)[:4], 0, 0, 0, 0, numbers.ctypes.data)

        stream = lib.zfp_stream_open(None)
        if mode == "rate":
            lib.zfp_stream_set_rate(stream, rng.random() * 8 * int(kind[2]), kinds[kind], axes, 0)
        elif mode == "precision" or (mode == "accuracy" and kind[1] == "i"):
            lib.zfp_stream_set_precision(stream, whole(1, 64))
        elif mode == "accuracy":
            lib.zfp_stream_set_accuracy(stream, 10.0 ** whole(-30, 20))
        elif mode == "exact":
            lib.zfp_stream_set_reversible(stream)
        else:
            # The least and most bits of a block, how many planes, and the lowest plane.
            most = whole(16, 5000)
            least = any_of(1, whole(1, most))
            if not lib.zfp_stream_set_params(stream, least, most, whole(1, 64), any_of(-1075, whole(-1073, 40))):
                continue
        there = field(numbers)
        room = np.zeros(lib.zfp_stream_maximum_size(stream, there) // 8 * 8 + 1000, np.uint8)
        lib.zfp_stream_set_bit_stream(stream, lib.stream_open(room.ctypes.data, room.size))
        lib.zfp_stream_rewind(stream)
        lib.zfp_write_header(stream, there, 7)
        lib.zfp_stream_flush(stream)
        head = room[:24].tobytes()
        room[:] = 0
        lib.zfp_stream_rewind(stream)
        n, back = lib.zfp_compress(stream, there), np.zeros(numbers.size, kind)
        lib.zfp_stream_rewind(stream)
        # Its own reader is wrong if exact blocks have a least number of bits.
        if n and lib.zfp_decompress(stream, field(back)) and (mode != "exact" or back.tobytes() == numbers.tobytes()):
            add(ZFP, (), head + room[:n].tobytes(), back)


class Frame(C.Structure):
    _fields_ = [("width", C.c_uint32), ("height", C.c_uint32), ("bits", C.c_int32), ("parts", C.c_int32)]


def some_pixels(n, top):
    how, pixels = whole(0, 5), rng.integers(0, top + 1, n)
    if how == 1:
        return np.cumsum(rng.integers(-2, 3, n)) % (top + 1)
    if how == 2:
        return np.full(n, whole(0, top))
    if how == 3:
        return np.where(rng.random(n) < 0.03, pixels, 1)
    if how == 4:
        return rng.choice([0, top], n)
    if how == 5:
        return np.minimum(top, (np.arange(n) // 7) % (top + 1))
    return pixels


def by_charls(pixels, bits, width, height, parts, mix, error):
    """Pack an image and unpack it again, or None if that fails."""
    lib = library("libcharls")
    lib.charls_jpegls_encoder_create.restype = lib.charls_jpegls_decoder_create.restype = C.c_void_p

    def call(name, *given):
        assert not getattr(lib, f"charls_jpegls_{name}")(*given), name

    def room(n):
        out = np.zeros(n, np.uint8)
        return out, out.ctypes.data_as(C.c_void_p), C.c_size_t(n)

    pixels = pixels.astype("u1" if bits <= 8 else "<u2").tobytes()
    encoder = C.c_void_p(lib.charls_jpegls_encoder_create())
    packed, *there = room(9 * len(pixels) + 5000)
    call("encoder_set_destination_buffer", encoder, *there)
    call("encoder_set_frame_info", encoder, C.byref(Frame(width, height, bits, parts)))
    call("encoder_set_near_lossless", encoder, C.c_int32(error))
    call("encoder_set_interleave_mode", encoder, C.c_int32(mix))
    call("encoder_encode_from_buffer", encoder, pixels, C.c_size_t(len(pixels)), C.c_uint32(0))
    n = C.c_size_t()
    call("encoder_get_bytes_written", encoder, C.byref(n))
    packed = packed[: n.value].tobytes()
    decoder = C.c_void_p(lib.charls_jpegls_decoder_create())
    out, *there = room(len(pixels))
    call("decoder_set_source_buffer", decoder, packed, C.c_size_t(len(packed)))
    call("decoder_read_header", decoder)
    call("decoder_decode_to_buffer", decoder, *there, C.c_uint32(0))
    # Its encoder loses pixels of images with four components now and then.
    return (packed, out) if error or out.tobytes() == pixels else None


def jpegls_of_charls(count):
    for _ in range(count):
        bits, width, height = any_of(*range(2, 17), 8, 12, 16), whole(1, 24), whole(1, 16)
        parts = any_of(1, 1, 1, 3, 3, 4)
        mix, top = whole(0, 2) if parts > 1 else 0, (1 << bits) - 1
        error = min(any_of(0, 0, 1, 2, whole(0, 255)), 255, top // 2)
        pixels = some_pixels(width * height * parts, top)
        if done := by_charls(pixels, bits, width, height, parts, mix, error):
            add(JPEGLS, (), *done)


def jpegls_of_pictures(count):
    """Rectangles of one color on each other. The runs in them end where the line above has several colors, too."""
    for _ in range(count):
        bits, width, height, parts = any_of(8, 8, 12), whole(8, 40), whole(6, 24), any_of(1, 3, 3, 4)
        picture, top = np.zeros((height, width, parts), int), (1 << bits) - 1
        for _ in range(whole(2, 9)):
            (up, down), (left, right) = (
                sorted((whole(0, height), whole(0, height))),
                sorted((whole(0, width), whole(0, width))),
            )
            picture[up:down, left:right] = rng.integers(0, top + 1, parts)
        mix, error = whole(0, 2) if parts > 1 else 0, any_of(0, 0, 0, 3)
        pixels = picture if mix else np.moveaxis(picture, 2, 0)
        if done := by_charls(pixels, bits, width, height, parts, mix, error):
            add(JPEGLS, (), *done)


def jpegls_by_the_book(pixels, width, bits, error, largest, thresholds, reset):
    """An image with one component, packed as ITU T.87 says, and what comes out of that."""
    top = largest or (1 << bits) - 1

    def clamp(i, least):
        return least if i > top or i < least else i

    if top >= 128:
        factor = (min(top, 4095) + 128) // 256
        usual = [factor + 2 + 3 * error, 4 * factor + 3 + 5 * error, 17 * factor + 4 + 7 * error]
    else:
        factor = 256 // (top + 1)
        usual = [max(2, 3 // factor + 3 * error), max(3, 7 // factor + 5 * error), max(4, 21 // factor + 7 * error)]
    limits, least = [], error + 1
    for given, one in zip(thresholds, usual):
        least = clamp(one, least)
        limits.append(given or least)
    reset, step = reset or 64, 2 * error + 1
    values = (top + 2 * error) // step + 1
    plain = (values - 1).bit_length()
    longest = max(2, top.bit_length())
    longest = 2 * (longest + max(8, longest))
    sums, errors = [max(2, (values + 32) // 64)] * 367, [0] * 365
    shifts, counts, below = [0] * 365, [1] * 367, [0, 0]
    orders = [0] * 4 + [1] * 4 + [2] * 4 + [3] * 4 + [4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    out, run, came, before = [], 0, [], [0] * (width + 2)

    def put(number, n):
        out.extend((number >> i) & 1 for i in range(n - 1, -1, -1))

    def golomb(number, k, limit):
        if number >> k < limit - plain - 1:
            put(1, (number >> k) + 1)
            put(number & ((1 << k) - 1), k)
        else:
            put(1, limit - plain)
            put(number - 1, plain)

    def rounded(e):
        return (e + error) // step if e > 0 else -((error - e) // step)

    def wrapped(e):
        e += values if e < 0 else 0
        return e - values if e >= (values + 1) // 2 else e

    def level(slope):
        size = abs(slope)
        size = 0 if size <= error else 1 + sum(size >= limit for limit in limits)
        return size if slope > 0 else -size

    def inside(value):
        return min(top, max(0, value))

    for y in range(len(pixels) // width):
        now, row, x = [before[1]] + [0] * (width + 1), pixels[y * width : (y + 1) * width], 1
        before[width + 1] = before[width]
        while x <= width:
            left, above, corner, next_ = now[x - 1], before[x], before[x - 1], before[x + 1]
            levels = (level(next_ - above), level(above - corner), level(corner - left))
            if levels == (0, 0, 0):
                n = 0
                while x <= width and abs(row[x - 1] - left) <= error:
                    now[x], x, n = left, x + 1, n + 1
                while n >= 1 << orders[run]:
                    out.append(1)
                    n, run = n - (1 << orders[run]), min(31, run + 1)
                if x > width:
                    out.extend([1] if n else [])
                    break
                out.append(0)
                put(n, orders[run])
                above = before[x]
                is_flat = abs(left - above) <= error
                guess, sign = left if is_flat else above, -1 if not is_flat and left > above else 1
                e = rounded(sign * (row[x - 1] - guess))
                now[x] = inside(guess + sign * e * step)
                e, i, k = wrapped(e), 365 + is_flat, 0
                while counts[i] << k < sums[i] + (counts[i] >> 1 if is_flat else 0):
                    k += 1
                many = 2 * below[is_flat] >= counts[i]
                code = 2 * abs(e) - is_flat - ((k == 0 and e > 0 and not many) or (e < 0 and (many or k != 0)))
                golomb(code, k, longest - orders[run] - 1)
                below[is_flat] += e < 0
                sums[i] += (code + 1 - is_flat) >> 1
                if counts[i] == reset:
                    sums[i], counts[i], below[is_flat] = sums[i] >> 1, counts[i] >> 1, below[is_flat] >> 1
                counts[i], run, x = counts[i] + 1, max(0, run - 1), x + 1
                continue
            sign = -1 if next(one for one in levels if one) < 0 else 1
            i = sign * (81 * levels[0] + 9 * levels[1] + levels[2])
            guess = left + above - corner
            if corner >= max(left, above):
                guess = min(left, above)
            elif corner <= min(left, above):
                guess = max(left, above)
            guess = inside(guess + sign * shifts[i])
            e = rounded(sign * (row[x - 1] - guess))
            now[x] = inside(guess + sign * e * step)
            e, k = wrapped(e), 0
            while counts[i] << k < sums[i]:
                k += 1
            if error == 0 and k == 0 and 2 * errors[i] <= -counts[i]:
                golomb(2 * e + 1 if e >= 0 else -2 * (e + 1), k, longest)
            else:
                golomb(2 * e if e >= 0 else -2 * e - 1, k, longest)
            errors[i], sums[i] = errors[i] + e * step, sums[i] + abs(e)
            if counts[i] == reset:
                errors[i], sums[i], counts[i] = errors[i] >> 1, sums[i] >> 1, counts[i] >> 1
            counts[i] += 1
            if errors[i] <= -counts[i]:
                errors[i], shifts[i] = max(errors[i] + counts[i], 1 - counts[i]), max(-128, shifts[i] - 1)
            elif errors[i] > 0:
                errors[i], shifts[i] = min(errors[i] - counts[i], 0), min(127, shifts[i] + 1)
            x += 1
        came, before = came + now[1 : width + 1], now
    packed = b"\xff\xd8\xff\xf7" + struct.pack(">HBHHBBBB", 11, bits, len(pixels) // width, width, 1, 1, 0x11, 0)
    if largest or any(thresholds) or reset != 64:
        packed += b"\xff\xf8" + struct.pack(">HB5H", 13, 1, largest, *thresholds, reset)
    packed = bytearray(packed + b"\xff\xda" + bytes([0, 8, 1, 1, 0, error, 0, 0]))
    at, last = 0, 0
    while at < len(out):
        # Behind a byte of ones stands a zero, so that this is no marker.
        n = 7 if last == 0xFF else 8
        last = int("".join(map(str, map(int, (out[at : at + n] + [0] * n)[:n]))), 2)
        packed.append(last)
        at += n
    return bytes(packed + (b"\0" if last == 0xFF else b"") + b"\xff\xd9"), came


def jpegls_with_presets(count):
    for _ in range(count):
        bits, width, height = whole(2, 16), whole(1, 24), whole(1, 14)
        largest = any_of(0, 0, whole(1, (1 << bits) - 1))
        top = largest or (1 << bits) - 1
        error = min(any_of(0, 0, 1, whole(0, 255)), 255, top // 2)
        thresholds = (0, 0, 0)
        if rng.random() < 0.5 and top > error + 1:
            thresholds = tuple(sorted(whole(error + 1, top) for _ in range(3)))
        reset = any_of(0, 3, 64, whole(3, max(255, top)))
        pixels = [int(pixel) for pixel in some_pixels(width * height, top)]
        packed, came = jpegls_by_the_book(pixels, width, bits, error, largest, thresholds, reset)
        assert error or came == pixels
        add(JPEGLS, (), packed, np.array(came).astype("u1" if bits <= 8 else "<u2"))


def vbz(count):
    def bytes_of(numbers):
        keys, rest = bytearray((len(numbers) + 3) // 4), b""
        for i, number in enumerate(numbers):
            n = max(1, (number.bit_length() + 7) // 8)
            keys[i // 4] |= (n - 1) << 2 * (i % 4)
            rest += number.to_bytes(n, "little")
        return bytes(keys) + rest

    def halves_of(numbers):
        keys, rest, at = bytearray((len(numbers) + 3) // 4), 0, 0
        for i, number in enumerate(numbers):
            code = (number > 0) + (number > 15) + (number > 255)
            keys[i // 4] |= code << 2 * (i % 4)
            rest |= number << at
            at += (0, 4, 8, 16)[code]
        return bytes(keys) + rest.to_bytes((at + 7) // 8, "little")

    for _ in range(count):
        size, version, has_differences, is_zstd = any_of(1, 2, 4), whole(0, 1), whole(0, 1), whole(0, 1)
        data = some_bytes(whole(0, 90) * size).tobytes()
        numbers = np.frombuffer(data, f"<{any_of('i', 'u')}{size}").astype("i8")
        if has_differences:
            numbers = (np.diff(numbers, prepend=0) + 2**31) % 2**32 - 2**31
            numbers = numbers << 1 ^ numbers >> 63
        elif size == version == 1:
            numbers = numbers % 256
        packed = (halves_of if size == version == 1 else bytes_of)([int(number) for number in numbers % 2**32])
        packed = zstandard.compress(packed) if is_zstd else packed
        add(VBZ, (version, size, has_differences, is_zstd), struct.pack("<I", len(data)) + packed, data)


def main():
    simple(40)
    lz4_by_hand()
    chunks_of_blosc(100)
    files_of_blosc(110)
    szip(120)
    zfp(150)
    jpegls_of_charls(110)
    jpegls_with_presets(90)
    vbz(40)
    jpegls_of_pictures(60)
    packed = b"".join(
        struct.pack("<B5iII", codec, *(*how, 0, 0, 0, 0, 0)[:5], len(packed), len(out)) + packed + out
        for codec, how, packed, out in cases
    )
    with open(sys.argv[1], "wb") as file:
        file.write(zstandard.compress(packed, 22))
    print(f"{len(cases)} cases, {len(packed)} bytes, packed {os.path.getsize(sys.argv[1])}")


main()
