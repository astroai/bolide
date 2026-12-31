"""Make `vectors.txt`: small chunks that the original library of each codec has packed.

    python vectors.py > vectors.txt

The libraries come as filters for h5py, and h5py has szip and lzf: `pip install h5py hdf5plugin lz4`. Each line has the
codec, how it was used, the type of the numbers, their bits and their count, what the library wrote, and what comes out
of that if it is not what went in: a codec may lose something. `numbers` says what went in, and `vectors.rs` has the
same function.
"""

import io
import itertools

import h5py
import hdf5plugin
import lz4.frame
import numpy as np
from h5py import h5d, h5p, h5s, h5t, h5z

DIFFERENCES, ENTROPY = 32, 4


def numbers(kind, count, bits):
    """A walk, then a level, then noise. Whole numbers keep their lowest bits only, and floats are eighths."""
    out, state, here = [], 1, 1000
    for i in range(count):
        state = (state * 1103515245 + 12345) % 2**31
        if i % 200 < 60:
            here += (state >> 16) % 7 - 3
        elif i % 200 >= 170:
            here += (state >> 8) % 4001 - 2000
        out.append(here)
    out = np.array(out)
    if kind[1] == "f":
        return (out / 8).astype(kind)
    return (out % 2**bits).astype("u8").astype(f"u{kind[2:]}").view(kind[1:]).astype(kind)


def pack(data, shape, code, params, bits=None):
    """What the filter writes, its parameters after that, and what it reads."""
    plan = h5p.create(h5p.DATASET_CREATE)
    plan.set_chunk(shape)
    if code == h5z.FILTER_SZIP:
        plan.set_szip(*params)
    else:
        plan.set_filter(code, 0, params)
    kind = h5t.py_create(data.dtype).copy()
    if bits:
        kind.set_precision(bits)
    file = h5py.File(io.BytesIO(), "w")
    dataset = h5d.create(file.id, b"x", kind, h5s.create_simple(shape), plan)
    dataset.write(h5s.ALL, h5s.ALL, data.reshape(shape).copy(), mtype=kind)
    skipped, packed = dataset.read_direct_chunk((0,) * len(shape))
    assert not skipped, "the filter has given up"
    out = np.empty(shape, data.dtype)
    dataset.read(h5s.ALL, h5s.ALL, out, mtype=kind)
    return packed, dataset.get_create_plist().get_filter(0)[2], out


def show(name, how, data, bits, packed, out):
    kind, came = data.dtype.str.replace("|", "<"), out.tobytes()
    expected = "" if came == data.tobytes() else came.hex()
    print(f"{name}|{' '.join(map(str, how))}|{kind}|{bits}|{data.size}|{packed.hex()}|{expected}")


def main():
    print(f"# Made by vectors.py with hdf5plugin {hdf5plugin.version} and h5py {h5py.__version__}.")

    kinds = [("|u1", 8), ("<i2", 16), (">u2", 12), ("<u4", 20), (">i4", 17), ("<f4", 32), ("<f8", 64)]
    for (kind, bits), option, (block, count) in itertools.product(kinds, (DIFFERENCES, ENTROPY), ((8, 100), (32, 333))):
        if option == ENTROPY and (count == 333 or bits not in (12, 17)):
            continue
        data = numbers(kind, count, bits)
        packed, params, out = pack(data, (count,), h5z.FILTER_SZIP, (option, block), bits if bits < 32 else None)
        # The first four bytes are the length of the chunk, which this filter puts in front.
        show("szip", params, data, bits, packed[4:], out)

    for codec, sort in itertools.product(("blosclz", "lz4", "zlib", "zstd"), range(3)):
        data = numbers("<i2", 400, 16)
        packed, _, out = pack(data, (400,), 32001, tuple(hdf5plugin.Blosc(cname=codec, shuffle=sort).filter_options))
        show("blosc", (codec, sort), data, 16, packed, out)
    for codec, sort in itertools.product(("blosclz", "lz4", "zlib", "zstd"), range(4)):
        data = numbers("<i4", 200, 32)
        packed, _, out = pack(data, (200,), 32026, tuple(hdf5plugin.Blosc2(cname=codec, filters=sort).filter_options))
        show("blosc_file", (codec, sort), data, 32, packed, out)

    modes = {
        "rate": hdf5plugin.Zfp(rate=6),
        "precision": hdf5plugin.Zfp(precision=11),
        "accuracy": hdf5plugin.Zfp(accuracy=0.5),
        "exact": hdf5plugin.Zfp(reversible=True),
    }
    for kind, shape, mode in itertools.product(
        ("<f4", "<f8", "<i4", "<i8"), ((25,), (5, 6), (4, 3, 5), (2, 3, 2, 5)), modes
    ):
        if kind[1] == "f" or mode != "accuracy":
            data = numbers(kind, int(np.prod(shape)), 31)
            packed, params, out = pack(data, shape, 32013, tuple(modes[mode].filter_options))
            # The parameters are the head of the stream, behind the version of the filter.
            head = np.array(params[1:], "<u4").tobytes()
            show("zfp", (mode,), data, 31, head.ljust(24, b"\0") + packed, out)

    for (kind, bits), shape, error in itertools.product(
        (("|u1", 8), ("<u2", 12), ("<u2", 16)), ((10, 15), (3, 5, 10)), (0, 2)
    ):
        for mix in (0, 1, 2) if len(shape) > 2 else (0,):
            data = numbers(kind, 150, bits)
            params = (bits, shape[0] if len(shape) > 2 else 1, mix, error, 0, 0, 0, 0, 0)
            packed, _, out = pack(data, shape, 32018, params)
            show("jpegls", (len(shape), error, mix), data, bits, packed, out)

    for size, count in ((1, 100), (4, 200)):
        data = numbers(f"<u{size}", count, 8 * size)
        packed, _, out = pack(data, (count,), h5z.FILTER_LZF, ())
        show("lzf", (), data, 8 * size, packed, out)

    # Blocks that depend on those before them or not, one for each piece, with all checksums or none.
    data = numbers("<i2", 400, 16)
    for is_linked, has_sums in itertools.product((0, 1), (0, 1)):
        how = {"block_linked": bool(is_linked), "block_checksum": bool(has_sums), "content_checksum": bool(has_sums)}
        with lz4.frame.LZ4FrameCompressor(auto_flush=True, **how) as frame:
            head = frame.begin(data.nbytes if has_sums else 0)
            pieces = [frame.compress(piece.tobytes()) for piece in np.split(data, 4)]
            packed = head + b"".join(pieces) + frame.flush()
        show("lz4_frames", (is_linked, has_sums), data, 16, packed, data)


main()
