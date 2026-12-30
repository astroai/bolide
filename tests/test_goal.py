"""What somebody wants of an array, and where: the index and the goal of bolide-base."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from test_base import DTYPES, address, counted, size_of

# ---- the index ----


def of_boxes(numbers, found):
    """What the boxes have of an array, one behind the other."""
    import numpy as np

    boxes, shape = found
    parts = [
        numbers[tuple(slice(start, start + count * step, step) for start, count, step in box)].reshape(-1)
        for box in boxes
    ]
    return np.concatenate([*parts, numbers.reshape(-1)[:0]]).reshape(shape)


def test_an_index_means_what_it_means_in_numpy(base):
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(1)
    numbers = np.arange(7 * 5 * 6).reshape(7, 5, 6)
    lens, count = numbers.shape, 0

    def one(axis):
        """Something for one axis."""
        side, kind = lens[axis], rng.integers(5)
        if kind == 0:
            return int(rng.integers(-side, side))
        if kind == 1:
            ends = [None if rng.random() < 0.2 else int(rng.integers(-side - 2, side + 3)) for _ in range(2)]
            return slice(*ends, [None, 1, 2, 3, 100][rng.integers(5)])
        if kind == 2:
            return rng.integers(-side, side, rng.integers(9)).astype(["i8", "i4", ">i2", "i1"][rng.integers(4)])
        if kind == 3:
            return rng.random(side) < 0.5
        return rng.integers(-side, side, rng.integers(1, 9)).tolist()

    for _ in range(3000):
        key = tuple(one(axis) for axis in range(rng.integers(4)))
        if rng.random() < 0.3 and len(key) < 3:
            at = rng.integers(len(key) + 1)
            back = [one(axis) for axis in range(3 - (len(key) - at), 3)]
            key = (*key[:at], ..., *back)
        elif len(key) == 1 and rng.random() < 0.5:
            key = key[0]
        try:
            found = base.select(key, lens)
        except IndexError as error:
            assert "one list, with only numbers in front" in str(error)
            continue
        count += 1
        wanted = numbers[key]
        np.testing.assert_array_equal(of_boxes(numbers, found), wanted)
        assert tuple(found[1]) == wanted.shape
    assert count > 1500


def test_whatever_can_be_a_list(base, library, module):
    np = pytest.importorskip("numpy")
    lists = [
        [1, -1, 4],
        (1, -1, 4),
        module.asarray([1, -1, 4], dtype=module.int32),
        module.asarray([1, 6, 4], dtype=module.uint8),
        module.asarray([9, 1, 9, 6, 9, 4])[1::2],
        [np.int16(1), module.asarray(-1), 4],
        range(1, 10, 5),
    ]
    for key in lists[:-1]:
        assert base.picks((key,), [7]) == [[1, 6, 4]], key
    assert base.picks((lists[-1],), [7]) == [[1, 6]]
    mask = [False, True, False]
    for key in mask, tuple(mask), module.asarray(mask), [np.bool_(item) for item in mask]:
        assert base.picks((key,), [3]) == [[1]], key
    for key in [], (), module.asarray([]), module.asarray([], dtype=module.int32):
        assert base.picks((key,), [3]) == [[]], key
    # One place takes the axis away, but not a list of one place.
    for key in 2, np.int64(2), np.uint8(2), module.asarray(2):
        assert base.picks(key, [7]) == [2], key
    for key in [2], module.asarray([2]), np.array([2]):
        assert base.picks(key, [7]) == [[2]], key
    assert base.picks((), []) == [] and base.picks(..., []) == [] and base.select((), []) == ([[]], [])
    assert base.picks((..., 1), [4, 5, 6]) == [(0, 4, 1), (0, 5, 1), 1]
    assert base.picks((1, ..., [2]), [4, 6]) == [1, [2]]


def test_an_index_that_is_wrong(base):
    np, torch = pytest.importorskip("numpy"), pytest.importorskip("torch")
    wrong = [
        (IndexError, "7 is not on axis 1, which has the length 7", (0, 7)),
        (IndexError, "-8 is not on axis 1", (0, [0, -8])),
        (IndexError, "too large", 1 << 64),
        (IndexError, "too large", ([1, 1 << 64],)),
        (IndexError, "too large", np.array([1 << 63], dtype="u8")),
        (IndexError, "too large", np.uint64(1 << 63)),
        (IndexError, "-9223372036854775808 is not on axis 0", -(1 << 63)),
        (IndexError, "one ellipsis", (..., ...)),
        (IndexError, "has 4 axes, and the array has 3", (0, 0, 0, 0)),
        (IndexError, "has 4 axes", (0, 0, ..., 0, 0)),
        (IndexError, "one axis, and not 2", np.zeros((2, 2), int)),
        (IndexError, "one axis, and not 3", np.zeros((7, 7, 7), bool)),
        (IndexError, "mask for axis 0 has 2 entries, and the axis has 7", [True, False]),
        (ValueError, "backwards", slice(None, None, -1)),
        (ValueError, "zero", slice(None, None, 0)),
        (TypeError, "numbers, slices, and lists", None),
        (TypeError, "numbers, slices, and lists", True),
        (TypeError, "numbers, slices, and lists", np.True_),
        (TypeError, "numbers, slices, and lists", torch.tensor(True)),
        (TypeError, "numbers, slices, and lists", "a"),
        (TypeError, "numbers, slices, and lists", 1.0),
        (TypeError, "numbers, slices, and lists", [1.5]),
        (TypeError, "numbers, slices, and lists", [1, True]),
        (TypeError, "numbers, slices, and lists", [True, 1]),
        (TypeError, "numbers, slices, and lists", [[1, 2]]),
        (TypeError, "numbers, slices, and lists", {1: 2}),
        (TypeError, "numbers, slices, and lists", np.array(["a"])),
        (TypeError, "whole numbers or booleans, and not float32", torch.ones(2)),
        (TypeError, "numbers, slices, and lists", np.float64(1)),
        (TypeError, "numbers, slices, and lists", torch.tensor(1.0)),
    ]
    for kind, why, key in wrong:
        with pytest.raises(kind, match=why):
            base.picks(key, [7, 7, 7])
    with pytest.raises(IndexError, match="only numbers in front"):
        base.select((slice(None), [1]), [7, 7])
    # A file can say that it has more places than there are numbers for.
    for key in slice(None), 1 << 62, [1 << 62]:
        if isinstance(key, slice):
            with pytest.raises(IndexError, match="too long"):
                base.picks(key, [(1 << 64) - 1])
        else:
            assert base.picks((-1, key), [(1 << 64) - 1] * 2) == [(1 << 64) - 2, key]


def test_boxes_of_the_same_size(base, library, module):
    np = pytest.importorskip("numpy")
    numbers = np.arange(7 * 5 * 6 * 2).reshape(7, 5, 6, 2)
    starts = [[0, 3, 1], [6, 0, 2], [-1, 2, 0], [0, 3, 1]]
    wanted = np.stack([numbers[a, b : b + 2, c : c + 4] for a, b, c in starts])
    of_tensors = [module.asarray(row) for row in starts]
    for some in starts, [tuple(row) for row in starts], module.asarray(starts), of_tensors, np.array(starts, ">i4"):
        np.testing.assert_array_equal(of_boxes(numbers, base.crops(some, [2, 4], numbers.shape)), wanted)
    # A plain list is about the first axis.
    for some in [1, 5], module.asarray([1, 5]), [[1], [5]]:
        found = of_boxes(numbers, base.crops(some, [2], numbers.shape))
        np.testing.assert_array_equal(found, np.stack([numbers[1:3], numbers[5:7]]))
    np.testing.assert_array_equal(of_boxes(numbers, base.crops([1, -5], [], numbers.shape)), numbers[[1, 2]])
    for none in [], module.asarray([]), module.zeros((0, 2), dtype=module.int32):
        assert base.crops(none, [2, 4], numbers.shape) == ([], [0, 2, 4, 6, 2])
    assert base.crops(module.zeros((0, 3), dtype=module.int32), [2], numbers.shape) == ([], [0, 2, 2])
    wrong = [
        (IndexError, "a box from 6 on with the length 2 leaves axis 0, which has the length 7", [6], [2]),
        (IndexError, "a box from -1 on", [-1], [2]),
        (IndexError, "a box from 1 on", [1], [(1 << 63) - 1]),
        (IndexError, "7 is not on axis 0", [[7, 1]], [2]),
        (ValueError, "a size of 2 do not fit an array with 4 axes", [1, 2], [2, 2]),
        (ValueError, "a start on 5 axes", [[0] * 5], [2]),
        (ValueError, "a start on 0 axes", [], []),
        (ValueError, "same length", [[1, 2], [1]], [2]),
        (ValueError, "a row for each box", np.zeros((1, 1, 1), int), [2]),
        (TypeError, "numbers", [True, False], [2]),
        (TypeError, "numbers", [[True], [False]], [2]),
        (TypeError, "numbers", np.zeros((2, 1), bool), [2]),
        (TypeError, "numbers", [[[1]]], [2]),
        (TypeError, "float", np.ones((2, 1)), [2]),
        (TypeError, "numbers", 3, [2]),
    ]
    endless = []
    endless.append(endless)
    for kind, why, some, size in [*wrong, (TypeError, "numbers", endless, [2])]:
        with pytest.raises(kind, match=why):
            base.crops(some, size, numbers.shape)


# ---- where tensors go ----


def test_the_cpu_is_where_they_are_made(base, library, module, wide):
    if library == "numpy":
        with pytest.raises(TypeError, match="device is for tensors of PyTorch and arrays of JAX"):
            base.names("numpy", "cpu")
        return
    here = module.device("cpu") if library == "torch" else module.zeros(1).devices().pop()
    for device in None, "cpu", here:
        assert base.names(library, device) == (library, None)
        [one, none] = base.delivered([[3, 5], [0]], "float64", library, device)
        assert (one.shape, none.shape) == ((3, 5), (0,)) and address(one) % 64 == 0
        assert base.seen(one)[3] == counted(120, "float64")
    # Another library is on the CPU, and another device has the same library.
    assert base.names(library, None, "numpy") == ("numpy", None)
    assert base.names("numpy", None, library, "cpu") == (library, None)


def test_a_device_of_pytorch(base):
    torch = pytest.importorskip("torch")
    # This one has no numbers, but knows everything else about them.
    for device in "meta", torch.device("meta"):
        [one] = base.delivered([[3, 5]], "int16", "torch", device)
        assert (one.device.type, one.shape, one.dtype) == ("meta", (3, 5), torch.int16)
    assert base.names("torch", "cuda:1") == ("torch", "cuda:1") == base.names(*base.names("torch", "cuda:1"))
    assert base.names("torch", torch.device("mps")) == ("torch", "mps")
    assert base.names("torch", "cuda", None, "cpu") == base.names("torch", "cuda", "torch") == ("torch", None)
    assert base.names("torch", "cuda", "jax") == ("jax", None)
    with pytest.raises(RuntimeError, match="nowhere"):
        base.names("torch", "nowhere")


def test_a_mac_has_no_gpu_with_64_bits(base):
    """One can ask before a long read, also where there is no such GPU."""
    torch = pytest.importorskip("torch")
    for dtype, other in ("float64", "float32"), ("complex128", "complex64"):
        with pytest.raises(TypeError, match=f"no {dtype}. Ask for {other}"):
            base.check(dtype, "torch", "mps")
        with pytest.raises(TypeError, match=f"no {dtype}. Ask for {other}"):
            base.delivered([[3]], dtype, "torch", "mps")
        for device in None, "cpu", "cuda":
            base.check(dtype, "torch", device)
    for dtype in "int64", "uint64", "float32", "bfloat16", "bool":
        base.check(dtype, "torch", "mps")
    if torch.backends.mps.is_available():
        for dtype in "int64", "float32", "bfloat16", "complex64":
            [one] = base.delivered([[3, 5]], dtype, "torch", "mps")
            assert one.device.type == "mps" and base.seen(one, fetch=True)[3] == counted(15 * size_of(dtype), dtype)


def test_other_libraries_have_no_such_numbers_either(base):
    pytest.importorskip("jax")
    for dtype in DTYPES:
        if dtype in ("int64", "uint64", "float64", "complex128"):
            with pytest.raises(TypeError, match=f"of {dtype}, which changes numbers"):
                base.check(dtype, "jax", None)
        else:
            base.check(dtype, "jax", "cpu")
        base.check(dtype, None, None)
    with pytest.raises(TypeError, match="no bfloat16"):
        base.check("bfloat16", "numpy", None)


# A process of its own, because JAX counts its devices once. Those of the CPU stand for others here.
DEVICES = """
import sys
sys.path.insert(0, sys.argv[1])
import jax, numpy as np
from handoff import delivered, names, picks, seen
from jax.sharding import NamedSharding, PartitionSpec, SingleDeviceSharding

devices = jax.devices()
assert len(devices) == 4
first = np.arange(8 * 3 * 4, dtype="u1").view("i4").reshape(8, 3)
spread = NamedSharding(jax.make_mesh((4,), ("x",)), PartitionSpec("x"))
for device, where in [("cpu:2", {devices[2]}), (devices[3], {devices[3]}), (spread, set(devices)), ("cpu", {devices[0]}),
                      (None, {devices[0]}), (SingleDeviceSharding(devices[1]), {devices[1]})]:
    [one, two] = delivered([[8, 3], [4]], "int32", "jax", device)
    assert one.devices() == two.devices() == where, device
    assert (np.asarray(one) == first).all() and two.shape == (4,)
    # Numbers come from there as well, and so does an index.
    assert seen(one, fetch=True) == ("int32", [8, 3], False, first.tobytes())
    assert picks(one[:, 0] * 0 + 1, [3]) == [[1] * 8]

assert names("jax", devices[2]) == names("jax", "cpu:2") == names(*names("jax", "cpu:2")) == ("jax", "cpu:2")
assert names("jax", devices[0]) == names("jax", "cpu:2", None, "cpu") == ("jax", None)

def error(device):
    try:
        names("jax", device)
    except Exception as error:
        return f"{type(error).__name__}: {error}"

assert "ValueError: there is no device cpu:4, because JAX has 4 of the kind cpu" in error("cpu:4")
assert "ValueError" in error("cpu:x") and "is a kind and maybe a number" in error("cpu:x")
assert "RuntimeError" in error("nowhere") and "nowhere" in error("nowhere")
assert "TypeError: a device of JAX is a name" in error(3) and "and not int" in error(3)
assert "only known in this process" in error(spread)
print("done")
"""


def test_devices_of_jax(base):
    pytest.importorskip("jax")
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=4", "JAX_PLATFORMS": "cpu"}
    command = [sys.executable, "-c", DEVICES, Path(base.__file__).parent]
    done = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False, env=env)
    assert done.stdout == "done\n", done.stderr[-2000:]
