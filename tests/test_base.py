"""Arrays and threads of bolide-base, from Python. PyTorch, JAX and NumPy may each be missing."""

import ctypes
import gc
import os
import subprocess
import sys
import sysconfig
import warnings
from pathlib import Path

import pytest

from most_memory import begin_again, most

DTYPES = (
    "bool uint8 int8 uint16 int16 uint32 int32 uint64 int64 float16 bfloat16 float32 float64 complex64 complex128"
).split()


def size_of(dtype):
    return 1 if dtype == "bool" else int(dtype.lstrip("abcdefilmnopqtux")) // 8


def skip_if_missing(dtype, library):
    if dtype == "bfloat16" and library == "numpy":
        pytest.skip("NumPy has no bfloat16")


def address(tensor):
    for name in "data_ptr", "unsafe_buffer_pointer":
        if hasattr(tensor, name):
            return getattr(tensor, name)()
    return tensor.ctypes.data


def counted(n, dtype):
    return bytes(i & (1 if dtype == "bool" else 255) for i in range(n))


@pytest.mark.parametrize("dtype", DTYPES)
def test_every_type_goes_both_ways_without_a_copy(base, library, module, wide, dtype):
    skip_if_missing(dtype, library)
    tensor = base.counted((3, 5), dtype, library)
    assert tensor.shape == (3, 5) and str(tensor.dtype).removeprefix("torch.") == dtype
    assert address(tensor) % 64 == 0
    expected = counted(15 * size_of(dtype), dtype)
    assert ctypes.string_at(address(tensor), len(expected)) == expected
    assert base.seen(tensor) == (dtype, [3, 5], False, expected)


@pytest.mark.parametrize("dtype", DTYPES)
def test_any_library_takes_an_array_over_later(base, library, module, wide, dtype):
    skip_if_missing(dtype, library)
    array = base.counted((4,), dtype)
    assert (array.shape, array.dtype, array.nbytes) == ((4,), dtype, 4 * size_of(dtype))
    one, two = module.from_dlpack(array), module.from_dlpack(array)
    where = array.address
    del array
    gc.collect()
    assert address(one) == address(two) == where
    assert base.seen(two)[3] == counted(4 * size_of(dtype), dtype)


@pytest.mark.parametrize("shape", [(), (0,), (3, 0, 2), (1,), (2, 1, 2, 1, 2)])
def test_shapes_without_numbers_and_with_many_axes(base, library, module, shape):
    tensor = base.counted(shape, "int16", library)
    assert tuple(tensor.shape) == shape
    assert base.seen(tensor)[:2] == ("int16", list(shape))


def test_the_buffer_protocol(base):
    view = memoryview(base.counted((2, 3), "uint16"))
    assert (view.shape, view.strides, view.format, view.readonly) == ((2, 3), (6, 2), "H", False)
    assert view.tolist() == [[256 * (2 * i + 1) + 2 * i for i in row] for row in ((0, 1, 2), (3, 4, 5))]
    assert bytes(base.counted((5,), "uint8")) == bytes(range(5))
    assert memoryview(base.counted((), "int32")).shape == ()
    with pytest.raises(BufferError, match="bfloat16"):
        memoryview(base.counted((2,), "bfloat16"))


@pytest.mark.parametrize("name", ["int64", "uint64"])
def test_integers_with_64_bits_have_the_type_that_numpy_calls_so(base, name):
    """It has two such types, which are equal, but `isinstance` tells them apart."""
    numpy = pytest.importorskip("numpy")
    assert type(numpy.asarray(base.counted((2,), name))[0]) is getattr(numpy, name)


class Buffer(ctypes.Structure):
    """`Py_buffer`, as C has it."""

    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.c_void_p),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.c_void_p),
        ("internal", ctypes.c_void_p),
    ]


def buffer_of(array, flags):
    """What somebody gets who asks with these flags, or None if that is an error."""
    view, api = Buffer(), ctypes.pythonapi
    try:
        api.PyObject_GetBuffer(ctypes.py_object(array), ctypes.byref(view), flags)
    except (BufferError, ValueError):
        return None
    # Who did not ask for the shape gets bytes, and `ndim` says nothing.
    ndim = view.ndim if flags & 8 else None
    axes = range(view.ndim)
    shape = [view.shape[axis] for axis in axes] if view.shape else None
    # Nobody needs the way to the next number along an axis that has only one.
    strides = [view.strides[i] for i in axes if view.shape[i] > 1] if view.strides and 0 not in shape else None
    found = (view.len, view.itemsize, view.readonly, ndim, view.format, shape, strides)
    api.PyBuffer_Release(ctypes.byref(view))
    return found


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("shape", [(), (3,), (3, 4), (1, 4), (3, 1), (0, 4), (2, 1, 3), (2, 3, 4)])
def test_all_flags_of_the_buffer_protocol_mean_what_numpy_says(base, shape, read_only):
    numpy = pytest.importorskip("numpy")
    ours, theirs = base.counted(shape, "float32", None, read_only), numpy.zeros(shape, "f4")
    theirs.flags.writeable = not read_only
    writable, form, axes = 1, 4, 8
    strides = 0x10 | axes
    orders = [0, axes, strides, 0x20 | strides, 0x40 | strides, 0x80 | strides, 0x100 | strides]
    for flags in (order | more | other for order in orders for more in (0, writable) for other in (0, form)):
        assert buffer_of(ours, flags) == buffer_of(theirs, flags), hex(flags)


def test_an_array_makes_a_copy_for_those_who_want_one(base, library, module):
    if library == "torch" and "copy" not in (module.from_dlpack.__doc__ or ""):
        pytest.skip("this PyTorch does not ask")
    for read_only in (False, True):
        array = base.counted((3, 5), "float32", None, read_only)
        copy = module.from_dlpack(array, copy=True)
        assert address(copy) != array.address and base.seen(copy) == base.seen(array)
        if library != "jax":
            base.count_into(copy)
            assert base.seen(array)[3] == counted(60, "float32") and base.seen(copy)[3] != counted(60, "float32")
    # Those from before DLPack 1.0 get one as well.
    assert base.seen(Carrier(array.__dlpack__(copy=True))) == base.seen(array)


class Carrier:
    def __init__(self, capsule):
        self.capsule = capsule

    def __dlpack__(self, **options):
        return self.capsule


def test_tensors_of_a_later_dlpack_are_refused(base):
    api = ctypes.pythonapi
    api.PyCapsule_GetPointer.restype = ctypes.c_void_p
    capsule = base.counted((3,), "float32").__dlpack__(max_version=(1, 0))
    version = api.PyCapsule_GetPointer(ctypes.py_object(capsule), b"dltensor_versioned")
    # A later minor version has the same struct, and a major one can have any other.
    ctypes.c_uint32.from_address(version + 4).value = 9
    assert base.seen(Carrier(capsule))[1] == [3]
    capsule = base.counted((3,), "float32").__dlpack__(max_version=(1, 0))
    version = api.PyCapsule_GetPointer(ctypes.py_object(capsule), b"dltensor_versioned")
    ctypes.c_uint32.from_address(version).value = 2
    with pytest.raises(BufferError, match="version 2"):
        base.seen(Carrier(capsule))


def test_a_python_without_its_lock_takes_it_back(base):
    """The functions for tensors look at them, and use what they have seen, while nobody else can do anything."""
    if not sysconfig.get_config_var("Py_GIL_DISABLED") or os.environ.get("PYTHON_GIL") == "0":
        pytest.skip("this Python always has its lock, or never")
    assert sys._is_gil_enabled()


def test_read_only_arrays_stay_read_only(base):
    array = base.counted((3,), "int32", None, read_only=True)
    assert memoryview(array).readonly
    with pytest.raises(BufferError):
        array.__dlpack__()  # the old struct cannot say it
    numpy = pytest.importorskip("numpy")
    assert not numpy.asarray(array).flags.writeable and not numpy.from_dlpack(array).flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        base.count_into(numpy.asarray(base.counted((3,), "float32", None, read_only=True)))


def test_libraries_take_read_only_arrays(base, library, module):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tensor = base.counted((3,), "int32", library, read_only=True)
    assert base.seen(tensor)[3] == bytes(range(12))


def test_bytes_of_others_are_shared(base, library, module):
    data = bytes(range(64))
    tensor = base.borrowed(data, 4, "int32", library)
    assert base.seen(tensor) == ("int32", [15], False, data[4:])
    with pytest.raises(ValueError, match="cannot begin"):
        base.borrowed(data, 5, "int32", library)


def test_the_memory_comes_back(base, library, module):
    size = 32 << 20
    ways = (
        lambda: base.counted((size,), "uint8", library),
        lambda: base.counted((size,), "uint8").__dlpack__(),
        lambda: base.counted((size,), "uint8").__dlpack__(max_version=(1, 0)),
        lambda: base.seen(base.counted((size,), "uint8", library))[0],
        lambda: memoryview(base.counted((size,), "uint8"))[0],
    )
    for way in ways:
        way()
    begin_again()
    before = most()
    for _ in range(5):
        for way in ways:
            way()
    assert most() < before + 2 * size


def test_more_axes_than_numpy_has(base):
    numpy = pytest.importorskip("numpy")
    most = 64 if numpy.lib.NumpyVersion(numpy.__version__) >= "2.0.0" else 32
    assert base.counted((1,) * most, "int32", "numpy").shape == (1,) * most
    with pytest.raises(TypeError, match=f"no arrays with {most + 1} axes"):
        base.counted((1,) * (most + 1), "int32", "numpy")


def test_jax_does_not_change_numbers(base):
    pytest.importorskip("jax")
    for dtype in "int64", "uint64", "float64", "complex128":
        with pytest.raises(TypeError, match="changes numbers"):
            base.counted((2,), dtype, "jax")


def test_tensors_to_write_into(base, library, module):
    if library == "jax":
        pytest.skip("arrays of JAX never change")
    tensor = module.zeros((2, 3), dtype=module.float32)
    base.count_into(tensor)
    assert tensor.tolist() == [[1, 2, 3], [4, 5, 6]]
    base.count_into(tensor[:0])
    for wrong, why in (tensor.T, "gaps"), (module.zeros(3, dtype=module.float64), "float64"):
        with pytest.raises(ValueError, match=why):
            base.count_into(wrong)


def test_tensors_with_gaps(base, library, module):
    tensor = module.arange(24, dtype=module.int32).reshape(2, 3, 4)
    for part in tensor[:, 1:, ::2], tensor[1, :, 3], tensor[:0]:
        numbers = memoryview(base.seen(part)[3]).cast("i").tolist() if part.shape[0] else []
        assert numbers == part.reshape(-1).tolist()


def test_signs_that_pytorch_keeps_in_a_flag(base):
    torch = pytest.importorskip("torch")
    numbers = torch.tensor([1 + 2j, 3 - 4j])
    for tensor in (
        numbers.conj(),
        numbers.conj().imag,
        torch._neg_view(torch.ones(3)),
        torch._neg_view(numbers.conj()),
        numbers.imag,
    ):
        assert base.seen(tensor)[3] == tensor.resolve_conj().resolve_neg().contiguous().numpy().tobytes()
    lost = torch._neg_view(torch.ones(3))
    with pytest.raises(ValueError, match="read-only"):
        base.count_into(lost)
    assert lost.tolist() == [-1, -1, -1]


def test_tensors_that_pytorch_keeps(base):
    torch = pytest.importorskip("torch")
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        fake = torch.ones(3)
    tensors = (torch.ones(3, requires_grad=True), torch.eye(3).to_sparse(), torch.ones(3, device="meta"), fake)
    for tensor in tensors:
        with pytest.raises((BufferError, TypeError, RuntimeError)):
            base.seen(tensor)
    kept = torch.nn.Parameter(torch.arange(3.0), requires_grad=False)
    assert base.seen(kept)[3] == kept.numpy().tobytes()


class Elsewhere:
    """A tensor of another library on another device."""

    def __init__(self, numbers):
        self.numbers = numbers

    def __dlpack__(self, *, max_version=None, dl_device=None):
        if dl_device != (1, 0):
            raise BufferError("this is on another device")
        return self.numbers.__dlpack__(max_version=max_version)


def test_a_tensor_from_anywhere(base):
    """There is no GPU here. What PyTorch does not give away has to come in the same way as from one."""
    np, torch = pytest.importorskip("numpy"), pytest.importorskip("torch")
    numbers = np.arange(12, dtype="float32").reshape(3, 4)
    learns = torch.from_numpy(numbers.copy()).requires_grad_()
    for tensor, wanted in (Elsewhere(numbers), numbers), (learns, numbers), (learns[:, 1:], numbers[:, 1:]):
        with pytest.raises(BufferError):
            base.seen(tensor)
        assert base.seen(tensor, fetch=True) == ("float32", list(wanted.shape), False, wanted.tobytes())
    for tensor in Elsewhere(numbers), learns:
        with pytest.raises(ValueError, match="read-only"):
            base.count_into(tensor, fetch=True)
    # Whatever is here already comes without a copy, so somebody can write to it.
    here = torch.zeros(3)
    base.count_into(here, fetch=True)
    assert here.tolist() == [1, 2, 3]
    with pytest.raises(TypeError, match="no tensor"):
        base.seen("abc", fetch=True)
    with pytest.raises((BufferError, NotImplementedError, RuntimeError)):
        base.seen(torch.ones(3, device="meta"), fetch=True)


def test_many_tensors_become_one(base):
    torch = pytest.importorskip("torch")
    if not hasattr(torch.Tensor, "__dlpack_c_exchange_api__"):
        assert base.joined([torch.ones(3)], "torch") is None
        return
    numbers = torch.arange(24)
    for dtype in torch.bool, torch.uint8, torch.int16, torch.bfloat16, torch.float64:
        of_type = numbers.to(dtype)
        rows = [of_type[:3], of_type[:0], of_type[4:5], of_type[20:2], of_type[3::4], of_type.reshape(4, 6)[:, 1]]
        rows += [torch.ones(2, requires_grad=True).to(dtype)]
        values, starts = base.joined(rows, "torch")
        assert values.dtype == dtype and values.equal(torch.cat(rows))
        assert starts.tolist() == [0, *torch.tensor([len(row) for row in rows]).cumsum(0).tolist()]
    values, starts = base.joined([numbers[:0]], "torch")
    assert (values.tolist(), values.dtype, starts.tolist()) == ([], torch.int64, [0, 0])
    one = torch.ones(2)
    for other in (
        [],
        [1.5],
        [one, [1.5]],
        [one, numbers],
        [one, one[None]],
        [one, torch.tensor(1.0)],
        [one, one.to_sparse()],
        [one, one.to("meta")],
        [one, torch._neg_view(one)],
        [torch.nn.Parameter(one)],
        [torch.tensor([1j]).conj()],
    ):
        assert base.joined(other, "torch") is None


def test_arrays_of_numpy_that_others_do_not_have(base):
    numpy = pytest.importorskip("numpy")
    big = numpy.arange(5, dtype=">i4")
    assert base.seen(big) == ("int32", [5], True, big.tobytes())
    assert base.seen(big[::-1])[3] == big[::-1].tobytes()
    assert base.seen(numpy.zeros((2, 2), "F", order="F"))[:2] == ("complex64", [2, 2])
    for wrong in numpy.zeros(2, "U3"), numpy.zeros(2, "O"), numpy.zeros(2, "i4,f8"), "text", None:
        with pytest.raises(TypeError):
            base.seen(wrong)


def test_reading_a_file_in_parts(base, library, tmp_path):
    data = os.urandom((5 << 20) + 2)
    (tmp_path / "file").write_bytes(data)
    assert base.seen(base.read(tmp_path / "file", library)) == ("int16", [len(data) // 2], False, data)
    with pytest.raises(FileNotFoundError, match="nothing"):
        base.read(tmp_path / "nothing", library)


def test_errors_are_those_of_python(base):
    kinds = {
        "argument": ValueError,
        "file": OSError,
        "missing": FileNotFoundError,
        "unsupported": NotImplementedError,
        "memory": MemoryError,
        "internal": RuntimeError,
    }
    for kind, error in kinds.items():
        with pytest.raises(error, match="why"):
            base.fail(kind)
    with pytest.raises(MemoryError):
        base.counted((1 << 40, 1 << 40), "int8")


@pytest.mark.skipif(not hasattr(os, "fork"), reason="this system has no fork")
def test_a_child_process_has_threads_of_its_own(base):
    code = """
import os, sys
sys.path.insert(0, sys.argv[1])
import handoff
handoff.set_pool(4)
assert handoff.use_pool(100, 4) == (4, 4)
for _ in range(20):
    child = os.fork()
    if child == 0:
        os._exit(0 if handoff.use_pool(100, 4) == (4, 4) else 1)
    code = os.waitstatus_to_exitcode(os.waitpid(child, 0)[1])
    assert code == 0, code
assert handoff.use_pool(100, 2) == (2, 4)
"""
    folder = Path(base.__file__).parent
    subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(folder)], check=True, timeout=60)


@pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity") or len(os.sched_getaffinity(0)) < 2, reason="needs Linux and two cores"
)
@pytest.mark.parametrize("mode", ["RTLD_LOCAL", "RTLD_GLOBAL"])
@pytest.mark.parametrize("name, value", [("OMP_PROC_BIND", "close"), ("OMP_PLACES", "cores")])
def test_openmp_binds_only_its_own_threads(base, mode, name, value):
    # PyTorch for x86-64 loads its OpenMP for all to see, and the one for ARM does not.
    code = """
import ctypes, os, sys
sys.path.insert(0, sys.argv[1])
import handoff
all = handoff.processors()
try:
    ctypes.CDLL("libgomp.so.1", mode=getattr(ctypes, sys.argv[2]))
except OSError:
    sys.exit(3)
if len(os.sched_getaffinity(0)) > 1:
    sys.exit(3)
assert handoff.processors() == all, (handoff.processors(), all)
assert handoff.use_pool(200, all) == (all, all)
"""
    command = [sys.executable, "-W", "ignore", "-c", code, str(Path(base.__file__).parent), mode]
    code = subprocess.run(command, env={**os.environ, name: value}, timeout=60).returncode
    if code == 3:
        pytest.skip("there is no OpenMP of GCC that binds the thread that loads it")
    assert code == 0


def test_pytorch_works_without_numpy(base):
    pytest.importorskip("torch")
    code = """
import sys
sys.modules["numpy"] = None
sys.path.insert(0, sys.argv[1])
import handoff
assert handoff.counted((3,), "int8", "torch").tolist() == [0, 1, 2]
assert "jax" not in sys.modules
"""
    folder = Path(base.__file__).parent
    subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(folder)], check=True, timeout=120)
