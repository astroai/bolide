"""Numbers on their way to a GPU. On a computer without one, a stand-in takes its place that is as slow as it may be."""

import contextlib
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bolide import _native

DTYPES = (
    "bool uint8 int8 uint16 int16 uint32 int32 uint64 int64 float16 bfloat16 float32 float64 complex64 complex128"
).split()
MB = 1 << 20


class StandIn:
    """What PyTorch has for a GPU, as far as we use it.

    A copy that nobody has to wait for is only made when somebody waits for an event that comes after it. Until then the
    numbers are wrong, and what is written to the pinned memory too early changes them.
    """

    def __init__(self):
        self.lock, self.waiting, self.done, self.pinned = threading.RLock(), [], 0, 0
        empty = torch.empty
        gpu = self

        class Tensor(torch.Tensor):
            def copy_(self, other, non_blocking=False):
                assert non_blocking and gpu.on.stream == "for copies"
                with gpu.lock:
                    gpu.waiting.append((self.as_subclass(torch.Tensor), other))
                return self

            @property
            def device(self):
                return torch.device("cuda", 0)

            def record_stream(self, stream):
                assert stream == "of the caller"

        class Event:
            until = 0

            def record(self, stream):
                assert stream == "for copies"
                with gpu.lock:
                    self.until = gpu.done + len(gpu.waiting)

            def synchronize(self):
                with gpu.lock:
                    while gpu.done < self.until:
                        to, other = gpu.waiting.pop(0)
                        to.copy_(other)
                        gpu.done += 1

        def make(*shape, device=None, pin_memory=False, **others):
            made = empty(*shape, **others)
            gpu.pinned += pin_memory
            if not str(device).startswith("cuda"):
                return made
            assert gpu.on.stream == "for copies"
            made.view(-1).view(torch.uint8).fill_(1)
            return made.as_subclass(Tensor)

        @contextlib.contextmanager
        def on_stream(stream):
            assert stream == "for copies" and not hasattr(self.on, "stream")
            self.on.stream = stream
            yield
            del self.on.stream

        self.empty, self.Event, self.stream, self.on = make, Event, on_stream, threading.local()


@pytest.fixture
def gpu(monkeypatch):
    if torch.cuda.is_available():
        yield None
        return
    gpu = StandIn()
    monkeypatch.setattr(torch, "empty", gpu.empty)
    monkeypatch.setattr(torch.cuda, "Event", gpu.Event)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "of the caller")
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: "for copies")
    monkeypatch.setattr(torch.cuda, "stream", gpu.stream)
    _native.give_memory_back()
    yield gpu
    _native.give_memory_back()


def bytes_of(tensor):
    if tensor.device.type == "cuda" and torch.cuda.is_available():
        tensor = tensor.cpu()
    return tensor.as_subclass(torch.Tensor).reshape(-1).view(torch.uint8).numpy().tobytes()


def check(there, here):
    assert there.device.type == "cuda"
    assert (there.dtype, there.shape) == (here.dtype, here.shape)
    assert bytes_of(there) == bytes_of(here)


def numbers(dtype, *shape, seed=0):
    """Bytes of any value, as numbers. A truth value is 0 or 1."""
    size = getattr(torch, dtype).itemsize
    values = np.random.default_rng(seed).integers(0, 2 if dtype == "bool" else 256, (*shape, size), np.uint8)
    return torch.from_numpy(values).view(getattr(torch, dtype)).reshape(shape)


@pytest.mark.parametrize("dtype", DTYPES)
def test_numbers_of_every_type_arrive(gpu, dtype):
    size = getattr(torch, dtype).itemsize
    check(_native.send(numbers(dtype, 3, 5 * MB // (3 * size)), "cuda:0"), numbers(dtype, 3, 5 * MB // (3 * size)))


@pytest.mark.parametrize("size", [MB, 4 * MB - 1, 4 * MB, 4 * MB + 1, 12 * MB + 5, 16 * MB, 21 * MB + 3, 70 * MB + 1])
def test_pieces_are_not_filled_again_before_the_gpu_has_them(gpu, size):
    here = numbers("uint8", size + 1)
    check(_native.send(here, "cuda"), here)
    check(_native.send(here[1:], torch.device("cuda", 0)), here[1:])


def write(path, values, compression=None, tile=None, **cards):
    from astropy.io import fits

    if compression is None:
        hdu = fits.PrimaryHDU(values)
    else:
        hdu = fits.CompImageHDU(values, compression_type=compression, tile_shape=tile)
    hdu.header.update(cards)
    hdu.writeto(path)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize(
    "shape, compression, tile",
    [
        ((1500, 2100), None, None),
        ((3_000_001,), None, None),
        ((3, 1100, 900), None, None),
        ((40, 270, 310), None, None),
        ((1500, 2100), "RICE_1", (1, 2100)),
        ((1500, 2100), "GZIP_2", (100, 100)),
        ((3, 1100, 900), "RICE_1", (1, 7, 900)),
        ((8, 700, 600), "RICE_1", (3, 1, 600)),
        ((1100, 1200), "RICE_1", (1100, 1200)),
        ((30, 20), None, None),
        ((0, 20), None, None),
    ],
)
def test_an_image_is_the_same_on_a_gpu(gpu, tmp_path, shape, compression, tile, raw):
    values = np.random.default_rng(1).integers(-3000, 3000, shape, np.int16)
    path = str(tmp_path / "image.fits")
    write(path, values, compression, tile, BSCALE=0.5, BZERO=7.0)
    hdu = int(compression is not None)
    here = _native.read_image(path, hdu, raw=raw)
    if here.nbytes < MB and gpu is not None:
        return
    for _ in range(2):  # from the disk and from memory, as far as the system lets us
        check(_native.read_image(path, hdu, raw=raw, device="cuda"), here)
        check(_native.read_if_image(path, None, raw=raw, device="cuda:0"), here)


@pytest.mark.parametrize("compression", [None, "RICE_1"])
@pytest.mark.parametrize("shape, side", [((1200, 1300), 64), ((1200, 1300), 333), ((3, 700, 800), 100)])
def test_cutouts_are_the_same_on_a_gpu(gpu, tmp_path, shape, side, compression):
    random = np.random.default_rng(2)
    path = str(tmp_path / "image.fits")
    write(path, random.integers(-3000, 3000, shape, np.int16), compression, BSCALE=0.5, BZERO=7.0)
    hdu, (high, wide) = int(compression is not None), shape[-2:]
    for count in (1, 40, 700):
        corners = np.stack([random.integers(0, wide - side, count), random.integers(0, high - side, count)], 1)
        here = _native.read_cutouts(path, hdu, corners, side, side)
        if here.nbytes < MB and gpu is not None:
            continue
        listed = [tuple(corner) for corner in corners.tolist()]
        check(_native.read_cutouts(path, hdu, corners, side, side, device="cuda"), here)
        check(_native.cut_if_there(path, hdu, listed, side, 0, "cuda"), here)
        reader = _native.ImageReader(path, hdu)
        check(reader.read_cutouts(corners, side, side, device="cuda", threads=2), here)


def test_a_reader_sees_a_file_that_has_changed(gpu, tmp_path):
    path = str(tmp_path / "image.fits")
    write(path, np.ones((1500, 1000), np.float32))
    reader = _native.ImageReader(path, 0)
    corners = [(0, 0), (100, 700)]
    check(reader.read_cutouts(corners, 800, 800, device="cuda"), torch.ones(2, 800, 800))
    write(tmp_path / "other.fits", np.full((1500, 1000), 2, np.float32))
    (tmp_path / "image.fits").write_bytes((tmp_path / "other.fits").read_bytes())
    check(reader.read_cutouts(corners, 800, 800, device="cuda"), torch.full((2, 800, 800), 2.0))


def test_the_images_of_many_files(gpu, tmp_path):
    paths, shapes = [], [(1100, 1000), (30, 40), (2300, 1000), (1100, 1001)]
    for i, shape in enumerate(shapes):
        paths.append(str(tmp_path / f"{i}.fits"))
        write(paths[-1], np.random.default_rng(i).normal(size=shape).astype(">f4"))
    there = as_there(gpu, _native.bring_images(paths, 0, "cuda"))
    for tensor, here in zip(there, _native.read_images(paths, 0), strict=True):
        check(tensor, here)
    assert _native.bring_images(paths[1:], 0, "cuda") is None
    assert _native.bring_images(paths, 0, "cpu") is None
    assert _native.bring_images([], 0, "cuda") is None
    with pytest.raises(RuntimeError, match="missing.fits"):
        _native.bring_images([*paths, str(tmp_path / "missing.fits")], 0, "cuda")


def as_there(gpu, tensors):
    """The tensors of a stand-in that are too small for it do not know where they are."""
    if gpu is not None:
        there = next(type(tensor) for tensor in tensors if type(tensor) is not torch.Tensor)
        tensors = [tensor.as_subclass(there) for tensor in tensors]
    return tensors


@pytest.mark.parametrize("compression", [None, "GZIP_2"])
def test_images_side_by_side(gpu, tmp_path, compression):
    """Several images go into one piece of pinned memory, and other ones into several pieces."""
    random, kinds = np.random.default_rng(5), [">f4", ">i2", ">f8", ">u1"]
    shapes = [(700, 500 + 10 * (i % 7)) for i in range(70)]
    shapes[3], shapes[20], shapes[21], shapes[69] = (2100, 1100), (5, 7), (3, 300, 400), (4_000_000,)
    paths = []
    for i, shape in enumerate(shapes):
        paths.append(str(tmp_path / f"{i}.fits"))
        values = random.integers(0, 200, shape).astype(kinds[i % 4])
        tile = (20, *shape[1:]) if len(shape) > 1 else None
        write(
            paths[-1], values, compression if len(shape) > 1 else None, tile, **({"BZERO": 5.0} if i % 4 == 3 else {})
        )
    paths = [path for path, shape in zip(paths, shapes, strict=True) if compression is None or len(shape) > 1]
    hdu = int(compression is not None)
    there = as_there(gpu, _native.bring_images(paths, hdu, "cuda"))
    for tensor, here in zip(there, _native.read_images(paths, hdu), strict=True):
        check(tensor, here)
    # What is wrong with one of them is found even so.
    damaged = tmp_path / "7.fits"
    damaged.write_bytes(damaged.read_bytes()[: 8 * 2880])
    with pytest.raises(RuntimeError, match="7.fits") as error:
        _native.bring_images(paths, hdu, "cuda")
    with pytest.raises(RuntimeError) as other:
        _native.read_images(paths, hdu)
    assert str(error.value) == str(other.value)


def test_images_side_by_side_while_a_program_writes(gpu, tmp_path):
    shape, path, is_done = (900, 1000), tmp_path / "image.fits", threading.Event()
    versions = []
    for value in (1, 2):
        write(tmp_path / f"{value}.fits", np.full(shape, value, np.float32))
        versions.append((tmp_path / f"{value}.fits").read_bytes())
    path.write_bytes(versions[0])

    def change():
        with path.open("r+b", buffering=0) as file:
            while not is_done.is_set():
                for version in versions:
                    file.seek(0)
                    file.write(version)
                    is_done.wait(0.003)

    writer = threading.Thread(target=change)
    writer.start()
    try:
        found = set()
        for _ in range(40):
            for tensor in _native.bring_images([str(path)] * 9, 0, "cuda"):
                values = np.unique(np.frombuffer(bytes_of(tensor), np.float32))
                found.add(tuple(values.tolist()))
    finally:
        is_done.set()
        writer.join()
    assert found == {(1.0,), (2.0,)}


def test_several_threads_at_the_same_time(gpu, tmp_path):
    paths, here = [], []
    for i in range(6):
        paths.append(str(tmp_path / f"{i}.fits"))
        write(paths[-1], np.random.default_rng(i).normal(size=(1200 + 100 * i, 1100)).astype(">f4"))
        here.append(_native.read_image(paths[-1], 0))
    wrong = []

    def read(first):
        for i in range(12):
            at = (first + i) % len(paths)
            there = _native.read_image(paths[at], 0, device="cuda")
            if bytes_of(there) != bytes_of(here[at]):
                wrong.append(at)

    threads = [threading.Thread(target=read, args=(i,)) for i in range(len(paths))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not wrong


def test_the_same_errors_as_without_a_gpu(gpu, tmp_path):
    path = tmp_path / "damaged.fits"
    write(path, np.arange(3_000_000, dtype=np.int32).reshape(1500, 2000), "GZIP_2", (100, 100))
    file = bytearray(path.read_bytes())
    file[len(file) // 2 : len(file) // 2 + 20000] = bytes(20000)
    path.write_bytes(file)
    with pytest.raises(RuntimeError) as here:
        _native.read_image(str(path), 1)
    with pytest.raises(RuntimeError) as there:
        _native.read_image(str(path), 1, device="cuda")
    assert str(here.value) == str(there.value)
    assert _native.read_if_image(str(path), 1, device="cuda") is None
    good = numbers("float32", 2 * MB)
    check(_native.send(good, "cuda"), good)
    assert _native.read_if_image(str(tmp_path / "missing.fits"), 0, device="cuda") is None


def test_other_devices_and_small_tensors_go_the_way_of_pytorch(tmp_path):
    here = numbers("float32", 2 * MB)
    assert _native.send(here, "cpu") is here
    assert _native.send(here, "meta").shape == here.shape
    path = str(tmp_path / "image.fits")
    write(path, np.arange(3_000_000, dtype=np.float32).reshape(1500, 2000))
    there = _native.read_image(path, 0, device="cpu")
    assert torch.equal(there, _native.read_image(path, 0))
    assert _native.read_image(path, 0, device=torch.device("meta")).shape == (1500, 2000)


def test_without_pinned_memory_pytorch_finds_a_way(gpu, monkeypatch):
    if gpu is None:
        pytest.skip("this GPU has pinned memory")

    def none_is_left(*shape, pin_memory=False, **others):
        raise RuntimeError("no memory can stay in its place")

    monkeypatch.setattr(torch, "empty", none_is_left)
    monkeypatch.setattr(torch.Tensor, "to", lambda self, device: (self, device), raising=True)
    here = numbers("float32", 2 * MB)
    assert _native.send(here, "cuda")[1] == "cuda"
