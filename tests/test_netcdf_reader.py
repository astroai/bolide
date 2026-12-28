"""The example for netCDF classic files, compared with netCDF4 and scipy on files that these write, and on damaged ones."""

import io
import multiprocessing
import os
import threading
import time

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
netcdf_file = pytest.importorskip("scipy.io").netcdf_file

OLD = ["i1", "i2", "i4", "f4", "f8", "S1"]
NEW = [*OLD, "u1", "u2", "u4", "i8", "u8"]
KINDS = ["scipy1", "scipy2", "NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"]


@pytest.fixture(scope="module")
def netcdf_reader(load):
    return load("netcdf_reader")


def numbers(random, dtype, shape):
    size = int(np.prod(shape))
    if dtype == "S1":
        return random.integers(65, 90, size, "u1").view("S1").reshape(shape)
    kind = np.dtype(dtype)
    return np.frombuffer(random.bytes(size * kind.itemsize), kind).reshape(shape)


def make(path, kind, seed, only=None):
    """A file with a variable of each type, in shapes with and without records."""
    random = np.random.default_rng(seed)
    types = NEW if kind == "NETCDF3_64BIT_DATA" else OLD
    sides = {"x": int(random.integers(1, 9)), "y": int(random.integers(1, 9)), "z": int(random.integers(1, 40))}
    records = int(random.integers(0, 12))
    # scipy writes a scalar over the second record of the first variable, so its files have none.
    scalars = [] if kind.startswith("scipy") else [()]
    shapes = [*scalars, ("x",), ("y", "z"), ("x", "y", "z"), ("t",), ("t", "x"), ("t", "y", "z")]
    wanted = {}
    if kind.startswith("scipy"):
        file = netcdf_file(path, "w", version=int(kind[-1]))
        names = {"i1": "b", "S1": "c", "i2": "h", "i4": "i", "f4": "f", "f8": "d"}
    else:
        file = netCDF4.Dataset(path, "w", format=kind)
        file.set_auto_maskandscale(False)
        names = {}
    file.createDimension("t", None)
    for name, side in sides.items():
        file.createDimension(name, side)
    file.title = "a title"
    file.numbers = np.array([1, 2, 3], "i4")
    sides["t"] = records
    for dtype in types:
        for dims in shapes:
            if only and (dtype, dims) != only and "t" in dims:
                continue
            name = f"{dtype}_{''.join(dims)}"
            values = numbers(random, dtype, tuple(sides[one] for one in dims))
            variable = file.createVariable(name, names.get(dtype, dtype), dims)
            variable.units = "m"
            variable.factor = np.array([0.5], "f8")
            wanted[name] = (variable, values, dims)
    for variable, values, dims in wanted.values():
        if dims == ():
            variable[...] = values
        elif values.size:
            variable[:] = values
    file.close()
    return {name: (values, dims) for name, (_, values, dims) in wanted.items()}, sides


def same(got, wanted):
    if wanted.dtype == "S1":
        wanted = np.frombuffer(wanted.tobytes(), "u1").reshape(wanted.shape)
    wanted = wanted.astype(wanted.dtype.newbyteorder("="))
    return got.dtype == wanted.dtype and got.shape == wanted.shape and got.tobytes() == wanted.tobytes()


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(8))
def test_same_as_written(netcdf_reader, tmp_path, kind, seed):
    random = np.random.default_rng(seed + 100)
    types = NEW if kind == "NETCDF3_64BIT_DATA" else OLD
    # With a single variable that has records, these are not filled up to four bytes.
    only = (types[seed % len(types)], ("t", "x")) if seed % 2 else None
    path = tmp_path / "a.nc"
    wanted, sides = make(path, kind, seed, only)
    for source in [path, str(path), path.read_bytes(), io.BytesIO(path.read_bytes())]:
        file = netcdf_reader.open(source)
        assert file.dimensions == sides
        assert file.attributes["title"] == "a title"
        assert file.attributes["numbers"].tolist() == [1, 2, 3]
        assert set(file.variables) == set(wanted)
        for name, (values, dims) in wanted.items():
            about = file.variables[name]
            assert about["dimensions"] == dims
            assert about["shape"] == values.shape
            assert about["attributes"]["factor"].tolist() == [0.5]
            assert same(file.read(name), values), name
            for _ in range(4):
                start = [int(random.integers(0, side + 1)) for side in values.shape]
                step = [int(random.integers(1, 4)) for _ in values.shape]
                count = [
                    int(random.integers(0, len(range(first, side, by)) + 1))
                    for first, side, by in zip(start, values.shape, step, strict=True)
                ]
                box = tuple(slice(a, a + n * by, by) for a, n, by in zip(start, count, step, strict=True))
                assert same(file.read(name, start, count, step), values[box]), (name, start, count, step)


def test_judges_agree(netcdf_reader, tmp_path):
    """What netCDF4 and scipy read is what we read, also for files that the other one has written."""
    for kind in KINDS:
        path = tmp_path / f"{kind}.nc"
        wanted, _ = make(path, kind, 5)
        file = netcdf_reader.open(path)
        with netCDF4.Dataset(path) as judge:
            judge.set_auto_maskandscale(False)
            for name in wanted:
                assert same(file.read(name), np.asarray(judge[name][...])), name
        if kind != "NETCDF3_64BIT_DATA":
            with netcdf_file(path, mmap=False) as judge:
                for name in wanted:
                    values = judge.variables[name]
                    assert same(file.read(name), np.asarray(values.data).reshape(values.shape)), name


def test_errors(netcdf_reader, tmp_path):
    make(tmp_path / "a.nc", "scipy1", 1)
    file = netcdf_reader.open(tmp_path / "a.nc")
    for box in [([99], [1]), ([0], [99]), ([0, 0], [1, 1]), ([2**63], [1])]:
        with pytest.raises(ValueError):
            file.read("f4_x", *box)
    with pytest.raises(ValueError):
        file.read("f4_x", step=[0])
    with pytest.raises(ValueError):
        file.read("nothing")
    with pytest.raises(FileNotFoundError):
        netcdf_reader.open(tmp_path / "b.nc")
    with pytest.raises(OSError):
        netcdf_reader.open(b"")


def test_torch(netcdf_reader, tmp_path):
    torch = pytest.importorskip("torch")
    wanted, _ = make(tmp_path / "a.nc", "NETCDF3_64BIT_DATA", 1)
    tensor = netcdf_reader.open(tmp_path / "a.nc").read("f4_xyz", library="torch")
    assert tensor.dtype == torch.float32
    assert same(tensor.numpy(), wanted["f4_xyz"][0])


@pytest.mark.parametrize("kind", ["NETCDF3_CLASSIC", "NETCDF3_64BIT_OFFSET", "NETCDF3_64BIT_DATA"])
def test_damaged(netcdf_reader, tmp_path, kind):
    """An error or an answer, and no panic, which would be a `BaseException`."""
    make(tmp_path / "a.nc", kind, 3)
    good = (tmp_path / "a.nc").read_bytes()
    random = np.random.default_rng(3)
    damaged = [good[:end] for end in range(0, len(good), max(1, len(good) // 500))]
    for _ in range(2500):
        bad = bytearray(good)
        for _ in range(int(random.integers(1, 4))):
            at = int(random.integers(0, 3000 if random.random() < 0.9 else len(bad)))
            bad[at % len(bad)] = int(random.choice([0, 1, 2, 10, 127, 128, 255, random.integers(256)]))
        damaged.append(bytes(bad))
    answers = 0
    for bad in damaged:
        try:
            file = netcdf_reader.open(bad)
            names = list(file.variables)
        except (OSError, NotImplementedError):
            continue
        for name in names[:: max(1, len(names) // 12)]:
            try:
                file.read(name)
                answers += 1
            except (OSError, MemoryError, ValueError):
                pass
    assert answers > 1000


def test_whole_versions(netcdf_reader, tmp_path):
    path = tmp_path / "a.nc"
    versions = []
    for number in range(2):
        with netCDF4.Dataset(path, "w", format="NETCDF3_CLASSIC") as file:
            file.createDimension("x", 1_000_000 + number * 100_000)
            file.createVariable("v", "i4", ("x",))[:] = number
        versions.append(path.read_bytes())
    file = netcdf_reader.open(path)
    done = threading.Event()

    def write():
        with open(path, "r+b", buffering=0) as out:
            while not done.is_set():
                for version in versions:
                    out.seek(0)
                    out.write(version)
                    out.truncate(len(version))
                    time.sleep(0.004)

    writer = threading.Thread(target=write)
    writer.start()
    try:
        for _ in range(100):
            values = file.read("v")
            assert values.min() == values.max()
            assert len(values) == 1_000_000 + int(values[0]) * 100_000
    finally:
        done.set()
        writer.join()


def child(netcdf_reader, path, wanted):
    os._exit(0 if np.array_equal(netcdf_reader.open(path).read("f8_xyz"), wanted) else 1)


def test_fork(netcdf_reader, tmp_path):
    wanted, _ = make(tmp_path / "a.nc", "NETCDF3_CLASSIC", 1)
    values = netcdf_reader.open(tmp_path / "a.nc").read("f8_xyz")
    process = multiprocessing.get_context("fork").Process(target=child, args=(netcdf_reader, tmp_path / "a.nc", values))
    process.start()
    process.join(20)
    assert process.exitcode == 0
