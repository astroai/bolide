"""The programs in examples/ run as their first lines say, and what they print is right."""

import csv
import io
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import bolide
from bolide import core

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
TARGET = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Runs a command in an empty folder, and gives what it prints."""
    here = [str(Path(bolide.__file__).resolve().parents[1]), os.environ.get("PYTHONPATH")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, here)))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # Threads of PyTorch wait long for each other on a busy machine.

    def run(*command, fails=False, folder=tmp_path):
        done = subprocess.run(command, cwd=folder, capture_output=True, text=True, timeout=300)
        assert (done.returncode != 0) == fails, done.stdout + done.stderr
        return done.stderr if fails else done.stdout

    return run


@pytest.fixture
def python(run):
    return lambda name, *arguments: run(sys.executable, EXAMPLES / name, *arguments)


def test_look_at_a_file(python):
    pytest.importorskip("astropy")
    found = python("look_at_a_file.py")
    assert "HDU 1 is an image of shape (800, 800) and type float32." in found and "CRVAL1   150.0" in found
    found = python("look_at_a_file.py", "made-up-sky/field-0.fits", "MASK")
    assert "HDU 2 is an image of shape (800, 800) and type int32." in found
    assert found.endswith("The 64 x 64 pixels from (368, 368) on have the median 0.\n")


def test_cutouts_for_a_catalogue(python, tmp_path, monkeypatch):
    """Each cutout is what its row says, and each object that an image has got one, with the object in its middle."""
    fits = pytest.importorskip("astropy.io.fits")
    monkeypatch.syspath_prepend(EXAMPLES)
    import made_up_sky

    found = python("cutouts_for_a_catalogue.py")
    assert re.match(r"cutouts\.fits: 915 cutouts of 1500 objects\. 93 of them have missing pixels\.\n", found)
    cutouts, table = fits.getdata(tmp_path / "cutouts.fits"), fits.getdata(tmp_path / "cutouts.fits", 1)
    with open(tmp_path / "made-up-sky/catalogue.csv") as file:
        catalogue = np.array([[float(row[name]) for name in ("ra", "dec", "label")] for row in csv.DictReader(file)])
    ra, dec, label = catalogue.T
    assert (table["label"] == label[table["row"]]).all()
    has_it = np.zeros(len(ra), bool)
    for number, centre in enumerate(made_up_sky.CENTRES):
        x, y = made_up_sky.pixels_of(ra, dec, centre)
        has_it |= (np.minimum(x, y) > -0.5) & (np.maximum(x, y) < made_up_sky.SIDE - 0.5)
        path = f"made-up-sky/field-{number}.fits"
        here = table["image"] == path
        pixels = np.pad(fits.getdata(tmp_path / path, "SCI"), 32, constant_values=np.nan)
        for cutout, row in zip(cutouts[here], table[here]):
            assert np.array_equal(cutout, pixels[row["y"] :, row["x"] :][:64, :64], equal_nan=True)
            assert abs(row["y"] - y[row["row"]]) <= 0.5 >= abs(row["x"] - x[row["row"]])
    assert np.array_equal(table["row"], np.flatnonzero(has_it))


@pytest.mark.parametrize("start", ["fork", "spawn"])
def test_train(python, start):
    pytest.importorskip("torch")
    found = python("train.py", "--start", start, "--epochs", "2")
    right = re.findall(r"^epoch \d: (\d+)% of 208 objects are right$", found, re.M)
    assert len(right) == 2 and int(right[-1]) >= 90


def test_train_with_the_list_of_a_catalogue(python, tmp_path):
    """From positions on the sky to a training, on images without masks, with the names that columns often have."""
    pytest.importorskip("torch")
    table = pytest.importorskip("astropy.table").Table
    python("made_up_sky.py")
    sky = table.read(tmp_path / "made-up-sky/catalogue.csv")
    kind = np.array(["STAR", "GALAXY"])[sky["label"]]
    table({"RA": sky["ra"], "DEC": sky["dec"], "CLASS": kind}).write(tmp_path / "catalogue.fits")
    options = *("--hdu", "SCI", "--ra", "RA", "--dec", "DEC", "--keep", "CLASS", "--out", "list.csv"), "catalogue.fits"
    images = [f"made-up-sky/field-{number}.fits" for number in range(3)]
    assert python("cutouts_for_a_catalogue.py", *options, *images) == "list.csv: 915 of 1500 objects\n"
    found = python("train.py", "list.csv", "--hdu", "SCI", "--label", "CLASS")
    right = re.findall(r": (\d+)% of 183 objects are right$", found, re.M)
    assert len(right) == 3 and int(right[-1]) >= 80


def test_whole_image(python, tmp_path, monkeypatch):
    """Its pieces fit together without seams, and nearly all stars of the image are in its table, at their places."""
    torch, fits = pytest.importorskip("torch"), pytest.importorskip("astropy.io.fits")
    monkeypatch.syspath_prepend(EXAMPLES)
    import made_up_sky
    import whole_image

    assert re.fullmatch(r"score\.fits: 800 x 800 pixels\. found\.fits: \d+ rows\n", python("whole_image.py"))
    scores, found = fits.getdata(tmp_path / "score.fits"), fits.getdata(tmp_path / "found.fits")
    with bolide.open(tmp_path / "made-up-sky/whole.fits.fz") as image, torch.no_grad():
        pixels = image.read()
        whole = whole_image.filter_for_stars()((pixels - pixels.median())[None, None])[0, 0].numpy()
    assert fits.getheader(tmp_path / "score.fits")["CRVAL2"] == 2.2
    inner = np.s_[whole_image.MARGIN : -whole_image.MARGIN, whole_image.MARGIN : -whole_image.MARGIN]
    ratios = (scores[inner] / whole[inner])[scores[inner] > 5]  # one over the noise of the image
    assert len(ratios) > 1000 and np.ptp(ratios) < 1e-3

    rng = np.random.default_rng(7)  # as in the example
    rng.normal(size=(800, 800))
    stars = rng.uniform(0, 800, (300, 2))
    places = np.stack(made_up_sky.pixels_of(found["ra"], found["dec"], made_up_sky.CENTRES[0]), axis=1)
    assert np.allclose(places, np.stack((found["x"], found["y"]), axis=1) - 1, atol=1e-3)
    distances = np.linalg.norm(places[:, None] - stars, axis=2)
    assert 280 <= len(found) <= 300 and np.mean(distances.min(axis=1) < 1) > 0.95


def test_numpy_only(python):
    found = python("numpy_only.py")
    assert found == "The mean of 2000 cutouts: 0.47 in the middle, and 0.02 of noise around it\n"


def test_jax_cutouts(python):
    pytest.importorskip("jax")
    found = re.fullmatch(r"225 stars, float64: the largest error is (.*)%\n", python("jax_cutouts.py"))
    assert float(found[1]) < 2


def test_many_cutouts_from_slow_storage(python):
    pytest.importorskip("astropy")
    first, second = (python("many_cutouts_from_slow_storage.py") for _ in range(2))
    assert first.startswith("No index yet: ") and first.endswith(second)
    size, of_one = (
        int(re.search(text, second)[1].replace(",", "")) for text in (r"\n([\d,]+) b", r"pixels: ([\d,]+) b")
    )
    assert of_one < size / 20


@pytest.mark.skipif(shutil.which("cc") is None, reason="there is no C compiler")
def test_cutouts_in_c(run, tmp_path):
    """The commands in its first lines build it, in a folder that looks like the repository after `cargo build`."""
    source = EXAMPLES / "c" / "cutouts.c"
    cargo, build = re.findall(r"^ \*     (cargo .*|cc .*)$", source.read_text(), re.M)
    assert cargo == "cargo build --release"
    (tmp_path / "target" / "release").mkdir(parents=True)
    library = "libbolide.dylib" if platform.system() == "Darwin" else "libbolide.so"
    shutil.copy(core.library()._name, tmp_path / "target" / "release" / library)
    for name in "examples", "include":
        (tmp_path / name).symlink_to(ROOT / name)
    run("sh", "-c", f"{build} -Wall -Wextra -Werror")
    lines = run("./cutouts").splitlines()
    assert lines[0] == "made-up.fits, HDU 0: 2 axes, not compressed"
    assert lines[1:] == [
        "cutout at (0, 0): 4096 pixels with the mean 63",
        "cutout at (100, 200): 4096 pixels with the mean 363",
        "cutout at (280, 380): 400 pixels with the mean 679",
    ]
    assert (
        run("./cutouts", "nothing.fits", fails=True) == "open: nothing.fits: No such file or directory (os error 2)\n"
    )


@pytest.fixture
def cargo(run, monkeypatch):
    if shutil.which("cargo") is None:
        pytest.skip("there is no cargo")
    if platform.system() == "Darwin":  # Python itself has the functions that a module needs, but only once it runs
        monkeypatch.setenv("RUSTFLAGS", "-C link-arg=-undefined -C link-arg=dynamic_lookup")
    return lambda name: run("cargo", "build", "--quiet", "-p", name, folder=ROOT)


def test_look_in_rust(cargo, run):
    cargo("look")
    assert run(TARGET / "debug" / "look").splitlines() == [
        "0 : an image, NAXISn = [30, 20]",
        "  EXPTIME = 90.5",
        "1 CATALOG: a table with 4 rows and 3 columns",
        "pixels: int16 [20, 30], mean 299.500000",
        "column ra: float64 [4], mean 151.500000",
        "column dec: float64 [4], mean 2.500000",
        "column label: int32 [4], mean 1.500000",
    ]


def test_npy_reader(cargo, run, tmp_path, monkeypatch):
    cargo("npy_reader")
    library = "libnpy_reader.dylib" if platform.system() == "Darwin" else "libnpy_reader.so"
    shutil.copy(TARGET / "debug" / library, tmp_path / "npy_reader.abi3.so")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert run(sys.executable, EXAMPLES / "npy_reader" / "try_it.py").splitlines() == [
        "the same numbers: True",
        "whole versions of a file that changes: True",
    ]

    monkeypatch.syspath_prepend(tmp_path)
    import npy_reader

    path = tmp_path / "numbers.npy"
    for numbers in np.arange(24, dtype="i2").reshape(2, 3, 4), np.zeros((0, 5)), np.array(7, "u1"):
        np.save(path, numbers)
        found = npy_reader.read(path)
        assert found.dtype == numbers.dtype and np.array_equal(found, numbers)
    content = io.BytesIO()
    np.save(content, np.arange(6, dtype="f4"))
    content = content.getvalue()
    for size in range(len(content)):
        path.write_bytes(content[:size])
        with pytest.raises(OSError, match="numbers.npy: the"):
            npy_reader.read(path)
    np.save(path, np.zeros(3, "c8"))
    with pytest.raises(NotImplementedError, match="numbers.npy: this reader does not know the type '<c8'"):
        npy_reader.read(path)
    with pytest.raises(FileNotFoundError):
        npy_reader.read(tmp_path / "nothing.npy")
