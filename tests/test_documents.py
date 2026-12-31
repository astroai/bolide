"""What the pages say is so: their steps are those of the example, the example works, and their links lead somewhere.
And no code names a format, because whoever stands on it may have any."""

import io
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "npy_reader"
PAGES = [ROOT / "README.md", ROOT / "AGENTS.md", *sorted(ROOT.glob("docs/*.md")), *sorted(ROOT.glob("*/**/README.md"))]
PAGES = [page for page in PAGES if "target" not in page.relative_to(ROOT).parts]


def blocks(page, language):
    return re.findall(rf"^```{language}\n(.*?)^```$", page.read_text("utf-8"), re.M | re.S)


def without_code(page):
    return re.sub(r"^```.*?^```", "", page.read_text("utf-8"), flags=re.M | re.S)


def anchors(page):
    """What GitHub calls the headings of a page."""
    headings = re.findall(r"^#+ (.*)$", without_code(page), re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_links_lead_somewhere(page):
    for target in re.findall(r"\]\(([^)\s]+)\)", without_code(page)):
        if target.startswith("https://"):
            continue
        path, _, anchor = target.partition("#")
        there = (page.parent / path).resolve() if path else page
        assert there.exists(), target
        assert not anchor or anchor in anchors(there), target


def test_every_crate_is_on_the_pages():
    crates = {path.parent.name for path in ROOT.glob("crates/*/Cargo.toml")}
    for page in ROOT / "README.md", ROOT / "docs" / "crates.md":
        rows = set(re.findall(r"^\| \[`(bolide-\w+)`\]", page.read_text("utf-8"), re.M))
        assert rows == crates, page


def names_in(crate):
    """What a crate has, one name after the other, as far as a look at its text says it."""
    return set(re.findall(r"\b\w+\b", " ".join(path.read_text("utf-8") for path in crate.glob("src/**/*.rs"))))


@pytest.mark.parametrize("page", ["docs/crates.md", "docs/a-reader-for-your-format.md", "README.md"])
def test_the_names_on_a_page_are_there(page):
    known = set().union(*(names_in(path.parent) for path in ROOT.glob("crates/*/Cargo.toml")))
    calls = re.findall(r"`((?:\w+(?:::|\.))+\w+)(?:\(.*?\))?`", without_code(ROOT / page))
    for call in calls:
        last = re.split(r"::|\.", call)[-1]
        is_file = last in ("rs", "toml", "py", "npy", "md")
        assert is_file or last in known, call


def test_the_steps_to_a_reader_are_those_of_the_examples():
    page = ROOT / "docs" / "a-reader-for-your-format.md"
    code = "".join(path.read_text("utf-8") for path in ROOT.glob("examples/*/src/lib.rs"))
    cargo = (EXAMPLE / "Cargo.toml").read_text("utf-8")
    steps = blocks(page, "rust")
    assert len(steps) >= 5
    for step in steps:
        assert step in code
    for step in blocks(page, "toml"):
        assert step in cargo


# The example.


def saved(numbers):
    content = io.BytesIO()
    np.save(content, numbers)
    return content.getvalue()


@pytest.fixture(scope="module")
def npy_reader(load):
    return load("npy_reader")


def test_the_example_says_what_the_page_says(npy_reader, tmp_path):
    env = {**os.environ, "PYTHONPATH": str(Path(npy_reader.__file__).parent)}
    done = subprocess.run(
        [sys.executable, EXAMPLE / "try_it.py"], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout in blocks(ROOT / "docs" / "a-reader-for-your-format.md", "text")


@pytest.mark.parametrize("way", ["path", "bytes", "file", "address"])
def test_the_example_reads_from_anywhere(npy_reader, tmp_path, way):
    path = tmp_path / "numbers.npy"
    if way == "address":
        pytest.importorskip("fsspec")

    def source(content):
        if way == "bytes":
            return content
        if way == "file":
            return io.BytesIO(content)
        path.write_bytes(content)
        if way == "path":
            return path
        import fsspec

        fsspec.filesystem("memory").pipe("/numbers.npy", content)
        return "memory://numbers.npy"

    many = np.random.default_rng(3).normal(size=(3, 700, 800))
    for numbers in np.arange(24, dtype="i2").reshape(2, 3, 4), np.zeros((0, 5)), np.array(7, "u1"), many:
        found = npy_reader.read(source(saved(numbers)))
        assert found.dtype == numbers.dtype and np.array_equal(found, numbers)

    content = saved(np.arange(6, dtype="f4"))
    for size in range(len(content)):
        with pytest.raises(OSError, match="the file|the server has sent|this is no"):
            npy_reader.read(source(content[:size]))
    with pytest.raises(NotImplementedError, match="this reader does not know the type '<c8'"):
        npy_reader.read(source(saved(np.zeros(3, "c8"))))


def test_the_example_says_what_is_missing(npy_reader, tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing.npy"):
        npy_reader.read(tmp_path / "nothing.npy")
    with pytest.raises(TypeError, match="it takes a path, an address"):
        npy_reader.read(3)
    (tmp_path / "cut.npy").write_bytes(saved(np.zeros(100))[:300])
    for name in ".", "cut.npy", "nothing.npy":  # Each error names its file once.
        with pytest.raises(OSError) as error:
            npy_reader.read(tmp_path / name)
        # Python writes the backslashes of Windows twice.
        assert str(error.value).replace("\\\\", "\\").count(str(tmp_path / name)) == 1


# The core knows no format.

FORMATS = r"""
    FITS HDU HDUs HDF5 h5py netCDF GRIB\d? GeoTIFF TIFF ASDF Parquet Zarr UVFITS UVH5 MeasurementSet
    [Aa]stropy CFITSIO cfitsio fitsio [Cc]asacore rasterio GDAL xarray torchfits torchhdf5 torchvisibility
    telescopes? astronom\w+ galax(?:y|ies) "[^"\s]*\.(?:fits|h5)
""".split()
# What somebody may give for a file, and the libraries that have packed the chunks for the tests of the codecs.
ALLOWED = {
    "bolide-far/src/far.py": {"Zarr"},
    "bolide-far/README.md": {"Zarr"},
    "bolide-codecs/tests/vectors.py": {"h5py"},
    "bolide-codecs/tests/cases.py": {"HDF5"},
}


def test_no_code_names_a_format():
    word = re.compile(rf"(?<![\w.])(?:{'|'.join(FORMATS)})(?!\w)")
    files = [path for path in ROOT.glob("crates/**/*") if path.suffix in (".rs", ".py", ".md", ".toml")]
    assert len(files) > 50
    for path in files:
        name = path.relative_to(ROOT / "crates").as_posix()
        found = set(word.findall(path.read_text("utf-8"))) - ALLOWED.get(name, set())
        assert not found, f"{name} names {found}"
