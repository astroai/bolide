"""Cutouts through `bolide._native`, which looks at the objects of Python itself."""

from pathlib import Path

import pytest

native = pytest.importorskip("bolide._native")
torch = pytest.importorskip("torch")

CORNERS = [(3, 5), (0, 0), (30, 20), (3, 5)]


@pytest.fixture(scope="module")
def pixels():
    return torch.arange(30 * 40, dtype=torch.int16).reshape(30, 40)


@pytest.fixture(scope="module")
def path(tmp_path_factory, pixels):
    texts = ["SIMPLE  = T", "BITPIX  = 16", "NAXIS   = 2", "NAXIS1  = 40", "NAXIS2  = 30", "END"]
    header = "".join(f"{text:80}" for text in texts).ljust(2880).encode()
    path = tmp_path_factory.mktemp("cutouts") / "image.fits"
    big = pixels.reshape(-1, 1).view(torch.uint8).flip(1).flatten()
    path.write_bytes((header + bytes(big.tolist())).ljust(3 * 2880, b"\0"))
    return str(path)


def expected(pixels, height, width):
    return torch.stack([pixels[y : y + height, x : x + width] for x, y in CORNERS])


@pytest.mark.parametrize("give", [list, torch.tensor], ids=["list", "tensor"])
def test_corners_are_a_list_or_a_tensor(path, pixels, give):
    want = expected(pixels, 9, 10)
    assert torch.equal(native.read_cutouts(path, 0, give(CORNERS), 10, 9), want)
    reader = native.ImageReader(path, 0)
    assert torch.equal(reader.read_cutouts(give(CORNERS), 10, 9), want)
    out = torch.zeros(want.shape)
    assert native.read_cutouts(path, 0, give(CORNERS), 10, 9, out) is None
    assert torch.equal(out, want.float())


@pytest.mark.parametrize("corners", [[(1, 2, 3)], [(1.5, 2)], [("1", "2")], ["12"], 5, None])
def test_other_corners_are_errors(path, corners):
    with pytest.raises((TypeError, ValueError)):
        native.read_cutouts(path, 0, corners, 4, 4)


def test_the_quick_way_gives_the_same(path, pixels):
    for name, hdu, size in (path, 0, 10), (Path(path), 0, (9, 10)), (path, 0, (10, 10)):
        for threads in (), (None,), (0,), (2,):
            height, width = (size, size) if size == 10 else size
            assert torch.equal(native.cut_if_there(name, hdu, CORNERS, size, *threads), expected(pixels, height, width))


@pytest.mark.parametrize(
    "change",
    [
        {"filename": b"image.fits"},
        {"filename": "not there.fits"},
        {"filename": None},
        {"hdu": 1},
        {"hdu": -1},
        {"hdu": True},
        {"hdu": None},
        {"hdu": 0.0},
        {"corners": []},
        {"corners": tuple(CORNERS)},
        {"corners": [[1, 2]]},
        {"corners": [(1, 2, 3)]},
        {"corners": [(1.0, 2)]},
        {"corners": [(True, 2)]},
        {"corners": [(31, 0)]},
        {"corners": [(0, -1)]},
        {"corners": [(2**70, 0)]},
        {"corners": torch.tensor(CORNERS)},
        {"corners": None},
        {"size": 0},
        {"size": -1},
        {"size": 31},
        {"size": (10, 0)},
        {"size": (9, 10, 11)},
        {"size": [9, 10]},
        {"size": 9.0},
        {"size": 2**70},
        {"threads": -1},
        {"threads": 1.5},
        {"threads": "2"},
    ],
    ids=str,
)
def test_the_quick_way_leaves_what_is_unusual_to_others(path, change):
    asked = {"filename": path, "hdu": 0, "corners": CORNERS, "size": 10, "threads": 1}
    assert native.cut_if_there(**asked) is not None
    assert native.cut_if_there(**{**asked, **change}) is None
