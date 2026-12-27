"""Statistics, stretches and windows of images that are already in memory."""

import math

import pytest

from bolide import _native

torch = pytest.importorskip("torch")

NAN, INF = float("nan"), float("inf")


@pytest.fixture
def image():
    generator = torch.Generator().manual_seed(4)
    image = torch.randn((3, 700, 500), generator=generator)
    image[1, 5, 7], image[2, 0, 0], image[2, -1, -1] = NAN, INF, -INF
    return image


@pytest.fixture(params=[False, True])
def keep(request, image):
    if not request.param:
        return None
    return torch.rand(image.shape, generator=torch.Generator().manual_seed(5)) > 0.3


def without(image, keep):
    """The image with NaN for all that is missing."""
    is_there = image.isfinite() if keep is None else image.isfinite() & keep
    return torch.where(is_there, image, NAN)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_line(image, keep, dtype):
    image = image.to(dtype)
    offset, scale = torch.tensor([0.5, 1.5, -2.0], dtype=dtype).reshape(3, 1, 1), torch.tensor(3.0, dtype=dtype)
    expected = (without(image, keep).clamp(-1.0, 2.0) - offset) / scale
    limits = {"least": torch.tensor(-1.0, dtype=dtype), "most": torch.tensor(2.0, dtype=dtype)}
    found = _native.scaled(image, offset=offset, scale=scale, **limits, keep=keep)
    assert found.dtype == dtype
    assert torch.equal(found.nan_to_num(99.0), expected.nan_to_num(99.0))


def test_a_line_that_is_not_for_these_images(image):
    assert _native.scaled(image.half()) is None
    assert _native.scaled(image, offset=torch.zeros(3, 1, 1, dtype=torch.float64)) is None
    assert _native.scaled(image, offset=torch.zeros(1, 700, 1)) is None
    assert _native.scaled(image, offset=torch.zeros(3, 1, 1), scale=torch.ones(3, 700, 1)) is None
    assert _native.scaled(image[:, ::2]) is None


def test_curves(image, keep):
    wide = without(image, keep).double()
    for curve, numbers, expected in (
        ("root", (), wide.clamp_min(0.0).sqrt()),
        ("arcsinh", (10.0, 2.5), (wide * 10.0).arcsinh() / 2.5),
        ("log", (1000.0, 3.0, 1e-10), (1.0 + 1000.0 * wide.clamp_min(0.0)).log10() / 3.0),
    ):
        found = _native.stretched(image, curve, *numbers, keep=keep)
        torch.testing.assert_close(found, expected.float(), rtol=1.5e-7, atol=0.0, equal_nan=True)
    with pytest.raises(ValueError, match="no curve"):
        _native.stretched(image, "sine")


def test_picked_numbers(image, keep):
    rows = image.reshape(3, -1)
    keep = None if keep is None else keep.reshape(3, -1)
    places = torch.arange(0, rows.shape[1], 3)
    values, counts = _native.picked(rows, places, keep)
    expected = without(rows, keep)[:, places]
    assert torch.equal(values.nan_to_num(99.0), expected.nan_to_num(99.0))
    assert counts == expected.isfinite().sum(-1).tolist()
    for place in (-1, rows.shape[1]):
        with pytest.raises(ValueError, match="no such place"):
            _native.picked(rows, torch.tensor([0, place]))


@pytest.mark.parametrize("dtype", ["int8", "uint8", "int16", "uint16", "int32", "uint32", "int64"])
def test_picked_integers_become_real_numbers(dtype):
    dtype = getattr(torch, dtype)
    limits = torch.iinfo(dtype)
    numbers = torch.tensor([[limits.min, 1, 2, limits.max]], dtype=dtype)
    values, counts = _native.picked(numbers, torch.tensor([3, 0, 1]))
    assert values.dtype == (torch.float64 if dtype == torch.int64 else torch.float32)
    assert values.tolist() == torch.tensor([[limits.max, limits.min, 1]]).to(values.dtype).tolist()
    assert counts == [3]


def test_block_sums(image, keep):
    for block in ((2, 2), (7, 5), (1, 500), (700, 4)):
        shape = (3, 700 // block[0], block[0], 500 // block[1], block[1])
        blocks = without(image, keep).double().reshape(shape)
        sums, counts = _native.block_sums(image, block, keep)
        assert torch.equal(sums, blocks.nansum(dim=(2, 4)).float())
        assert torch.equal(counts, blocks.isfinite().sum(dim=(2, 4)).float())
    for block in ((3, 2), (0, 1), (1400, 1)):
        with pytest.raises(ValueError, match="whole number of blocks"):
            _native.block_sums(image, block)


@pytest.mark.parametrize("dtype", ["bool", "int16", "float16", "float32", "complex64"])
def test_windows(dtype):
    images = (torch.arange(2 * 3 * 40 * 40) % 251).reshape(2, 3, 40, 40).to(getattr(torch, dtype))
    whole, turned = (0, 40, 1), (39, -1, 40)
    found = _native.windows_of(images, [whole, turned], (40, 40))
    assert torch.equal(found[0], images[0])
    assert torch.equal(found[1], images[1].rot90(1, (-2, -1)))
    part = _native.windows_of(images, [(5 * 40 + 7, 40, 1), (0, 40, 1)], (20, 33))
    assert torch.equal(part, torch.stack([images[0, :, 5:25, 7:], images[1, :, :20, :33]]))


def test_windows_outside_of_their_images_are_an_error():
    images = torch.zeros(1, 1, 4, 5)
    for window in ((1, 5, 1), (-1, 5, 1), (0, 5, 2), (0, 2**62, 1), (0, 5, -(2**62))):
        with pytest.raises(ValueError, match="inside of its image"):
            _native.windows_of(images, [window], (4, 5))
    with pytest.raises(ValueError, match="one window"):
        _native.windows_of(images, [], (4, 5))
    assert _native.windows_of(images, [(0, 5, 1)], (0, 5)).shape == (1, 1, 0, 5)


def test_statistics_of_rows(image, keep):
    rows = image.reshape(3, -1)
    keep = None if keep is None else keep.reshape(3, -1)
    known = [row[row.isfinite()] for row in without(rows, keep)]
    least, most = _native.extremes(rows, keep)
    assert least.flatten().tolist() == [row.min().item() for row in known]
    assert most.flatten().tolist() == [row.max().item() for row in known]
    q = [0.0, 0.01, 0.5, 0.999, 1.0]
    found = torch.lerp(*_native.quantile_neighbours(rows, q, keep))
    assert torch.equal(found[..., 0], torch.stack([row.quantile(torch.tensor(q)) for row in known], dim=1))
    centre, deviation = _native.median_and_deviation(rows, keep)
    for i, row in enumerate(known):
        middle = row.quantile(0.5)
        assert centre[i] == middle
        assert deviation[i].item() == pytest.approx(1.4826 * (row - middle).abs().quantile(0.5).item())


def test_statistics_of_an_image(image):
    known = image[image.isfinite()].double()
    bad, least, most, mean, deviation, median = _native.image_statistics(image)
    assert (bad, least, most) == (3, known.min().item(), known.max().item())
    assert mean == pytest.approx(known.mean().item(), rel=1e-12, abs=1e-15)
    assert deviation == pytest.approx(known.std(correction=0).item())
    assert median == pytest.approx(known.quantile(0.5).item())
    assert _native.image_statistics(torch.full((2, 2), NAN)) == (4, None, None, None, None, None)


def test_a_clip_takes_out_what_is_far_away():
    row = torch.cat([torch.randn(10_000, generator=torch.Generator().manual_seed(1)), torch.tensor([50.0, -80.0, NAN])])
    keep = row.isfinite()[None]
    mean = _native.clip_by_deviation(row[None], keep, 5.0, 5)
    assert keep[0, -3:].tolist() == [False, False, False]
    assert keep[0, :-3].all()
    assert mean.item() == pytest.approx(row[:-3].double().mean().item(), abs=1e-7)
    filled = _native.kept_or(row[None], keep, mean)
    assert filled[0, -3:].tolist() == [mean.item()] * 3
    assert torch.equal(filled[0, :-3], row[:-3])


def test_room_is_a_tensor_of_its_own():
    one, other = _native.room((3, 4), "float32"), _native.room((3, 4), "float32")
    assert one.shape == (3, 4)
    assert one.dtype == torch.float32
    one.fill_(1.0)
    other.fill_(math.pi)
    assert one.sum() == 12.0


@pytest.mark.parametrize("dtype", ["uint8", "int16", "uint32", "int64", "float32", "float64"])
def test_differences_are_counted(dtype):
    dtype = getattr(torch, dtype)
    numbers = torch.arange(200_000).remainder(120).reshape(2, 1000, 100)
    one = numbers.to(dtype, copy=True)
    numbers[1, 500, 7:20] += 1
    other = numbers.to(dtype)
    assert _native.count_differences(one, other) == 13
    if dtype.is_floating_point:
        one[0, 0, :5] = other[0, 0, :5] = NAN
        assert _native.count_differences(one, other) == 13
        assert _native.count_differences(one, other, absolute=1.5) == 0
        assert _native.count_differences(one, other, relative=0.1) == (other[1, 500, 7:20] < 10).sum()
    assert _native.count_differences(one, other[:1]) is None


def test_differences_between_types_are_counted():
    whole = torch.arange(150_000).remainder(100).reshape(150, 1000)
    kinds = [torch.uint8, torch.int16, torch.uint32, torch.int64, torch.uint64, torch.float32, torch.float64]
    changed = whole.clone()
    changed[140, 3:9] += 1
    for one in kinds:
        for other in kinds:
            assert _native.count_differences(whole.to(one), changed.to(other)) == 6
    # Integers are compared as they are, and others as `float64`.
    large = torch.tensor([2**60, 2**60, -1])
    near = torch.tensor([2**60 + 1, 2**60, 2**64 - 1], dtype=torch.uint64)
    assert _native.count_differences(large, near) == 2
    assert _native.count_differences(large, torch.tensor([2.0**60, 1.0, -1.0], dtype=torch.float32)) == 1
    some = torch.tensor([1.0, NAN, 3.0])
    assert _native.count_differences(some, torch.tensor([1.1, NAN, NAN], dtype=torch.float64), absolute=0.2) == 1
    assert _native.count_differences(some, torch.tensor([1, 2, 4]), relative=0.5) == 1
    assert _native.count_differences(some, some.half()) is None
