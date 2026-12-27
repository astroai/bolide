"""What a training loader does with its samples: a stack of tensors, some rows of a table, and rows as tensors of their own."""

import pytest

from bolide import _native

torch = pytest.importorskip("torch")

KINDS = [
    *(torch.bool, torch.uint8, torch.int8, torch.int16, torch.uint16, torch.int32, torch.uint32, torch.int64),
    *(torch.uint64, torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.complex64, torch.complex128),
]
# One of each size.
SIZES = [torch.bool, torch.uint16, torch.float32, torch.int64, torch.complex128]


@pytest.fixture(params=[1, 4])
def threads(request):
    before = _native.threads()
    _native.set_threads(request.param)
    yield request.param
    _native.set_threads(before)


def numbers(dtype, *shape, seed=5):
    """Any bytes, but only those that this type has."""
    size = torch.empty(0, dtype=dtype).element_size()
    draw = torch.Generator().manual_seed(seed)
    high = 2 if dtype is torch.bool else 256
    return torch.randint(0, high, (*shape[:-1], shape[-1] * size), dtype=torch.uint8, generator=draw).view(dtype)


def check(one, other):
    assert (one.dtype, one.shape) == (other.dtype, other.shape)
    if one.numel():
        assert torch.equal(*(x.contiguous().reshape(-1).view(torch.uint8) for x in (one, other)))


def is_alone(tensor):
    """No other tensor has any of its memory, as far as PyTorch knows."""
    return tensor.untyped_storage().nbytes() == tensor.nbytes and tensor.storage_offset() == 0


@pytest.mark.parametrize("dtype", KINDS)
def test_a_stack_has_all_tensors(threads, dtype):
    whole = numbers(dtype, 9, 70, 340)
    ways = {
        "alone": [one.clone() for one in whole],
        "parts of one": list(whole),
        "rows with gaps": [one[:, 5:300] for one in whole],
        "all with gaps": [one[3:60, 7::3] for one in whole],
        "other order": [one.T for one in whole],
        "mixed": [one[:, 9:320] if i % 2 else one[:, 9:320].clone() for i, one in enumerate(whole)],
        "repeated": [one[:1].expand(70, 340) for one in whole],
        "a cube": [one.reshape(7, 10, 340)[:, 2:9] for one in whole],
        "twice the same": [whole[0], whole[0], *whole],
    }
    for name, tensors in ways.items():
        # Small ones are left to PyTorch.
        tensors = tensors * (1 + (300 << 10) // sum(one.nbytes for one in tensors))
        made = _native.stack_tensors(tensors)
        assert made is not None and made.is_contiguous(), name
        check(made, torch.stack(tensors))


@pytest.mark.parametrize("count", [1, 2, 5])
@pytest.mark.parametrize("side", [257, 1021, 1448])
def test_a_large_stack(threads, count, side):
    whole = torch.arange(count * side * side, dtype=torch.float32).reshape(count, side, side)
    check(_native.stack_tensors(list(whole)), whole)
    check(_native.stack_tensors([one[:, 1:] for one in whole]), whole[:, :, 1:])


def test_a_stack_in_the_memory_of_the_caller():
    whole = numbers(torch.float32, 8, 100, 200)
    asked = []

    def shared(shape, dtype):
        asked.append((shape, dtype, torch.empty(shape, dtype=getattr(torch, dtype)).share_memory_()))
        return asked[-1][2]

    for tensors in (list(whole), [one[2:, 3:] for one in whole]):
        made = _native.stack_tensors(tensors, shared)
        shape, dtype, room = asked.pop()
        assert made is room and made.is_shared() and not asked
        assert (shape, dtype) == ((8, *tensors[0].shape), "float32") and type(shape) is tuple
        check(made, torch.stack(tensors))
    check(_native.stack_tensors(list(whole), lambda shape, dtype: None), whole)
    for shape, dtype in (((8, 100, 100), "float32"), ((8, 100, 200), "int32"), ((160000,), "float32")):
        with pytest.raises(ValueError, match="room has to give float32"):
            _native.stack_tensors(list(whole), lambda *_, a=shape, b=dtype: torch.empty(a, dtype=getattr(torch, b)))
    with pytest.raises(ZeroDivisionError):
        _native.stack_tensors(list(whole), lambda *_: 1 / 0)


def test_stacks_that_are_left_to_pytorch():
    whole = numbers(torch.float32, 8, 100, 200)
    good = list(whole)
    assert _native.stack_tensors(good) is not None
    complex_ = list(numbers(torch.complex64, 8, 100, 200))
    assert _native.stack_tensors(complex_) is not None
    learns = whole.clone().requires_grad_()
    others = {
        "none": [],
        "few": good[:1],
        "small": list(numbers(torch.float32, 800, 30)),
        "other shape": [*good, good[0][1:]],
        "other number of axes": [*good, good[0][None]],
        "other type": [*good, good[0].double()],
        "same size, other type": [*good, good[0].view(torch.int32)],
        "gradient": [*good, learns[0]],
        "parameter": [*good, torch.nn.Parameter(good[0])],
        "a list": [*good, good[0].tolist()],
        "NumPy": [*good, good[0].numpy()],
        "no memory": [*good, good[0].to("meta")],
        "sparse": [*good, good[0].to_sparse()],
        "conjugate": [*complex_, complex_[0].conj()],
        "negative": [*good, complex_[0].conj().imag],
        "no numbers": [good[0][:0]] * 9,
    }
    for name, tensors in others.items():
        assert _native.stack_tensors(tensors) is None, name


@pytest.mark.parametrize("dtype", SIZES)
def test_some_rows_of_a_table(threads, dtype):
    count = 5000
    columns = [
        numbers(dtype, count, 1)[:, 0].clone(),
        numbers(dtype, count, 2)[:, 1],
        numbers(dtype, 2 * count, 3)[::2],
        numbers(dtype, count, 2 * 40).reshape(count, 2, 40),
        numbers(dtype, count, 1).expand(count, 1),
        numbers(dtype, count, 1)[:, :0],
    ]
    draw = torch.Generator().manual_seed(3)
    orders = {
        "random": torch.randint(0, count, (4000,), generator=draw).tolist(),
        "from the end": torch.randint(-count, 0, (300,), generator=draw).tolist(),
        "a run": list(range(700, 4300)),
        "all": list(range(count)),
        "backwards": list(range(count))[::-1],
        "one": [count - 1],
        "the same": [17] * 100,
        "none": [],
    }
    cuts = {"whole": [0, count], "parts": [0, 1, 1200, 1200, 4999, count], "halves": [0, 2500, count]}
    for cut in cuts.values():
        parts = [[column[a:b] for column in columns] for a, b in zip(cut, cut[1:])]
        for name, rows in orders.items():
            found = _native.take_rows(parts, rows)
            assert len(found) == len(columns), name
            for one, column in zip(found, columns):
                assert is_alone(one)
                check(one, column[torch.tensor(rows, dtype=torch.long)])


def test_rows_that_are_not_there():
    column = torch.arange(10)
    for parts in ([[column]], [[column[:4]], [column[4:]]]):
        for row in (10, -11, 1 << 40, -(1 << 40), 1 << 70, -(1 << 70)):
            with pytest.raises(IndexError, match=f"^index {row} out of range for 10 rows$"):
                _native.take_rows(parts, [0, row])
    with pytest.raises(IndexError, match="index 0 out of range for 0 rows"):
        _native.take_rows([[column[:0]]], [0])
    assert _native.take_rows([[column[:0]]], [])[0].shape == (0,)


def test_rows_that_are_left_to_pytorch():
    column, wide = torch.arange(10), torch.arange(60.0).reshape(10, 6)
    assert _native.take_rows([[column, wide]], [1, 2]) is not None
    others = {
        "no parts": [],
        "no columns": [[]],
        "other number of columns": [[column, wide], [column]],
        "columns of other lengths": [[column, wide[:9]]],
        "other shape": [[wide], [wide[:, :5].clone()]],
        "other type": [[wide], [wide.double()]],
        "gaps in the rows": [[wide[:, ::2]]],
        "a single number": [[torch.tensor(1)]],
        "a list": [[column, list(range(10))]],
        "gradient": [[wide.clone().requires_grad_()]],
        "no memory": [[wide.to("meta")]],
        "parameter": [[torch.nn.Parameter(wide)]],
    }
    for name, parts in others.items():
        assert _native.take_rows(parts, [1, 2]) is None, name
    for row in (True, 1.0, "1", None, torch.tensor(1), column.numpy()[1]):
        assert _native.take_rows([[column]], [0, row]) is None


@pytest.mark.parametrize("dtype", KINDS)
def test_rows_as_tensors_of_their_own(dtype):
    whole = numbers(dtype, 50, 3 * 7).reshape(50, 3, 7)
    for tensor in (whole, whole[:, 0, 0].clone(), whole[5:20], whole[:, :0]):
        for first, count in ((0, len(tensor)), (3, 9), (len(tensor), 0), (len(tensor) - 1, 1)):
            rows = _native.split_tensor(tensor, first, count)
            assert type(rows) is list and len(rows) == count
            for i, row in enumerate(rows, first):
                assert is_alone(row)
                check(row, tensor[i])


def test_rows_stay_as_they_are():
    whole = torch.arange(4000.0).reshape(100, 40)
    rows = _native.split_tensor(whole, 0, 100)
    # Work in place on one of them changes no other one, and not the tensor.
    for row in rows[::2]:
        row.zero_()
    assert torch.equal(whole, torch.arange(4000.0).reshape(100, 40))
    kept = rows[7]
    del rows
    others = [_native.split_tensor(whole + i, 0, 100) for i in range(20)]
    assert torch.equal(kept, whole[7]) and torch.equal(others[3][7], whole[7] + 3)


def test_splits_that_are_left_to_pytorch():
    whole = torch.arange(60.0).reshape(10, 6)
    assert len(_native.split_tensor(whole, 0, 10)) == 10
    for first, count in ((0, 11), (11, 0), (10, 1), (5, 6), (1, (1 << 64) - 1)):
        assert _native.split_tensor(whole, first, count) is None
    for tensor in (
        *(whole[:, 1:], whole.T, whole[::2], whole[0, 0], whole.clone().requires_grad_(), whole.to("meta")),
        *(whole.tolist(), torch.nn.Parameter(whole), None),
    ):
        assert _native.split_tensor(tensor, 0, 1) is None
    for first, count in ((-1, 1), (0, -1)):
        with pytest.raises(OverflowError):
            _native.split_tensor(whole, first, count)


def test_images_as_tensors_of_their_own(tmp_path, threads):
    fits = pytest.importorskip("astropy.io.fits")
    paths, images = [], numbers(torch.int16, 9, 30, 40)
    for i, image in enumerate(images):
        hdus = [fits.PrimaryHDU(image.numpy()), fits.CompImageHDU(image.numpy(), compression_type="RICE_1")]
        fits.HDUList(hdus).writeto(tmp_path / f"{i}.fits")
        paths.append(str(tmp_path / f"{i}.fits"))
    for hdu in (0, 1):
        found = _native.read_stack(paths, hdu, apart=True)
        assert type(found) is list and all(is_alone(one) for one in found)
        check(torch.stack(found), images)
        # Nobody asks for room, because it is not for one tensor.
        found[3].zero_()
        check(torch.stack(found[4:]), images[4:])
    both = _native.read_stack(paths, [0, 1], lambda *_: 1 / 0, apart=True)
    check(torch.stack(both), torch.stack([images, images], 1))
    assert _native.read_stack([*paths, "nowhere"], 0, apart=True) is None
    assert _native.read_stack([], 0, apart=True) is None
