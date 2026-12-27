"""What tables hold, compared with slow and simple decoders that are written here."""

import itertools
import operator
import subprocess
import sys
import threading

import numpy as np
import pytest

from bolide import _native

pa = pytest.importorskip("pyarrow")
torch = pytest.importorskip("torch")

# The numbers of each format, as they are in a file.
NUMBERS = {"B": "u1", "I": ">i2", "J": ">i4", "K": ">i8", "E": ">f4", "D": ">f8", "C": ">c8", "M": ">c16"}


def card(name, value):
    if isinstance(value, bool):
        text = f"{'T' if value else 'F':>20}"
    elif isinstance(value, str):
        text = f"'{value:8}'"
    else:
        text = f"{value!r:>20}".upper()
    return f"{name:8}= {text}".ljust(80)


def block(data, gap=b"\0"):
    return data + gap * (-len(data) % 2880)


def table(path, columns, rows, heap=b"", *, kind="BINTABLE", row_bytes=None, count=None):
    """A file with a table, opened. A column is a name or None, a format, and the values of cards such as TNULL."""
    cards = [("XTENSION", kind), ("BITPIX", 8), ("NAXIS", 2)]
    cards += [("NAXIS1", len(rows[0]) if row_bytes is None else row_bytes)]
    cards += [("NAXIS2", len(rows) if count is None else count)]
    cards += [("PCOUNT", len(heap)), ("GCOUNT", 1), ("TFIELDS", len(columns))]
    for i, (name, form, more) in enumerate(columns, 1):
        cards += [] if name is None else [(f"TTYPE{i}", name)]
        cards += [(f"TFORM{i}", form), *((f"{key}{i}", value) for key, value in more.items())]
    primary = [("SIMPLE", True), ("BITPIX", 8), ("NAXIS", 0)]
    headers = ("".join(card(*one) for one in some) + "END" for some in (primary, cards))
    primary, header = (block(text.encode(), b" ") for text in headers)
    path.write_bytes(primary + header + block(b"".join(rows) + heap))
    return _native.Table(str(path))


def cut(array):
    """The bytes of each row."""
    return [row.tobytes() for row in array.reshape(len(array), -1)]


def same(found, expected):
    """The same bits, but every NaN is like any other."""
    found, expected = np.asarray(found), np.asarray(expected)
    if (found.shape, found.dtype) != (expected.shape, expected.dtype):
        return False
    if found.dtype.kind == "c":
        found, expected = (x.reshape(-1).view(x.real.dtype) for x in (found, expected))
    return np.array_equal(found, expected, equal_nan=found.dtype.kind == "f")


@pytest.mark.parametrize("letter", ["P", "Q"])
def test_arrays_without_any_bytes_in_the_rows_are_empty(tmp_path, letter):
    descriptors = np.array([[1, 4], [2, 0], [1, 8]], ">i4")
    heap = np.arange(3, dtype=">i4").tobytes()
    columns = [("A", f"0{letter}J(0)", {}), ("B", "PJ(2)", {}), ("C", f"0{letter}E", {}), ("D", f"0{letter}X", {})]
    for chosen in ([0, 1], [1, 2], [0, 1, 2, 3], [0], [2, 3]):
        rows = [row.tobytes() if 1 in chosen else b"" for row in descriptors]
        made = table(tmp_path / "a.fits", [columns[i] for i in chosen], rows, heap)
        names = [columns[i][0] for i in chosen]
        for how, count in (({}, 3), ({"rows": [2, 0]}, 2), ({"start": 1, "stop": 1}, 0)):
            found = made.read(**how)
            assert list(found) == names
            for name in set(names) - {"B"}:
                values, places = found[name]
                assert (values.tolist(), places.tolist()) == ([], [0] * (count + 1))
        arrow = pa.record_batch(made.read_arrow()).to_pydict()
        for name in names:
            assert arrow[name] == ([[1], [0, 1], [2]] if name == "B" else [[], [], []])


def test_integers_with_64_bits_keep_all_digits(tmp_path):
    random = np.random.default_rng(3)
    stored = random.integers(-(2**63), 2**63 - 1, 200, endpoint=True)
    stored[:4] = [2**62 + 1, 2**62 + 2, -(2**63), 7]
    rows = cut(stored.astype(">i8"))
    for scale, zero, null in itertools.product((None, 1.0), (None, 0.0, 2.0**63), (None, 7, int(stored[9]))):
        cards = {"TSCAL": scale, "TZERO": zero, "TNULL": null}
        cards = {key: value for key, value in cards.items() if value is not None}
        made = table(tmp_path / "a.fits", [("ID", "K", cards)], rows)
        offset = 2**63 if zero else 0
        expected = [int(number) + offset for number in stored]
        assert made.read()["ID"].tolist() == expected, cards
        with_nulls = [None if number == null else value for number, value in zip(stored.tolist(), expected)]
        assert pa.record_batch(made.read_arrow())["ID"].to_pylist() == with_nulls
        for row in (0, 1, 2, 3, 9):
            found = made.find(("cmp", "ID", "==", expected[row])).tolist()
            assert found == ([] if stored[row] == null else [row]), cards
    # A column with fewer bits has room for NaN then, which torchfits promises.
    for letter in "BIJ":
        cards = {"TSCAL": 1.0, "TZERO": 0.0, "TNULL": 7}
        rows = cut(np.array([5, 7], NUMBERS[letter]))
        assert same(table(tmp_path / "a.fits", [("A", letter, cards)], rows).read()["A"], np.array([5, np.nan]))


@pytest.mark.parametrize(
    ("written", "read"),
    [
        (["A", None, "B"], ["A", "COL2", "B"]),
        ([None, "COL1"], ["COL1_1", "COL1"]),
        (["", "COL1", "COL1_1"], ["COL1_2", "COL1", "COL1_1"]),
        (["COL2", None], ["COL2", "COL2_1"]),
        (["A", "A", "COL2"], ["A", "COL2_1", "COL2"]),
        (["COL3", "COL3", "COL3", "a"], ["COL3", "COL2", "COL3_1", "a"]),
    ],
)
def test_a_name_in_the_file_leads_to_its_own_column(tmp_path, written, read):
    row = np.arange(len(written), dtype=">i2").tobytes()
    made = table(tmp_path / "a.fits", [(name, "I", {}) for name in written], [row])
    assert made.columns == read
    assert {name: values.tolist() for name, values in made.read().items()} == {name: [i] for i, name in enumerate(read)}
    for i, name in enumerate(read):
        assert made.find(("cmp", name, "==", i)).tolist() == [0]


def test_conditions_with_very_many_parts(tmp_path):
    count = 100_000
    made = table(tmp_path / "a.fits", [("A", "J", {})], cut(np.arange(50, dtype=">i4")))
    parts = [("cmp", "A", "==", 2 * i) for i in range(count)]
    to_the_left, to_the_right, turned = parts[0], parts[0], parts[0]
    for part in parts[1:]:
        to_the_left, to_the_right, turned = ("or", to_the_left, part), ("or", part, to_the_right), ("not", turned)
    even = list(range(0, 50, 2))
    tests = [(to_the_left, even), (to_the_right, even), (turned, list(range(1, 50)))]
    in_memory = {"A": torch.arange(50)}
    found = []

    def work():
        for test, _ in tests:
            found.append(made.find(test).tolist())
            found.append(made.read(where=test)["A"].tolist())
            found.append(_native.matching_rows(in_memory, test).tolist())

    before = threading.stack_size(256 << 10)
    thread = threading.Thread(target=work)
    threading.stack_size(before)
    thread.start()
    thread.join()
    work()
    assert found == [rows for _, rows in tests for _ in range(3)] * 2


def test_conditions_on_tensors_of_every_type():
    kinds = [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.uint8, torch.int8]
    kinds += [torch.int16, torch.uint16, torch.int32, torch.uint32, torch.int64, torch.uint64]
    for kind in kinds:
        numbers = torch.arange(40_000).remainder(120).to(kind)
        is_real = kind.is_floating_point
        if is_real:
            numbers[5::7] = torch.nan
        values = numbers.double()
        for test, holds in (
            (("cmp", "A", ">", 7), values > 7),
            (("cmp", "A", "!=", 7.0), (values != 7) & ~values.isnan()),
            (("not", ("cmp", "A", "<=", 7.5)), values > 7.5),
            (("between", "A", 3, 9, False), (values >= 3) & (values <= 9)),
            (("in", "A", [2, 90.0, 0.5], False), (values == 2) | (values == 90)),
            (("isnull", "A", True), ~values.isnan()),
        ):
            found = _native.matching_rows({"A": numbers}, test)
            assert torch.equal(found, holds.nonzero()[:, 0]), (kind, test)
    truths = torch.tensor([True, False, True])
    assert _native.matching_rows({"A": truths}, ("cmp", "A", "==", False)).tolist() == [1]
    for kind in (torch.complex64, torch.complex128):
        for test in (("cmp", "A", ">", 1), ("isnull", "A", False), ("not", ("in", "A", [1], False))):
            with pytest.raises(ValueError, match="does not support complex column 'A'"):
                _native.matching_rows({"A": torch.ones(3, dtype=kind)}, test)


def test_numbers_that_a_column_cannot_hold(tmp_path):
    """None of its values is equal to them, but each is smaller or larger. All others become the closest one it has."""
    exact = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
    exact |= {"==": operator.eq, "!=": operator.ne}
    largest = {torch.float32: 3.4028234663852886e38, torch.bfloat16: 3.3895313892515355e38, torch.float16: 65504.0}
    for kind, most in largest.items():
        smallest = 2.0**-24 if kind is torch.float16 else torch.finfo(kind).smallest_normal
        numbers = torch.tensor([np.nan, 0.0, smallest, 0.1, 2.5, most, np.inf], dtype=kind)
        numbers = torch.cat([numbers, -numbers])
        values = numbers.tolist()
        beyond = [1.0001 * 2 ** (16 if kind is torch.float16 else 128), 1e39, 1e300, 1e-46, 1e-300]
        for number in [*beyond, *(-x for x in beyond), 0, 2.5, most, np.inf, -np.inf]:
            for sign, holds in exact.items():
                test = ("cmp", "A", sign, number)
                expected = [i for i, value in enumerate(values) if value == value and holds(value, number)]
                assert _native.matching_rows({"A": numbers}, test).tolist() == expected, (kind, test)
        found = _native.matching_rows({"A": numbers}, ("in", "A", [0.1, *beyond], False))
        assert found.tolist() == [3]
        # 65519.9 is still the largest one.
        near = most * (1 + (0.4999 if kind is not torch.float32 else 0.4) * torch.finfo(kind).eps / 2)
        assert _native.matching_rows({"A": numbers}, ("cmp", "A", "==", near)).tolist() == [5]
    made = table(tmp_path / "a.fits", [("A", "E", {})], cut(np.array([1, np.inf, -np.inf], ">f4")))
    assert [made.find(("cmp", "A", sign, 1e39)).tolist() for sign in ("==", ">", "<=")] == [[], [1], [0, 2]]


def test_blanks_at_the_end_of_a_text_do_not_count(tmp_path):
    made = table(tmp_path / "a.fits", [("A", "4A", {})], [b"ab  ", b"ab\0 ", b"abc ", b"    "])
    for text in ("ab", "ab ", "ab      "):
        assert made.find(("cmp", "A", "==", text)).tolist() == [0, 1]
        assert made.find(("in", "A", [text], False)).tolist() == [0, 1]
        assert made.find(("cmp", "A", ">", text)).tolist() == [2]
    assert made.find(("cmp", "A", "==", "ab  "), strip=False).tolist() == [0]
    assert made.find(("cmp", "A", "==", "ab"), strip=False).tolist() == [1]


def test_row_numbers_in_either_order_of_bytes(tmp_path):
    made = table(tmp_path / "a.fits", [("A", "I", {})], cut(np.arange(300, dtype=">i2")))
    for kind in ("<i8", ">i8", ">i4", "<u2"):
        rows = np.array([[299, 0], [7, 0], [256, 0]], kind)[:, 0]
        assert made.read(rows=rows)["A"].tolist() == [299, 7, 256]
        assert made.find(("cmp", "A", ">", 9), rows=rows).tolist() == [299, 256]


def test_scales_are_rounded_once(tmp_path):
    """CFITSIO computes with 64 bits."""
    rows = [f"{text:>14}".encode() for text in ("1.100000E+00", "3.300000E+00", "-7.7")]
    made = table(tmp_path / "a.fits", [("A", "E14.6", {"TBCOL": 1, "TSCAL": 2.0})], rows, kind="TABLE")
    assert made.read()["A"].tolist() == [2.2, 6.6, -15.4]
    random = np.random.default_rng(1)
    for scale, zero, size in ((0.1, 5.0, 100), (1e40, 0.0, 1e-4)):
        numbers = (random.normal(size=4000) * size).astype("f4")
        cells = cut(numbers.astype(">f4").reshape(-1, 2))
        made = table(tmp_path / "a.fits", [("A", "C", {"TSCAL": scale, "TZERO": zero})], cells)
        found = made.read()["A"].numpy().view("f4")
        assert np.isfinite(found).all() and same(found, (numbers.astype("f8") * scale + zero).astype("f4"))


def run_alone(lines, *paths):
    """The lines that a process of its own prints, which has at most 3 GB of memory."""
    start = """
import resource, sys
resource.setrlimit(resource.RLIMIT_AS, (3 << 30, 3 << 30))
from bolide import _native
_native.set_library("numpy")

def outcome(work):
    try:
        return work()
    except (ValueError, RuntimeError) as error:
        return type(error).__name__
"""
    command = [sys.executable, "-c", start + lines, *map(str, paths)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=20)
    assert done.returncode == 0, done.stderr
    return done.stdout.splitlines()


def test_rows_without_any_bytes(tmp_path):
    """A header can say that there are 2^63 - 1 of them. Nobody waits for that, and it takes no memory for each row."""
    lines = """
for path in sys.argv[1:]:
    made = _native.Table(path)
    made.read(columns=[]), made.read(stop=3)
    test = ("cmp", "A", "!=", "x")
    print(made.num_rows, *map(outcome, (made.read, made.read_arrow, lambda: made.find(test))))
"""
    tables = [(tmp_path / f"{form}{count}", form, count) for form in ("0A", "0PJ") for count in (10**10, 2**63 - 1)]
    for path, form, count in tables:
        table(path, [("A", form, {})], [b""], count=count)
    expected = {"0A": "RuntimeError RuntimeError RuntimeError", "0PJ": "RuntimeError RuntimeError ValueError"}
    paths = [path for path, _, _ in tables]
    assert run_alone(lines, *paths) == [f"{count} {expected[form]}" for _, form, count in tables]
    made = table(tmp_path / "a.fits", [("A", "0J", {}), ("B", "0A", {})], [b""], count=10**5)
    assert [values.shape for values in made.read().values()] == [(10**5, 0)] * 2
    assert len(made.find(("cmp", "B", "==", ""))) == 10**5


def test_a_place_that_many_arrays_share(tmp_path):
    """The bytes of the result count, and those of all columns that one call reads."""
    lines = """
for path in sys.argv[1:]:
    made = _native.Table(path)
    size = lambda names: sum(values.nbytes for values, _ in made.read(names).values())
    print(outcome(lambda: size(["A"])), outcome(lambda: size(["A", "B", "C"])))
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20, "GB")
"""
    size, most = 1 << 16, 120 << 20
    kinds = {"PX(1)": (8 * size, {}), "PB(1)": (size, {"TSCAL": 0.5})}
    for form, (count, cards) in kinds.items():
        # Each column has 120 MB in memory, and 15 MB in the file.
        rows = [np.array([[count, 0]] * 3, ">i4").tobytes()] * (most // (8 * size))
        table(tmp_path / form, [(name, form, cards) for name in "ABC"], rows, bytes(size))
    found = run_alone(lines, *(tmp_path / form for form in kinds))
    assert found == [f"{most} RuntimeError"] * 2 + ["0 GB"]
