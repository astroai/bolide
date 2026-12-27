"""What tables hold, compared with slow and simple decoders that are written here."""

import threading

import numpy as np
import pytest

from bolide import _native

pa = pytest.importorskip("pyarrow")
torch = pytest.importorskip("torch")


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
