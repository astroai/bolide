"""Headers of new files: what comes first, which of two values wins, and that no text loses its end."""

import random
import re
import sys
import warnings
from pathlib import Path

import pytest

from bolide import _native

torch = pytest.importorskip("torch")

IMAGE = torch.arange(6, dtype=torch.int16).reshape(2, 3)
COLUMNS = {"flux": torch.arange(3.0), "n": torch.arange(3)}
# What the caller wants, with text between the values, and with keywords that follow from the data.
CARDS = [
    ("OBSERVER", "O'Brien", "who was there"),
    ("HISTORY", "bias removed", ""),
    ("EXPTIME", 2.5, "[s]"),
    ("NAXIS1", 77, "of another image"),
    ("", "a blank keyword", ""),
    ("ESO DET ID", "CCD " * 30 + "end", "goes on in more cards"),
    ("COMMENT", "one", ""),
    ("COMMENT", "two", ""),
    ("SEEING", 0.1 + 0.2, ""),
    ("GUIDED", True, "a logical value"),
    ("AIRMASS", None, "nobody knows"),
    ("BIG", 10**25, ""),
]
NAMES = [
    "KEY",
    "EIGHT_CH",
    "ESO DET6",
    "A.B",
    "A LONGER NAME",
    "ESO INS SOMETHING LONGER WL23 NAME",
    "A NAME THAT LEAVES NEARLY NO ROOM FOR TEXT IN ITS OWN CARD",
]


class Hdu:
    """What `write_file` looks at."""

    def __init__(self, data=None, columns=None, header=None, cards=None):
        self.data, self.header, self._cards = data, header, cards
        if columns is not None:
            self._raw_data = columns


def cards_of(path, hdu=0):
    text = _native.read_header_string(str(path), hdu)
    return [text[at : at + 80] for at in range(0, len(text), 80)]


def values_of(path, hdu=0):
    """The value of each keyword, in the order of the file."""
    values = {}
    _native.parse_header(_native.read_header_string(str(path), hdu), tuple, values)
    return {name.removeprefix("HIERARCH "): value for name, value in values.items()}


def write_image(path, algorithm=None, **header):
    _native.write_file(str(path), [Hdu(data=IMAGE, **header)], algorithm=algorithm)


def write_rice(path, **header):
    write_image(path, "RICE_1", **header)


def write_table(path, header=None, cards=None, **options):
    _native.write_table(str(path), COLUMNS, header, cards=cards, **options)


def write_text_table(path, **header):
    write_table(path, ascii=True, **header)


@pytest.mark.parametrize("write", [write_image, write_rice, write_table, write_text_table])
def test_cards_alone_give_the_same_file_as_with_their_values(tmp_path, write):
    values = {name: value for name, value, _ in CARDS if name not in ("", "HISTORY", "COMMENT")}
    write(tmp_path / "both", header=values, cards=CARDS)
    write(tmp_path / "cards", cards=CARDS)
    assert (tmp_path / "both").read_bytes() == (tmp_path / "cards").read_bytes()


@pytest.mark.parametrize("write, hdu", [(write_image, 0), (write_rice, 1), (write_table, 1), (write_text_table, 1)])
def test_values_come_before_the_text(tmp_path, write, hdu):
    write(tmp_path / "file", cards=CARDS)
    names = ["OBSERVER", "EXPTIME", "ESO DET ID", "SEEING", "GUIDED", "AIRMASS", "BIG"]
    assert [name for name in values_of(tmp_path / "file", hdu) if name in names] == names
    cards = [card.rstrip() for card in cards_of(tmp_path / "file", hdu)]
    last = cards.index("BIG     = 10000000000000000000000000")
    texts = ["HISTORY bias removed", "        a blank keyword", "COMMENT one", "COMMENT two"]
    places = [cards.index(text) for text in texts]
    assert last < places[0] and places == sorted(places)


def test_comments_and_numbers(tmp_path):
    write_image(tmp_path / "file", cards=CARDS)
    cards = [card.rstrip() for card in cards_of(tmp_path / "file")]
    assert "OBSERVER= 'O''Brien'           / who was there" in cards
    assert "EXPTIME =                  2.5 / [s]" in cards
    assert "SEEING  =  0.30000000000000004" in cards
    assert "GUIDED  =                    T / a logical value" in cards
    assert "AIRMASS =                      / nobody knows" in cards
    assert "BIG     = 10000000000000000000000000" in cards
    # The image has a size of its own.
    assert sum(card.startswith("NAXIS1 ") for card in cards) == 1
    assert "NAXIS1  =                    3 / length of data axis 1" in cards


def test_a_card_wins_over_the_schema(tmp_path):
    schema = {"flux": {"unit": "Jy"}, "n": {"unit": "count"}}
    cards = [("TUNIT1", "mJy", "of the card"), ("TTYPE2", "other", ""), ("TFORM1", "5A", ""), ("TDISP2", "I5", "")]
    write_table(tmp_path / "file", cards=cards, schema=schema)
    values = values_of(tmp_path / "file", 1)
    assert (values["TUNIT1"], values["TUNIT2"], values["TDISP2"]) == ("mJy", "count", "I5")
    # This would say something else than the data.
    assert values["TFORM1"] == "1E"
    # The name of a column is for the header to say, if it comes with a comment.
    assert values["TTYPE2"] == "other"


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("alphabet", ["abc", "ab &", "a'"])
def test_a_text_of_any_length_comes_back_whole(tmp_path, name, alphabet):
    draw = random.Random(1)
    texts = ["".join(draw.choice(alphabet) for _ in range(length)).rstrip() for length in range(200)]
    path = tmp_path / "file"
    # As the only one with its name in a header, and with a comment for every other one.
    hdus = [Hdu(data=IMAGE, cards=[(name, text, "a comment" * (i % 2))]) for i, text in enumerate(texts)]
    _native.write_file(str(path), hdus)
    for hdu, text in enumerate(texts):
        assert values_of(path, hdu)[name] == text


@pytest.mark.parametrize("name", NAMES)
def test_other_programs_read_the_same_texts(tmp_path, name):
    fits = pytest.importorskip("astropy.io.fits")
    texts = ["x" * length + "'" * 3 + "end" for length in range(0, 150, 7)]
    path = tmp_path / "file"
    _native.write_file(str(path), [Hdu(data=IMAGE, cards=[(name, text, "")]) for text in texts])
    with fits.open(path) as hdus, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert [hdu.header[name] for hdu in hdus] == texts


@pytest.mark.parametrize("value", ["a text", "''", 12, 10**30, 0.1 + 0.2])
def test_a_name_without_room_for_its_value_is_an_error(tmp_path, value):
    path = tmp_path / "file"
    errors = 0
    for length in range(30, 90):
        name = "N" * length
        hdu = Hdu(data=IMAGE, cards=[(name, value, "")])
        try:
            _native.write_file(str(path), [hdu], replace=True)
        except (ValueError, RuntimeError) as error:
            assert name in str(error)
            errors += 1
        else:
            assert values_of(path)[name] == value
    assert 20 < errors < 60


@pytest.mark.skipif(sys.platform != "linux", reason="only Linux counts what a program writes")
def test_data_do_not_move_for_the_checksums(tmp_path):
    def written():
        return int(re.search(r"wchar: (\d+)", Path("/proc/self/io").read_text())[1])

    path, numbers = str(tmp_path / "file"), torch.zeros(300, 300)
    for count in range(36):
        cards = [(f"KEY{i}", i, "") for i in range(count)]
        before = written()
        _native.write_file(path, [Hdu(data=numbers, cards=cards)], checksum=True, replace=True)
        _native.write_table(path, {"flux": numbers}, cards=cards, checksum=True, replace=True)
        assert written() - before < 3 * numbers.nbytes, count
        assert _native.verify_checksums(path, 1) == (1, 1)


@pytest.mark.parametrize("reserve", [0, 1, 30, 40, 1000])
def test_room_for_cards_in_a_stream(tmp_path, reserve):
    """Whoever asks for room can add so many cards later, without moving the pixels."""
    path = tmp_path / "stream.fits"
    stream = _native.ImageStream(str(path), (4, 16), "int16", "RICE_1", reserve=reserve)
    image = torch.arange(64, dtype=torch.int16).reshape(4, 16)
    stream.write(image, 0)
    stream.close()
    text = path.read_bytes()[2880:]
    cards = [text[at : at + 80].rstrip() for at in range(0, len(text), 80)]
    end = cards.index(b"END")
    used = end
    while not cards[used - 1]:  # the blank cards before END are free too
        used -= 1
    room = -(-(end + 1) // 36) * 36 - 1 - used
    assert reserve <= room < reserve + 37
    assert torch.equal(_native.read_image(str(path), 1), image)


def test_more_room_than_a_header_can_have(tmp_path):
    for reserve in (2_000_000, 2**64 - 1):
        with pytest.raises(RuntimeError, match="more than 1048572 cards"):
            _native.ImageStream(str(tmp_path / "stream.fits"), (4, 16), "int16", "RICE_1", reserve=reserve)
        assert not list(tmp_path.iterdir())
