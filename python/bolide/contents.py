"""What is in a FITS file, for whoever wants to choose an HDU: `bolide.info`, and `bolide info` in a shell."""

from __future__ import annotations

import ctypes
import io
import os
from typing import NamedTuple

from bolide import core

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import IO, Any

KINDS = {"IMAGE": "image", "BINARY_TABLE": "table", "ASCII_TABLE": "ascii table", "RANDOM_GROUPS": "random groups"}


class Hdu(NamedTuple):
    """One HDU of a file.

    number: counted from 0, as `bolide.open` wants it
    name: EXTNAME, or HDUNAME if there is only that, or None
    version: EXTVER, which is 1 in a header without it
    kind: "image", "table", "ascii table", or "random groups"
    shape: the sides of an image, the fastest axis last, and nothing for one without pixels. The rows and columns of a
        table
    type: the type that can hold all values of an image, as in `Image.dtype`. None for other HDUs, and for an image that
        `bolide.open` cannot read
    compression: the codec of a compressed image, such as "RICE_1", or those of the columns of a compressed table, such
        as "GZIP_2, RICE_1". None without compression
    """

    number: int
    name: str | None
    version: int
    kind: str
    shape: tuple[int, ...]
    type: str | None
    compression: str | None

    def __str__(self) -> str:
        """A line for people."""
        name = "" if self.name is None else self.name if self.version == 1 else f"{self.name}, {self.version}"
        if self.kind.endswith("table"):
            what = "{} rows, {} columns".format(*self.shape)
        else:
            what = " x ".join(map(str, self.shape)) or "no pixels"
        return (
            f"{self.number:4}  {name:24} {self.kind:14} {what:24} {self.type or '':8} {self.compression or ''}".rstrip()
        )


def info(path: str | os.PathLike[str] | IO[bytes] | Any) -> list[Hdu]:
    """All HDUs of a file. This reads their headers, and the tables of compressed images.

    path: the name of a FITS file, a file that is open for reading in binary mode, or the bytes of a file, as in
        `bolide.open`. If gzip or bzip2 has packed the whole file, all of it is unpacked once.
    """
    from bolide import _native  # it takes longer to load than `core`, which does not need it

    path = path.getvalue() if isinstance(path, io.BytesIO) else path
    source = core.source_of(path)
    name = source  # for errors
    if isinstance(source, int):
        name, source = str(getattr(path, "name", path)), f"/dev/fd/{source}"  # which every system has for it
    elif not isinstance(source, str):
        source = path if isinstance(path, bytes) else ctypes.string_at(source.address, source.size)
    try:
        with _native.FitsFile(source) as file:
            return [_hdu(file, number) for number in range(file.num_hdus())]
    except (RuntimeError, ValueError) as why:
        if isinstance(source, bytes):
            raise OSError(str(why)) from None
        os.stat(source)  # raises FileNotFoundError or PermissionError
        raise OSError(str(why).replace(source, name)) from None


def _hdu(file, number):
    header, kind = file.header_values(number), KINDS[file.hdu_type(number)]
    name = header.get("EXTNAME") or header.get("HDUNAME")
    dtype = codec = None
    if kind.endswith("table"):
        table = file.table_info(number)
        shape = table["nrows"], len(table["colnames"])
        if header.get("ZTABLE", "").startswith("T"):
            codecs = {header.get(f"ZCTYP{column}") for column in range(1, shape[1] + 1)} - {None}
            codec = ", ".join(sorted(codecs)) or None
    else:
        is_compressed = file.is_compressed_image(number)
        shape = _sides(file, header, number, "ZNAXIS" if is_compressed else "NAXIS")
        codec = header.get("ZCMPTYPE") if is_compressed else None
        shape = () if 0 in shape else shape
        dtype, codec = (file.type_of_values(number) if shape else None) or (None, codec)
    return Hdu(number, name, version(header), kind, shape, dtype, codec)


def _sides(file, header, number, keyword):
    """The sides of an image, also if it has more axes than anybody reads. The header can have up to 999 of them."""
    try:
        return tuple(file.shape(number))
    except RuntimeError:
        return tuple(int(header[f"{keyword}{axis}"]) for axis in range(int(header[keyword]), 0, -1))


def version(header):
    """EXTVER as `bolide.open` understands it, which can have a decimal point."""
    try:
        number = float(header.get("EXTVER", 1))
    except ValueError:
        return 1
    return int(number) if number.is_integer() else 1
