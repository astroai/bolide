"""Problems with known answers, one class per operation. Probes make them, the gate poses them, engines solve them."""

from dataclasses import dataclass

import numpy as np

PADDING = 8  # RL_PADDING in include/bolide.h


@dataclass
class CellBatch:
    """Cells for `rice_cells`. All of them have n_px pixels.

    `data` holds one stream after the other, each followed by at least PADDING bytes. Several cells can share a stream.
    The answers are None when the streams are damaged and no answer is known.
    """

    bytepix: int
    block: int
    n_px: int
    data: np.ndarray  # uint8
    start: np.ndarray  # int64 [n], where the stream of each cell starts in data
    length: np.ndarray  # uint32 [n], bytes in that stream
    bit: np.ndarray  # uint32 [n], state at the start of each cell
    last: np.ndarray  # int32 [n]
    pixels: np.ndarray | None  # int32 [n, n_px]
    end_bit: np.ndarray | None  # uint32 [n]
    end_last: np.ndarray | None  # int32 [n]


@dataclass
class ScaleBatch:
    """Stored integers for `to_float32`."""

    stored: np.ndarray  # int32 [n]
    scale: float
    zero: float
    dither: np.ndarray | None  # float32 [n]
    blank: int
    flags: int  # RL_HAS_BLANK, RL_EXACT_ZERO
    values: np.ndarray  # float32 [n]


@dataclass
class CutoutBatch:
    """Cutouts for `image_cutouts`, all of one size and from one image."""

    path: str
    hdu: int
    corners: np.ndarray  # int64 [n, 2], (y, x) of the lowest pixel of each cutout
    height: int
    width: int
    values: np.ndarray | None  # float32 [n, height, width], None when the file is damaged


def same_bits(a, b):
    """Which elements of two float32 arrays are equal in the sense of the contract: same bits, or both NaN."""
    return (a.view(np.uint32) == b.view(np.uint32)) | (np.isnan(a) & np.isnan(b))
