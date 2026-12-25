//! Tiles without cells: plain numbers, of which only the wanted ones are read, and tiles that can only be decoded as a
//! whole. `image` calls [`locate`] to find out which bytes a tile needs, and [`read`] once they are there.

use std::io::Read;
use std::ops::Range;

use flate2::bufread::GzDecoder;

use crate::disk::Bytes;
use crate::image::convert;
use crate::kernels::{Kernels, prefetch};
use crate::layout::{Coding, Layout, Tile};
use crate::numbers::{self, Kind};
use crate::plan::Segment;
use crate::{Result, file_error, plio};

/// The rows of a cutout that are on their way to the cache while one is read.
const ROWS_AHEAD: usize = 4;

/// Add the ranges of the file that these segments of a tile need, and return the number of pixels in them.
pub fn locate(layout: &Layout, tile: usize, segments: &[Segment], ranges: &mut Vec<Range<u64>>) -> usize {
    let place = &layout.tiles[tile];
    if let Coding::Plain(kind) = place.coding {
        ranges.extend(segments.iter().map(|segment| plain_range(place, kind, segment)));
        segments.iter().map(|segment| segment.n).sum()
    } else {
        ranges.push(place.range());
        layout.grid.pixels(tile)
    }
}

fn plain_range(tile: &Tile, kind: Kind, segment: &Segment) -> Range<u64> {
    let at = |pixel: usize| tile.start + (pixel * kind.size()) as u64;
    at(segment.pixel)..at(segment.pixel + segment.n)
}

/// Put the values of these segments of a tile into the outputs. `bytes` holds the ranges that `locate` returns.
pub fn read(
    layout: &Layout,
    kernels: &Kernels,
    tile: usize,
    bytes: &Bytes,
    segments: &[Segment],
    outputs: &mut [&mut [f32]],
) -> Result<()> {
    let place = &layout.tiles[tile];
    let pixels = layout.grid.pixels(tile);
    let damaged = || file_error!("tile {tile}: the compressed data are damaged");
    // The output of every segment, together with the number of its first pixel.
    let wanted = segments
        .iter()
        .map(|&Segment { pixel, n, place, at }| (pixel, place, at..at + n));
    match place.coding {
        Coding::Plain(kind) => {
            for (k, (segment, (pixel, i, at))) in segments.iter().zip(wanted).enumerate() {
                // The rows of a cutout are far apart in memory, so the next ones are fetched early.
                if let Some(later) = segments.get(k + ROWS_AHEAD) {
                    prefetch(bytes.get(plain_range(place, kind, later)));
                }
                let stored = bytes.get(plain_range(place, kind, segment));
                write_numbers(layout, kernels, tile, pixel, stored, kind, &mut outputs[i][at]);
            }
        }
        Coding::Gzip { shuffled, floats } => {
            let data = inflate(bytes.get(place.range()), pixels * size_of::<f64>()).ok_or_else(damaged)?;
            // The header does not say how long the numbers are. Old files have 32-bit integers for BITPIX = 16.
            let kind = match (data.len() / pixels, floats) {
                _ if data.len() % pixels != 0 => None,
                (1, false) => Some(Kind::U8),
                (2, false) => Some(Kind::I16),
                (4, false) => Some(Kind::I32),
                (8, false) => Some(Kind::I64),
                (4, true) => Some(Kind::F32),
                (8, true) => Some(Kind::F64),
                _ => None,
            };
            let kind = kind.ok_or_else(damaged)?;
            let mut sorted = Vec::new();
            for (pixel, i, at) in wanted {
                let stored = if shuffled {
                    unshuffle(&data, kind.size(), pixel, at.len(), &mut sorted);
                    &sorted
                } else {
                    &data[pixel * kind.size()..][..at.len() * kind.size()]
                };
                write_numbers(layout, kernels, tile, pixel, stored, kind, &mut outputs[i][at]);
            }
        }
        Coding::Plio => {
            let stored = plio::decode(bytes.get(place.range()), pixels).ok_or_else(damaged)?;
            for (pixel, i, at) in wanted {
                let stored = &stored[pixel..][..at.len()];
                convert(kernels, layout, tile, pixel, stored, &mut outputs[i][at]);
            }
        }
        Coding::Hcompress { wide, smooth } => {
            let (rows, columns) = layout.grid.tile(tile);
            let (height, width) = (rows.len(), columns.len());
            // One box around everything that is wanted.
            let (mut top, mut bottom, mut left, mut right) = (height, 0, width, 0);
            for segment in segments {
                let (y, x) = (segment.pixel / width, segment.pixel % width);
                (top, bottom) = (top.min(y), bottom.max(y + 1));
                (left, right) = (left.min(x), right.max(x + segment.n));
            }
            let stream = bytes.padded(place.range().start, place.range().end);
            let mut stored = vec![0; (bottom - top) * (right - left)];
            let wanted_box = (top..bottom, left..right);
            kernels
                .hcompress_box(stream, (height, width), wanted_box, wide, smooth, &mut stored)
                .ok_or_else(damaged)?;
            for (pixel, i, at) in wanted {
                let first = (pixel / width - top) * (right - left) + pixel % width - left;
                let stored = &stored[first..][..at.len()];
                convert(kernels, layout, tile, pixel, stored, &mut outputs[i][at]);
            }
        }
        Coding::Rice => unreachable!("a tile of cells"),
    }
    Ok(())
}

/// Turn numbers into values. The first one is pixel number `first` of its tile.
fn write_numbers(
    layout: &Layout,
    kernels: &Kernels,
    tile: usize,
    first: usize,
    bytes: &[u8],
    kind: Kind,
    out: &mut [f32],
) {
    let is_dithered = layout.dither.is_some() && matches!(kind, Kind::U8 | Kind::I16 | Kind::I32);
    if !is_dithered {
        return numbers::values(bytes, kind, &layout.tiles[tile].scaling, out);
    }
    let mut stored = vec![0; out.len()];
    numbers::integers(bytes, kind, &mut stored);
    convert(kernels, layout, tile, first, &stored, out);
}

/// Unpack a GZIP file. None means that it is damaged or longer than `most` bytes.
fn inflate(packed: &[u8], most: usize) -> Option<Vec<u8>> {
    // Usually this is enough room, and it keeps small files from asking for much memory.
    let mut data = Vec::with_capacity(most.min(16 * packed.len()) + 1);
    GzDecoder::new(packed)
        .take(most as u64 + 1)
        .read_to_end(&mut data)
        .ok()?;
    (data.len() <= most).then_some(data)
}

/// Collect the bytes of `n` numbers of GZIP_2 from `first` on. All first bytes come first in `data`, then all second
/// ones, and so on.
fn unshuffle(data: &[u8], size: usize, first: usize, n: usize, out: &mut Vec<u8>) {
    out.resize(n * size, 0);
    for (i, bytes) in data.chunks_exact(data.len() / size).enumerate() {
        for (number, &byte) in out.chunks_exact_mut(size).zip(&bytes[first..first + n]) {
            number[i] = byte;
        }
    }
}
