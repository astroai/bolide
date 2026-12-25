//! Tiles without cells: plain numbers, of which only the wanted ones are read, and tiles that can only be decoded as a
//! whole. `image` calls [`locate`] to find out which bytes a tile needs, and [`read`] once they are there.

use std::io::{BufRead, Read};
use std::ops::Range;

use bzip2::bufread::BzDecoder;
use flate2::bufread::GzDecoder;

use crate::disk::Bytes;
use crate::kernels::{Work, prefetch, with_wide_vectors};
use crate::layout::{Coding, Layout, Tile};
use crate::numbers::{Kind, Request, Type};
use crate::plan::Segment;
use crate::{Result, file_error, plio};

/// The rows of a cutout that are on their way to the cache while one is read, unless they are longer than this.
const ROWS_AHEAD: usize = 4;
const LONG_ROW: u64 = 1 << 12;
/// So many numbers of GZIP_2 are put together at once.
const SHUFFLED_AT_ONCE: usize = 256;

/// Memory for one tile after the other.
#[derive(Default)]
pub struct Room {
    unpacked: Vec<u8>,
    sorted: Vec<u8>,
}

impl Room {
    pub fn size(&self) -> usize {
        self.unpacked.capacity() + self.sorted.capacity()
    }
}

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

/// Put the numbers of these segments of a tile into the outputs. `bytes` holds the ranges that `locate` returns.
pub fn read(
    request: &Request,
    tile: usize,
    bytes: &Bytes,
    segments: &[Segment],
    outputs: &mut [&mut [u8]],
    room: &mut Room,
) -> Result<()> {
    let (layout, size, writer) = (request.layout, request.to.size(), request.writer(tile));
    let place = &layout.tiles[tile];
    let pixels = layout.grid.pixels(tile);
    let damaged = || file_error!("tile {tile}: the compressed data are damaged");
    // Every segment as the number of its first pixel, their number, and its output.
    let wanted = segments
        .iter()
        .map(|&Segment { pixel, n, place, at }| (pixel, n, place, at * size..(at + n) * size));
    match place.coding {
        Coding::Plain(kind) => {
            for (k, (segment, (pixel, _, i, at))) in segments.iter().zip(wanted).enumerate() {
                // The rows of a cutout are far apart in memory, so the next ones are fetched early.
                let later = segments
                    .get(k + ROWS_AHEAD)
                    .map(|later| plain_range(place, kind, later));
                if let Some(later) = later.filter(|later| later.end - later.start <= LONG_ROW) {
                    prefetch(bytes.get(later));
                }
                let stored = bytes.get(plain_range(place, kind, segment));
                writer.bytes(pixel, stored, kind, &mut outputs[i][at])?;
            }
        }
        Coding::Gzip { .. } | Coding::Bzip2(_) => {
            let (packed, data) = (bytes.get(place.range()), &mut room.unpacked);
            let most = pixels * size_of::<f64>();
            match place.coding {
                Coding::Bzip2(kind) => {
                    let stream = with_small_blocks(packed, pixels * kind.size()).ok_or_else(damaged)?;
                    unpack(BzDecoder::new(stream), packed.len(), most, data)
                }
                _ => unpack(GzDecoder::new(packed), packed.len(), most, data),
            }
            .ok_or_else(damaged)?;
            // The header does not say how long the numbers of GZIP are. Old files have 32-bit integers for BITPIX = 16.
            let kind = match (place.coding, data.len() / pixels) {
                _ if data.len() % pixels != 0 => None,
                (Coding::Bzip2(kind), size) => Some(kind).filter(|kind| kind.size() == size),
                (Coding::Gzip { floats: true, .. }, 4) => Some(Kind::F32),
                (Coding::Gzip { floats: true, .. }, 8) => Some(Kind::F64),
                (Coding::Gzip { floats: false, .. }, 1) => Some(Kind::U8),
                (Coding::Gzip { floats: false, .. }, 2) => Some(Kind::I16),
                (Coding::Gzip { floats: false, .. }, 4) => Some(Kind::I32),
                (Coding::Gzip { floats: false, .. }, 8) => Some(Kind::I64),
                _ => None,
            };
            let kind = kind.ok_or_else(damaged)?;
            for (pixel, n, i, at) in wanted {
                let stored = if matches!(place.coding, Coding::Gzip { shuffled: true, .. }) && kind.size() > 1 {
                    unshuffle(data, kind.size(), pixel, n, &mut room.sorted);
                    &room.sorted
                } else {
                    &data[pixel * kind.size()..][..n * kind.size()]
                };
                writer.bytes(pixel, stored, kind, &mut outputs[i][at])?;
            }
        }
        Coding::Plio { shift } => {
            let mut stored = plio::decode(bytes.get(place.range()), pixels).ok_or_else(damaged)?;
            // CFITSIO ignores this shift when it calculates floats, and `Layout::scaling` does what it does instead.
            if !request.to.is_float() && shift != 0 {
                stored
                    .iter_mut()
                    .for_each(|number| *number = number.wrapping_sub(shift));
            }
            for (pixel, n, i, at) in wanted {
                writer.integers(pixel, &stored[pixel..][..n], &mut outputs[i][at])?;
            }
        }
        Coding::Hcompress { wide, smooth } => {
            let (height, width) = layout.grid.as_rows(tile);
            // One box around everything that is wanted.
            let (mut top, mut bottom, mut left, mut right) = (height, 0, width, 0);
            for segment in segments {
                let (y, x) = (segment.pixel / width, segment.pixel % width);
                // A segment with more than one row has whole ones.
                let (rows, end) = ((x + segment.n).div_ceil(width), width.min(x + segment.n));
                (top, bottom) = (top.min(y), bottom.max(y + rows));
                (left, right) = (left.min(x), right.max(end));
            }
            let stream = bytes.padded(place.range().start, place.range().end);
            let mut stored = vec![0; (bottom - top) * (right - left)];
            let wanted_box = (top..bottom, left..right);
            request
                .kernels
                .hcompress_box(stream, (height, width), wanted_box, wide, smooth, &mut stored)
                .ok_or_else(damaged)?;
            if request.to == Type::I16 {
                // The codec can leave the range of the type when it is lossy, and CFITSIO allows it for this type.
                let (least, most) = (i16::MIN.into(), i16::MAX.into());
                stored
                    .iter_mut()
                    .for_each(|number| *number = (*number).clamp(least, most));
            }
            for (pixel, n, i, at) in wanted {
                let first = (pixel / width - top) * (right - left) + pixel % width - left;
                writer.integers(pixel, &stored[first..][..n], &mut outputs[i][at])?;
            }
        }
        Coding::Rice => unreachable!("a tile of cells"),
    }
    Ok(())
}

/// Read all that comes out of `packed` bytes. None means that they are damaged or hold more than `most` bytes.
fn unpack(reader: impl Read, packed: usize, most: usize, data: &mut Vec<u8>) -> Option<()> {
    data.clear();
    // Usually this is enough room, and it keeps small files from asking for much memory.
    data.reserve(most.min(16 * packed) + 1);
    reader.take(most as u64 + 1).read_to_end(data).ok()?;
    (data.len() <= most).then_some(())
}

/// A stream of bzip2 whose header asks for no more room than these `size` bytes need. CFITSIO always asks for 3.6 MB, and
/// setting them to zero takes longer than to decode a tile.
fn with_small_blocks(packed: &[u8], size: usize) -> Option<impl BufRead> {
    static HEADERS: &[u8] = b"BZh1BZh2BZh3BZh4BZh5BZh6BZh7BZh8BZh9";
    let (header, rest) = packed.split_at_checked(4)?;
    // Before the bytes of a block are sorted, runs of four equal ones become five.
    let needed = (size + size / 4).div_ceil(100_000).clamp(1, 9);
    let declared = HEADERS.chunks(4).position(|known| known == header)? + 1;
    Some(HEADERS[4 * (needed.min(declared) - 1)..][..4].chain(rest))
}

/// Collect the bytes of `n` numbers of GZIP_2 from `first` on. All first bytes come first in `data`, then all second
/// ones, and so on.
fn unshuffle(data: &[u8], size: usize, first: usize, n: usize, out: &mut Vec<u8>) {
    out.resize(n * size, 0);
    with_wide_vectors(Unshuffle { data, size, first, out });
}

struct Unshuffle<'a> {
    data: &'a [u8],
    size: usize,
    first: usize,
    out: &'a mut [u8],
}

impl Work for Unshuffle<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        #[inline(always)]
        fn pairs<T: Copy>(left: &[T], right: &[T], out: &mut [[T; 2]]) {
            for ((out, &left), &right) in out.iter_mut().zip(left).zip(right) {
                *out = [left, right];
            }
        }
        let Unshuffle { data, size, first, out } = self;
        let count = data.len() / size;
        for (i, out) in out.chunks_mut(SHUFFLED_AT_ONCE * size).enumerate() {
            let n = out.len() / size;
            let bytes = |place: usize| &data[place * count + first + i * SHUFFLED_AT_ONCE..][..n];
            let mut twos = [[[0; 2]; SHUFFLED_AT_ONCE]; 4];
            if size == 2 {
                pairs(bytes(0), bytes(1), out.as_chunks_mut().0);
                continue;
            }
            for (k, twos) in twos.iter_mut().enumerate().take(size / 2) {
                pairs(bytes(2 * k), bytes(2 * k + 1), &mut twos[..n]);
            }
            let mut fours = [[[[0; 2]; 2]; SHUFFLED_AT_ONCE]; 2];
            for (fours, twos) in fours.iter_mut().zip(twos.chunks(2)) {
                pairs(&twos[0][..n], &twos[1][..n], &mut fours[..n]);
            }
            if size == 4 {
                out.copy_from_slice(fours[0][..n].as_flattened().as_flattened());
            } else {
                for (out, four) in out
                    .as_chunks_mut::<8>()
                    .0
                    .iter_mut()
                    .zip(fours[0].iter().zip(&fours[1]))
                {
                    out[..4].copy_from_slice(four.0.as_flattened());
                    out[4..].copy_from_slice(four.1.as_flattened());
                }
            }
        }
    }
}
