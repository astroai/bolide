//! Tiles without cells: plain numbers, of which only the wanted ones are read, and tiles that can only be decoded as a
//! whole. `image` calls [`locate`] to find out which bytes a tile needs, and [`read`] once they are there.

use std::io::Read;
use std::ops::Range;

use bzip2::bufread::BzDecoder;
use flate2::bufread::GzDecoder;
use flate2::{Crc, Decompress, FlushDecompress, Status};

use crate::disk::Bytes;
use crate::kernels::{Work, with_wide_vectors};
use crate::layout::{Coding, Layout, Tile};
use crate::numbers::{Kind, Request, Type};
use crate::plan::Segment;
use crate::{Result, bunzip2, file_error, plio};

/// So many numbers of GZIP_2 are put together at once.
const SHUFFLED_AT_ONCE: usize = 256;

/// Memory for one tile after the other.
#[derive(Default)]
pub struct Room {
    unpacked: Vec<u8>,
    sorted: Vec<u8>,
    block: Vec<u32>,
    inflate: Option<Decompress>,
}

impl Room {
    pub fn size(&self) -> usize {
        self.unpacked.capacity() + self.sorted.capacity() + 4 * self.block.capacity()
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
            for (segment, (pixel, _, i, at)) in segments.iter().zip(wanted) {
                let stored = bytes.get(plain_range(place, kind, segment));
                writer.bytes(pixel, stored, kind, &mut outputs[i][at])?;
            }
        }
        Coding::Gzip { .. } | Coding::Bzip2(_) => {
            let (packed, data) = (bytes.get(place.range()), &mut room.unpacked);
            let most = pixels * size_of::<f64>();
            data.clear();
            // Usual streams have a way that costs little for a small tile. What is unusual there goes another one.
            let done = if matches!(place.coding, Coding::Gzip { .. }) {
                let inflate = room.inflate.get_or_insert_with(|| Decompress::new(false));
                gunzip(inflate, packed, most, data).or_else(|| unpack(GzDecoder::new(packed), most, data))
            } else {
                bunzip2::decode(packed, most, &mut room.block, data)
                    .or_else(|| unpack(BzDecoder::new(packed), most, data))
            };
            done.ok_or_else(damaged)?;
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

/// Unpack a stream of gzip whose header has no names or other extras. A new decoder needs a microsecond before it begins,
/// and `inflate` has done that before. None means that `packed` is something else, or holds more than `most` bytes.
fn gunzip(inflate: &mut Decompress, packed: &[u8], most: usize, data: &mut Vec<u8>) -> Option<()> {
    let body = packed.strip_prefix(&[0x1f, 0x8b, 8, 0])?.get(6..)?;
    inflate.reset(false);
    // Usually this is enough room, and it keeps small files from asking for much memory.
    data.reserve(most.min(16 * packed.len()) + 1);
    let mut rest = body;
    while inflate.decompress_vec(rest, data, FlushDecompress::None).ok()? != Status::StreamEnd {
        if data.len() < data.capacity() || data.len() > most {
            return None;
        }
        data.reserve(data.len());
        rest = &body[inflate.total_in() as usize..];
    }
    let end = body[inflate.total_in() as usize..].first_chunk::<8>()?;
    let mut sum = Crc::new();
    sum.update(data);
    let is_right = *end == (u64::from(sum.amount()) << 32 | u64::from(sum.sum())).to_le_bytes();
    (is_right && data.len() <= most).then_some(())
}

/// Read a stream of any kind. None means that it is damaged or holds more than `most` bytes.
fn unpack(reader: impl Read, most: usize, data: &mut Vec<u8>) -> Option<()> {
    data.clear();
    reader.take(most as u64 + 1).read_to_end(data).ok()?;
    (data.len() <= most).then_some(())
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
