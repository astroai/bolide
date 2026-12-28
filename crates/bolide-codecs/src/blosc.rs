//! The formats of Blosc 1 and Blosc 2: blocks that are shuffled and then packed with a codec, several streams each.

use std::cell::RefCell;

use bolide_base::pool;

use crate::{Buffer, Decoder, Result, damaged, lz, shuffle, unsupported};

pub const SHUFFLED: u8 = 1;
pub const IS_COPY: u8 = 2;
pub const BITS_SHUFFLED: u8 = 4;
pub const IS_ONE_STREAM: u8 = 16;
/// Blosc 1 splits a block only if each of its streams has so many bytes.
pub const LEAST_STREAM: usize = 128;
/// Smaller chunks are done before another thread is awake.
const FOR_THREADS: usize = 256 << 10;

/// Takes the first bytes away.
fn next<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    match bytes.split_at_checked(n) {
        Some((next, rest)) => {
            *bytes = rest;
            Ok(next)
        }
        None => damaged("a chunk ends too early"),
    }
}

fn u32(bytes: &mut &[u8]) -> Result<u32> {
    let next = next(bytes, 4)?;
    Ok(u32::from_le_bytes([next[0], next[1], next[2], next[3]]))
}

/// What the head of a chunk says.
struct Head {
    is_new: bool,
    version: u8,
    flags: u8,
    size: usize,
    block: usize,
    /// Blosc 2 has a list of filters, and one number for each.
    filters: [(u8, u8); 6],
    len: usize,
}

impl Decoder {
    /// One chunk of Blosc 1 or 2, which says itself which codec and which filters it needs.
    pub fn blosc(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        undo(packed, out, self, 1)
    }

    /// One block of a chunk of Blosc 1 that begins with `head`, for somebody who reads only some blocks of a file.
    /// `packed` starts where the block does, and may go on behind it. `out` has as many bytes as the block.
    pub fn blosc_block(&mut self, head: &[u8; 16], packed: &[u8], out: &mut [u8]) -> Result<()> {
        let (flags, block) = (head[2], u32(&mut &head[8..])? as usize);
        let is_new = flags & (SHUFFLED | BITS_SHUFFLED) == SHUFFLED | BITS_SHUFFLED;
        if is_new || flags & IS_COPY != 0 || head[3] == 0 || out.is_empty() || out.len() > block {
            return damaged("blosc has no such block");
        }
        let head = Head {
            is_new,
            version: head[0],
            flags,
            size: head[3].into(),
            block,
            filters: [(0, 0); 6],
            len: head.len(),
        };
        head.undo_block(packed, out, None, self)
    }

    /// A chunk, or a whole file of Blosc 2 with one chunk in it.
    pub fn blosc_file(&mut self, packed: &[u8], out: &mut [u8], threads: usize) -> Result<usize> {
        undo_file(packed, out, self, threads)
    }
}

fn undo(packed: &[u8], out: &mut [u8], decoder: &mut Decoder, threads: usize) -> Result<usize> {
    let mut rest = packed;
    let head = next(&mut rest, 4)?;
    let (version, flags, size) = (head[0], head[2], usize::from(head[3]));
    let (all, block, len) = (
        u32(&mut rest)? as usize,
        u32(&mut rest)? as usize,
        u32(&mut rest)? as usize,
    );
    let is_new = flags & (SHUFFLED | BITS_SHUFFLED) == SHUFFLED | BITS_SHUFFLED;
    if all > out.len() || len > packed.len() || size == 0 || block > all && all > 0 && !is_new {
        return damaged("blosc has impossible sizes");
    }
    let out = &mut out[..all];
    let mut head = Head {
        is_new,
        version,
        flags,
        size,
        block,
        filters: [(0, 0); 6],
        len: 16,
    };
    if is_new {
        let more = next(&mut rest, 16)?;
        head.len = 32;
        head.filters = std::array::from_fn(|i| (more[i], more[8 + i]));
        let (is_varied, more) = (more[14] & 1 != 0, more[15]);
        match more >> 4 & 7 {
            0 => {}
            1 | 4 => {
                out.fill(0);
                return Ok(all);
            }
            2 => return nans(size, out),
            3 => {
                let value = next(&mut rest, size)?;
                out.chunks_mut(size)
                    .for_each(|out| out.copy_from_slice(&value[..out.len()]));
                return Ok(all);
            }
            _ => return unsupported("this chunk of blosc2 has a kind of values that is not known"),
        }
        if is_varied || more & 1 != 0 {
            return unsupported(
                "chunks of blosc2 with dictionaries or with blocks of several sizes cannot be read yet",
            );
        }
    }
    if all == 0 {
        return Ok(0);
    }
    if flags & IS_COPY != 0 {
        let Some(bytes) = packed.get(head.len..head.len + all) else {
            return damaged("a chunk ends too early");
        };
        out.copy_from_slice(bytes);
        return Ok(all);
    }
    if block == 0 {
        return damaged("blosc has impossible sizes");
    }
    let Some(mut starts) = packed[..len].get(head.len..) else {
        return damaged("a chunk ends too early");
    };
    let has_differences = head.filters.iter().any(|filter| filter.0 == 3);
    let mut blocks = vec![];
    let mut first = None;
    for (i, out) in out.chunks_mut(block).enumerate() {
        let start = u32(&mut starts)? as usize;
        let Some(streams) = packed[..len].get(start..) else {
            return damaged("a block of blosc is not there");
        };
        if i == 0 && has_differences {
            // The others say how they differ from this one.
            head.undo_block(streams, out, None, decoder)?;
            first = Some(&*out);
        } else {
            blocks.push((streams, out));
        }
    }
    let threads = if all < FOR_THREADS { 1 } else { threads };
    if threads <= 1 {
        blocks
            .into_iter()
            .try_for_each(|(streams, out)| head.undo_block(streams, out, first, decoder))?;
        return Ok(all);
    }
    thread_local!(static OWN: RefCell<Decoder> = RefCell::default());
    pool::run_each(blocks, threads, |(streams, out)| {
        OWN.with_borrow_mut(|decoder| head.undo_block(streams, out, first, decoder))
    })?;
    Ok(all)
}

impl Head {
    /// `first` is the first block of the chunk, if the others only say how they differ from it.
    fn undo_block(&self, packed: &[u8], out: &mut [u8], first: Option<&[u8]>, decoder: &mut Decoder) -> Result<()> {
        let mut buffers = [std::mem::take(&mut decoder.sorted), std::mem::take(&mut decoder.room)];
        let done = self.undo_with(packed, out, first, &mut buffers, decoder);
        [decoder.sorted, decoder.room] = buffers;
        done
    }

    fn undo_with(
        &self,
        packed: &[u8],
        out: &mut [u8],
        first: Option<&[u8]>,
        [sorted, room]: &mut [Buffer; 2],
        decoder: &mut Decoder,
    ) -> Result<()> {
        let is_last = out.len() < self.block;
        let can_split = self.is_new || self.size <= 16 && self.block / self.size >= LEAST_STREAM;
        let streams = if self.flags & IS_ONE_STREAM == 0 && can_split && !is_last {
            self.size
        } else {
            1
        };
        if !out.len().is_multiple_of(streams) {
            return damaged("a block of blosc cannot be split");
        }
        let filters = self.filters_of(out.len())?;
        // Each filter that sorts takes the bytes from one place to the other, and the last one has to end in `out`.
        let mut is_out = filters
            .iter()
            .filter(|filter| matches!(filter, Filter::Bytes(_) | Filter::Bits))
            .count()
            % 2
            == 0;
        let sorted = sorted.sized(out.len())?;
        let target = if is_out { &mut *out } else { &mut sorted[..] };
        let mut packed = packed;
        let part = target.len() / streams;
        for stream in target.chunks_exact_mut(part) {
            let len = u32(&mut packed)? as i32;
            if self.is_new && len == 0 {
                stream.fill(0);
                continue;
            }
            if self.is_new && len < 0 {
                if next(&mut packed, 1)?[0] & 1 == 0 || len < -255 {
                    return damaged("a stream of blosc has an impossible length");
                }
                stream.fill(-len as u8);
                continue;
            }
            let bytes = next(&mut packed, usize::try_from(len).unwrap_or(usize::MAX))?;
            if bytes.len() == stream.len() {
                stream.copy_from_slice(bytes);
                continue;
            }
            let n = match self.flags >> 5 {
                0 => blosclz(bytes, stream)?,
                1 => lz::lz4(bytes, stream)?,
                3 => decoder.zlib(bytes, stream)?,
                4 => decoder.zstd(bytes, stream)?,
                2 => match snap::raw::Decoder::new().decompress(bytes, stream) {
                    Ok(len) => len,
                    Err(_) => return damaged("a chunk is not what snappy writes"),
                },
                _ => return unsupported("blosc with a codec of somebody else cannot be read"),
            };
            if n != stream.len() {
                return damaged("a stream of blosc has another size");
            }
        }
        for filter in filters {
            let (from, to) = if is_out {
                (&mut *out, &mut sorted[..])
            } else {
                (&mut sorted[..], &mut *out)
            };
            match filter {
                Filter::Bytes(size) => shuffle::unshuffle(size, from, to)?,
                Filter::Bits => shuffle::bits(self.size, from, to, room)?,
                Filter::Differences => {
                    self.undo_differences(from, first);
                    continue;
                }
            };
            is_out = !is_out;
        }
        Ok(())
    }

    /// What has to be undone for a block of this length, one after the other.
    fn filters_of(&self, len: usize) -> Result<Vec<Filter>> {
        // Until version 2 of the format, bits were not sorted if there was no multiple of 8 numbers.
        let has_bits = self.version > 2 || (len / self.size).is_multiple_of(8);
        if !self.is_new {
            return Ok(if self.flags & SHUFFLED != 0 && self.size > 1 {
                vec![Filter::Bytes(self.size)]
            } else if self.flags & BITS_SHUFFLED != 0 && has_bits {
                vec![Filter::Bits]
            } else {
                vec![]
            });
        }
        let mut filters = vec![];
        for &(filter, param) in self.filters.iter().rev() {
            match filter {
                // Filter 4 has made the numbers less precise, which cannot be undone.
                0 | 4 => {}
                1 => filters.push(Filter::Bytes(if param == 0 { self.size } else { param.into() })),
                2 if has_bits => filters.push(Filter::Bits),
                2 => {}
                3 => filters.push(Filter::Differences),
                _ => return unsupported(format!("the filter {filter} of blosc2 cannot be undone yet")),
            }
        }
        Ok(filters)
    }

    /// The numbers of the first block say how they differ from the number before, and those of the others, how they
    /// differ from the same number in the first block.
    fn undo_differences(&self, block: &mut [u8], first: Option<&[u8]>) {
        let size = match self.size {
            size @ (1 | 2 | 4) => size,
            size if size % 8 == 0 => 8,
            _ => 1,
        };
        let len = block.len() / size * size;
        match first {
            Some(first) => block[..len]
                .iter_mut()
                .zip(first)
                .for_each(|(byte, other)| *byte ^= other),
            None => (size..len).for_each(|i| block[i] ^= block[i - size]),
        }
    }
}

enum Filter {
    Bytes(usize),
    Bits,
    Differences,
}

/// Copies the longest rows that blosclz has, of 32 bytes with one in front, for as long as they follow each other. That
/// is what becomes of numbers that nothing makes smaller. Nobody has to wait for the length of one row to find the
/// next. The answer is how many there were.
fn long_rows(packed: &[u8], out: &mut [u8]) -> usize {
    let rows = packed.as_chunks::<33>().0.iter().zip(out.as_chunks_mut::<32>().0);
    let mut count = 0;
    for ([head, row @ ..], out) in rows {
        if *head != 31 {
            break;
        }
        *out = *row;
        count += 1;
    }
    count
}

/// The codec that blosc brings along.
fn blosclz(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    fn undo(packed: &[u8], out: &mut [u8]) -> Option<usize> {
        let (mut from, mut to) = (1, 0);
        let mut head = usize::from(*packed.first()?) & 31;
        loop {
            let long = if head == 31 {
                long_rows(&packed[from - 1..], &mut out[to..])
            } else {
                0
            };
            if long > 0 {
                from += long * 33 - 1;
                to += long * 32;
            } else if head < 32 {
                let n = head + 1;
                // Most rows are short, and 32 bytes at once are as fast as one.
                let source = packed.get(from..).and_then(|rest| rest.first_chunk::<32>());
                if let (Some(source), Some(target)) = (source, out[to..].first_chunk_mut()) {
                    *target = *source;
                } else {
                    out.get_mut(to..to + n)?.copy_from_slice(packed.get(from..from + n)?);
                }
                from += n;
                to += n;
            } else {
                let mut next = || {
                    from += 1;
                    packed.get(from - 1).map(|&byte| usize::from(byte))
                };
                let (mut n, high) = ((head >> 5) + 2, (head & 31) << 8);
                if head >> 5 == 7 {
                    loop {
                        let more = next()?;
                        n += more;
                        if more != 255 {
                            break;
                        }
                    }
                }
                let low = next()?;
                let mut distance = high + low + 1;
                if low == 255 && high == 31 << 8 {
                    distance = (next()? << 8) + next()? + 8192;
                }
                to = lz::repeat(out, to, distance, n)?;
            }
            match packed.get(from) {
                Some(&byte) => head = byte.into(),
                None => return Some(to),
            }
            from += 1;
        }
    }
    match undo(packed, out) {
        Some(n) => Ok(n),
        None => damaged("a chunk is not what blosclz writes"),
    }
}

/// All numbers of this many bytes are NaN.
fn nans(size: usize, out: &mut [u8]) -> Result<usize> {
    if !matches!(size, 4 | 8) || !out.len().is_multiple_of(size) {
        return damaged("blosc has NaN of an impossible size");
    }
    match size {
        4 => out.as_chunks_mut().0.fill(f32::NAN.to_le_bytes()),
        _ => out.as_chunks_mut().0.fill(f64::NAN.to_le_bytes()),
    }
    Ok(out.len())
}

fn undo_file(packed: &[u8], out: &mut [u8], decoder: &mut Decoder, threads: usize) -> Result<usize> {
    let short = || damaged("a file of blosc2 ends too early");
    if packed.get(2..10) != Some(b"b2frame\0") {
        return undo(packed, out, decoder, threads);
    }
    // Its numbers have the highest byte first, and each has one byte in front that says how long it is.
    let number = |at: usize, len: usize| {
        let bytes = packed.get(at..at + len)?;
        Some(
            bytes
                .iter()
                .fold(0usize, |number, &byte| number << 8 | usize::from(byte)),
        )
    };
    let (Some(head), Some(all), Some(len)) = (number(11, 4), number(30, 8), number(39, 8)) else {
        return short();
    };
    // An array without axes has one number, and that has no blocks.
    let blocks = Blocks::find(&packed[..head.min(packed.len())]).filter(|blocks| !blocks.chunk.is_empty());
    if blocks.as_ref().is_some_and(|blocks| blocks.is_short) {
        return unsupported("this array of blosc2 is shorter than its chunk, which cannot be read yet");
    }
    let room = blocks.as_ref().map_or(Ok(out.len()), |blocks| blocks.room(out.len()))?;
    if all > room {
        return damaged("a chunk is longer than it should be");
    }
    let mut place = [0; 8];
    let index = head.checked_add(len).and_then(|at| packed.get(at..));
    let Some(index) = index else { return short() };
    // The list of chunks has 8 bytes for each.
    let is_one = index.get(4..8).is_none_or(|len| len == 8u32.to_le_bytes());
    if all == 0 || !is_one || undo(index, &mut place, decoder, 1)? != 8 {
        return unsupported("a chunk has a file of blosc2 with several chunks, which cannot be read yet");
    }
    if place[7] & 0x80 != 0 {
        let len = out.len();
        match place[7] & 7 {
            1 | 4 => out[..all.min(len)].fill(0),
            2 => return nans(number(48, 4).unwrap_or(0), &mut out[..all.min(len)]),
            _ => return unsupported("this chunk of blosc2 has a kind of values that is not known"),
        }
        return Ok(all.min(len));
    }
    let start = usize::try_from(u64::from_le_bytes(place))
        .ok()
        .and_then(|at| at.checked_add(head));
    let Some(chunk) = start.and_then(|at| packed.get(at..)) else {
        return short();
    };
    match blocks {
        Some(blocks) => {
            let mut sorted = Buffer::default();
            let sorted = sorted.sized(room)?;
            let n = undo(chunk, sorted, decoder, threads)?;
            blocks.put(&sorted[..n], out)
        }
        None => undo(chunk, out, decoder, threads),
    }
}

/// A chunk of an array with several axes, which blosc2 cuts into blocks that have as many axes.
struct Blocks {
    chunk: Vec<usize>,
    block: Vec<usize>,
    /// Whether the array ends within the chunk along some axis.
    is_short: bool,
}

impl Blocks {
    /// Looks for the description of the array in the head of a file.
    fn find(head: &[u8]) -> Option<Blocks> {
        let at = head.windows(5).position(|bytes| bytes == b"\xa4b2nd")? + 5;
        let place = u32::from_be_bytes(*head.get(at + 1..)?.first_chunk()?) as usize;
        // Behind the head of the bytes: a list with the version, the number of axes, and three lists of lengths.
        let about = head.get(place + 5..)?;
        let axes = usize::from(*about.get(2)?);
        let list = |start: usize| -> Option<Vec<usize>> {
            let lengths = about.get(start + 1..)?.get(..5 * axes)?.as_chunks().0.iter();
            Some(
                lengths
                    .map(|&[_, a, b, c, d]| u32::from_be_bytes([a, b, c, d]) as usize)
                    .collect(),
            )
        };
        let at = 3 + 1 + 9 * axes;
        let (chunk, block) = (list(at)?, list(at + 1 + 5 * axes)?);
        let mut shape = about.get(4..)?.as_chunks().0.iter().zip(&chunk);
        let is_short = shape
            .any(|(&[_, a, b, c, d, e, f, g, h], &chunk)| u64::from_be_bytes([a, b, c, d, e, f, g, h]) < chunk as u64);
        Some(Blocks { chunk, block, is_short })
    }

    /// How many blocks there are along each axis, and how many bytes all of them have together for a chunk with `len`
    /// bytes. The blocks at the ends of the axes are as long as the others, so that can be more.
    fn sizes(&self, len: usize) -> Option<(Vec<usize>, usize)> {
        let product = |lengths: &[usize]| lengths.iter().try_fold(1usize, |all, &length| all.checked_mul(length));
        let mut lengths = self.block.iter().zip(&self.chunk);
        if self.chunk.is_empty() || !lengths.all(|(block, chunk)| (1..=*chunk).contains(block)) {
            return None;
        }
        let counts: Vec<usize> = self
            .chunk
            .iter()
            .zip(&self.block)
            .map(|(chunk, block)| chunk.div_ceil(*block))
            .collect();
        let numbers = product(&self.chunk).filter(|&numbers| numbers > 0 && len.is_multiple_of(numbers))?;
        let all = product(&self.block)?
            .checked_mul(product(&counts)?)?
            .checked_mul(len / numbers)?;
        (all > 0).then_some((counts, all))
    }

    /// The bytes that the blocks need. They need less than twice as many for each axis, so a damaged file could ask for
    /// a lot.
    fn room(&self, len: usize) -> Result<usize> {
        match self.sizes(len) {
            Some((_, all)) if all <= 16 * len.max(1 << 22) => Ok(all),
            _ => damaged("blosc2 describes a chunk of another shape"),
        }
    }

    fn put(&self, sorted: &[u8], out: &mut [u8]) -> Result<usize> {
        let axes = self.chunk.len();
        let found = self.sizes(out.len()).filter(|(_, all)| *all == sorted.len());
        let Some((counts, all)) = found else {
            return damaged("blosc2 describes a chunk of another shape");
        };
        let block = self.block.iter().product::<usize>();
        let size = all / counts.iter().product::<usize>() / block;
        let row = self.block[axes - 1];
        for (i, block) in sorted.chunks_exact(block * size).enumerate() {
            for (j, row_bytes) in block.chunks_exact(row * size).enumerate() {
                // Where this row begins in the chunk, from the last axis to the first.
                let (mut i, mut j, mut step, mut at) = (i, j * row, 1, 0);
                let mut is_inside = true;
                for axis in (0..axes).rev() {
                    let place = i % counts[axis] * self.block[axis] + j % self.block[axis];
                    is_inside &= place < self.chunk[axis];
                    at += place * step;
                    step *= self.chunk[axis];
                    i /= counts[axis];
                    j /= self.block[axis];
                }
                if is_inside {
                    let n = row.min(self.chunk[axes - 1] - at % self.chunk[axes - 1]) * size;
                    out[at * size..][..n].copy_from_slice(&row_bytes[..n]);
                }
            }
        }
        Ok(out.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chunk whose streams are there as they are. `about` is what the longer head of Blosc 2 has more: six filters,
    /// a number for each, and two bytes of flags.
    fn chunk(head: [u8; 4], all: usize, block: usize, about: Option<[u8; 16]>, blocks: &[&[&[u8]]]) -> Vec<u8> {
        let number = |n: usize| (n as u32).to_le_bytes();
        let mut packed = [&head[..], &number(all), &number(block), &[0; 4]].concat();
        packed.extend(about.iter().flatten());
        let (mut at, mut streams) = (packed.len() + 4 * blocks.len(), vec![]);
        for block in blocks {
            packed.extend(number(at + streams.len()));
            for stream in *block {
                streams.extend(number(stream.len()));
                streams.extend(*stream);
            }
        }
        at += streams.len();
        packed.extend(streams);
        packed[12..16].copy_from_slice(&number(at));
        packed
    }

    fn undone(packed: &[u8], room: usize) -> Result<Vec<u8>> {
        let mut out = vec![9; room];
        let n = Decoder::default().blosc(packed, &mut out)?;
        out.truncate(n);
        Ok(out)
    }

    /// Later versions of Blosc 1 say in a flag that a block is one stream. The first ones only did it by these rules.
    #[test]
    fn old_chunks_have_a_stream_for_each_byte_of_a_number_if_they_are_long_enough() {
        let bytes: Vec<u8> = (0..9000).map(|i| (i * 7 + i / 256) as u8).collect();
        for (size, block, streams) in [
            (4, 512, 4),
            (4, 508, 1),
            (16, 2048, 16),
            (16, 2032, 1),
            (17, 17 * 128, 1),
            (32, 4096, 1),
            (1, 128, 1),
        ] {
            // Two whole blocks, and a short one, which is always one stream.
            let all = 2 * block + 24;
            let whole = |at: usize| bytes[at..at + block].chunks(block / streams).collect::<Vec<_>>();
            let blocks = [whole(0), whole(block), vec![&bytes[2 * block..all]]];
            let blocks: Vec<&[&[u8]]> = blocks.iter().map(|streams| &streams[..]).collect();
            let packed = chunk([2, 1, 0, size], all, block, None, &blocks);
            assert_eq!(undone(&packed, all).unwrap(), bytes[..all], "{size} {block}");
            let packed = chunk([2, 1, IS_ONE_STREAM, size], all, block, None, &blocks);
            assert_eq!(undone(&packed, all).is_ok(), streams == 1, "{size} {block}");
        }
    }

    #[test]
    fn blocks_with_several_axes_have_a_size_that_can_be() {
        let of = |chunk: &[usize], block: &[usize]| Blocks {
            chunk: chunk.to_vec(),
            block: block.to_vec(),
            is_short: false,
        };
        // Three blocks of 4 numbers with 2 bytes for 10 numbers.
        assert_eq!(of(&[10], &[4]).sizes(20), Some((vec![3], 24)));
        assert_eq!(of(&[5, 6], &[5, 4]).sizes(30), Some((vec![1, 2], 40)));
        // No axes, no numbers, blocks that are too long, and a chunk that has no whole numbers.
        assert_eq!(of(&[], &[]).sizes(8), None);
        for block in [[0, 4], [4, 0], [5, 4], [4, 5]] {
            assert_eq!(of(&[4, 4], &block).sizes(16), None, "{block:?}");
        }
        assert_eq!(of(&[10], &[4]).sizes(0), None);
        assert_eq!(of(&[10], &[4]).sizes(21), None);
        assert_eq!(of(&[usize::MAX, 2], &[1, 1]).sizes(16), None);
        // Each axis asks for a third more here. A few megabytes are never too much, and 4 GB for 43 MB are.
        assert_eq!(of(&[3; 10], &[2; 10]).room(3_usize.pow(10)).unwrap(), 1 << 20);
        assert_eq!(of(&[3; 9], &[2; 9]).room(5000 * 3_usize.pow(9)).unwrap(), 5000 << 18);
        assert!(of(&[3; 16], &[2; 16]).room(3_usize.pow(16)).is_err());
    }

    #[test]
    fn a_head_with_impossible_sizes_is_an_error() {
        let row = [&[7; 16][..]];
        assert_eq!(
            undone(&chunk([2, 1, 0, 1], 16, 16, None, &[&row]), 16).unwrap(),
            [7; 16]
        );
        assert!(undone(&chunk([2, 1, 0, 1], 0, 16, None, &[]), 16).unwrap().is_empty());
        assert!(undone(&chunk([2, 1, 0, 1], 16, 17, None, &[&row]), 16).is_err());
        assert!(undone(&chunk([2, 1, 0, 1], 16, 0, None, &[&row]), 16).is_err());
        assert!(undone(&chunk([2, 1, 0, 0], 16, 16, None, &[&row]), 16).is_err());
        assert!(undone(&chunk([2, 1, 0, 1], 16, 16, None, &[&row]), 15).is_err());
        // In Blosc 2, the one block can be shorter than it says.
        let about = Some([0; 16]);
        assert_eq!(
            undone(&chunk([5, 1, 5, 1], 16, 99, about, &[&row]), 16).unwrap(),
            [7; 16]
        );
    }

    #[test]
    fn chunks_of_blosc_2_can_say_what_they_have_without_blocks() {
        let about = |varied: u8, kind: u8| {
            let mut about = [0; 16];
            (about[14], about[15]) = (varied, kind);
            Some(about)
        };
        let of = |size: u8, kind: u8, more: &[u8]| {
            let mut packed = chunk([5, 1, 5, size], 24, 24, about(0, kind << 4), &[]);
            packed.extend(more);
            undone(&packed, 30)
        };
        assert_eq!(
            (of(4, 1, &[]).unwrap(), of(4, 4, &[]).unwrap()),
            (vec![0; 24], vec![0; 24])
        );
        assert_eq!(of(4, 2, &[]).unwrap(), f32::NAN.to_le_bytes().repeat(6));
        assert_eq!(of(8, 2, &[]).unwrap(), f64::NAN.to_le_bytes().repeat(3));
        assert!(of(3, 2, &[]).is_err());
        assert_eq!(of(3, 3, &[1, 2, 3]).unwrap(), [1, 2, 3].repeat(8));
        assert!(of(3, 3, &[1, 2]).is_err());
        for kind in 5..8 {
            assert!(
                matches!(of(4, kind, &[0; 8]), Err(crate::Error::Unsupported(_))),
                "{kind}"
            );
        }
        // Blocks of several sizes, and a dictionary.
        for (varied, more) in [(1, 0), (0, 1)] {
            let packed = chunk([5, 1, 5, 1], 24, 24, about(varied, more), &[&[&[7; 24]]]);
            assert!(matches!(undone(&packed, 24), Err(crate::Error::Unsupported(_))));
        }
    }

    #[test]
    fn a_stream_of_blosc_2_can_be_one_byte_that_repeats() {
        let of = |len: i32, more: &[u8]| {
            let mut packed = chunk([5, 1, 5, 1], 24, 24, Some([0; 16]), &[&[]]);
            packed.extend(len.to_le_bytes());
            packed.extend(more);
            let len = packed.len() as u32;
            packed[12..16].copy_from_slice(&len.to_le_bytes());
            undone(&packed, 24)
        };
        assert_eq!(of(0, &[]).unwrap(), [0; 24]);
        assert_eq!(
            (of(-7, &[1]).unwrap(), of(-255, &[1]).unwrap()),
            (vec![7; 24], vec![255; 24])
        );
        assert!(of(-7, &[]).is_err() && of(-7, &[2]).is_err() && of(-256, &[1]).is_err());
    }

    #[test]
    fn versions_before_the_third_sort_only_the_bits_of_whole_groups() {
        for (count, is_sorted) in [(16, true), (12, false), (3, false)] {
            let bytes: Vec<u8> = (0..4 * count).map(|i| (i * 37 + 1) as u8).collect();
            let mut sorted = vec![0; bytes.len()];
            shuffle::unshuffle_bits(4, &bytes, &mut sorted).unwrap();
            let streams = [&bytes[..]];
            for (version, is_sorted) in [(2, is_sorted), (3, true)] {
                let old = chunk(
                    [version, 1, BITS_SHUFFLED | IS_ONE_STREAM, 4],
                    4 * count,
                    4 * count,
                    None,
                    &[&streams],
                );
                let mut about = [0; 16];
                about[5] = 2;
                let new = chunk(
                    [version, 1, 5 | IS_ONE_STREAM, 4],
                    4 * count,
                    4 * count,
                    Some(about),
                    &[&streams],
                );
                for packed in [old, new] {
                    let right = if is_sorted { &sorted } else { &bytes };
                    assert_eq!(
                        &undone(&packed, 4 * count).unwrap(),
                        right,
                        "version {version}, {count} numbers"
                    );
                }
            }
        }
    }

    #[test]
    fn a_block_alone_is_the_same() {
        // Three blocks of shuffled numbers. What does not get shorter is there as it is.
        let (all, block, size) = (5200_usize, 2048, 4);
        let mut head = [2, 1, SHUFFLED, size as u8].to_vec();
        head.extend([all, block, 0].iter().flat_map(|n| (*n as u32).to_le_bytes()));
        let (mut starts, mut blocks) = (vec![], vec![]);
        for len in [block, block, all - 2 * block] {
            starts.push(16 + 3 * 4 + blocks.len());
            let streams = if len == block { size } else { 1 };
            for stream in 0..streams {
                blocks.extend((len as u32 / streams as u32).to_le_bytes());
                blocks.extend((0..len / streams).map(|i| (i * 7 + i / 256 + 31 * stream + len) as u8));
            }
        }
        let table = starts.iter().flat_map(|start| (*start as u32).to_le_bytes());
        let mut packed = [head, table.collect(), blocks].concat();
        let len = packed.len() as u32;
        packed[12..16].copy_from_slice(&len.to_le_bytes());

        let (mut decoder, mut right, mut out) = (Decoder::default(), vec![0; all], vec![0; all]);
        assert_eq!(decoder.blosc(&packed, &mut right).unwrap(), all);
        let mut head: [u8; 16] = packed[..16].try_into().unwrap();
        for (start, out) in starts.iter().zip(out.chunks_mut(block)) {
            decoder.blosc_block(&head, &packed[*start..], out).unwrap();
        }
        assert_eq!(out, right);

        // What is no block is an error.
        let first = &packed[starts[0]..];
        assert!(decoder.blosc_block(&head, &first[..block], &mut out[..block]).is_err());
        assert!(decoder.blosc_block(&head, first, &mut out[..block + 1]).is_err());
        assert!(decoder.blosc_block(&head, first, &mut []).is_err());
        for (at, value) in [(2, IS_COPY), (2, SHUFFLED | BITS_SHUFFLED), (3, 0)] {
            let old = std::mem::replace(&mut head[at], value);
            assert!(decoder.blosc_block(&head, first, &mut out[..block]).is_err());
            head[at] = old;
        }
    }
}
