//! DEFLATE, bare or inside of zlib or gzip, for blocks of which all bytes are in memory. So nothing has to be set up
//! and kept, as a library for streams has to do it, and that costs as much as the work for a small tile.
//!
//! [`unpack`] takes and refuses the same streams as zlib does. [`Unpacker::unpack_each`] does the same for many
//! streams, some of them at the same time on one core, which takes about half as long. [`Packer`] has one level, for
//! numbers: as small as the fastest one of zlib or smaller, but for a few kinds of round numbers and for texts, which can
//! be up to twice as large. Its bytes are the same on every processor.

mod codes;
mod copy;
mod flat;
mod lanes;
mod pack;
#[expect(clippy::disallowed_types, reason = "only the threads of one call have a stream")]
mod parts;
mod turns;
mod unpack;
mod whole;

use std::io::{self, ErrorKind, Write};
use std::ops::Range;

use crate::wide::{Work, with_wide_vectors};
use flat::Flat;
use lanes::Lanes;
use pack::{Pack, Writer};
use unpack::{Block, Stop, Stream, Unit, Unpack};
use whole::Whole;

pub use lanes::{Job, Jobs};
pub use pack::Packer;
pub use parts::Parts;
pub use turns::{AT_ONCE, SPARE};

/// More room behind what comes out than anything needs, so that the end is no special case.
pub const ROOM_BEHIND: usize = 512;
/// The longest code of DEFLATE.
const MOST_BITS: usize = 15;
/// Each length of a match has the largest of these numbers that is not above it, and the difference in so many extra
/// bits. The symbols of them follow on 256, which is the end of a block.
const LENGTHS: [(u16, u8); 29] = {
    let mut lengths = with_extra_bits([(0, 0); 29], 3, 4);
    // The longest one has a symbol of its own.
    lengths[28] = (258, 0);
    lengths
};
/// The same for distances.
const DISTANCES: [(u16, u8); 30] = with_extra_bits([(0, 0); 30], 1, 2);
/// The order in which a block gives the lengths of the codes for the lengths of its codes.
const CODE_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
/// The lengths of the codes in a block that does not give any. All distances have 5 bits.
const FIXED_CODES: [u8; 288] = {
    let mut lengths = [8; 288];
    let mut i = 144;
    while i < 280 {
        lengths[i] = if i < 256 { 9 } else { 7 };
        i += 1;
    }
    lengths
};

/// Fill the table with numbers from `first` on. After twice as many as are in a `group` there is one more extra bit
/// for each group.
const fn with_extra_bits<const N: usize>(mut table: [(u16, u8); N], first: u16, group: usize) -> [(u16, u8); N] {
    let (mut i, mut next) = (0, first);
    while i < N {
        let bits = if i < 2 * group { 0 } else { i / group - 1 };
        table[i] = (next, bits as u8);
        next = next.wrapping_add(1 << bits);
        i += 1;
    }
    table
}

/// What is around the DEFLATE stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wrapper {
    /// Nothing, so nobody notices when some bits are wrong.
    None,
    /// Two bytes before it, and a checksum behind it.
    Zlib,
    /// A header with more in it, and a checksum and the size behind it.
    Gzip,
}

/// Why a stream could not be unpacked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trouble {
    /// It ends too early.
    Cut,
    /// It is damaged, or no such stream at all.
    Invalid,
    /// It holds more than there is room for.
    TooLong,
}

/// Unpack a stream into `out`. Returns how many bytes it has, and how many came out. Whatever follows it does not
/// matter.
pub fn unpack(packed: &[u8], wrapper: Wrapper, out: &mut [u8]) -> Result<(usize, usize), Trouble> {
    let mut block = Block::EMPTY;
    unpack_with(&mut block, packed, wrapper, out)
}

/// The same as [`unpack`] with tables of this width, and with or without the loop for blocks of mostly literals. They
/// are chosen by how long they take, so few streams would show what is wrong with one of them.
#[doc(hidden)]
pub fn unpack_with_tables(
    packed: &[u8],
    wrapper: Wrapper,
    out: &mut [u8],
    width: usize,
    mostly_literals: bool,
) -> Result<(usize, usize), Trouble> {
    let mut block = Block::<Whole>::EMPTY;
    block.tables.chosen = Some((width, mostly_literals));
    unpack_with(&mut block, packed, wrapper, out)
}

/// Unpack a stream, and add at most `most` bytes to `out`. Returns how many bytes the stream has. When it is cut, all
/// that came out before the end is there. This is fastest if `out` has room for everything from the start.
pub fn unpack_more(packed: &[u8], wrapper: Wrapper, most: usize, out: &mut Vec<u8>) -> Result<usize, Trouble> {
    let mut block = Block::EMPTY;
    unpack_more_with(&mut block, packed, wrapper, most, out)
}

/// Unpacks any number of streams. It keeps its memory, which saves about a microsecond for each of them.
#[derive(Default)]
pub struct Unpacker {
    block: Option<Box<Block<Whole>>>,
    blocks: Option<Box<[Block<Flat>; AT_ONCE]>>,
}

impl Unpacker {
    /// The same as the function [`unpack`].
    pub fn unpack(&mut self, packed: &[u8], wrapper: Wrapper, out: &mut [u8]) -> Result<(usize, usize), Trouble> {
        unpack_with(self.block(), packed, wrapper, out)
    }

    /// The same as the function [`unpack_more`].
    pub fn unpack_more(
        &mut self,
        packed: &[u8],
        wrapper: Wrapper,
        most: usize,
        out: &mut Vec<u8>,
    ) -> Result<usize, Trouble> {
        unpack_more_with(self.block(), packed, wrapper, most, out)
    }

    /// Unpack many streams, [`AT_ONCE`] of them at the same time. The processor does the work for one of them while it
    /// would only wait with the others.
    pub fn unpack_each<'a>(&mut self, wrapper: Wrapper, jobs: &mut impl Jobs<'a>) {
        let lanes = Lanes {
            alone: self.block.get_or_insert_with(|| Box::new(Block::EMPTY)),
            blocks: self
                .blocks
                .get_or_insert_with(|| Box::new([const { Block::EMPTY }; AT_ONCE])),
            wrapper,
        };
        lanes.unpack_each(jobs);
    }

    /// The bytes of memory that it keeps.
    pub fn size(&self) -> usize {
        let block = self.block.as_ref().map_or(0, |block| size_of_val(&**block));
        block + self.blocks.as_ref().map_or(0, |blocks| size_of_val(&**blocks))
    }

    fn block(&mut self) -> &mut Block<Whole> {
        self.block.get_or_insert_with(|| Box::new(Block::EMPTY))
    }
}

fn unpack_with(
    block: &mut Block<Whole>,
    packed: &[u8],
    wrapper: Wrapper,
    out: &mut [u8],
) -> Result<(usize, usize), Trouble> {
    let start = header(packed, wrapper)?;
    let mut stream = Stream::new(&packed[start..]);
    // SAFETY: this is all of `out`.
    with_wide_vectors(Finish(unsafe {
        Unpack::new(&mut stream, block, out.as_mut_ptr(), out.len())
    }))?;
    let (end, written) = (start + stream.bits.finish_byte(), stream.written);
    Ok((end + trailer(&packed[end..], wrapper, &out[..written])?, written))
}

fn unpack_more_with(
    block: &mut Block<Whole>,
    packed: &[u8],
    wrapper: Wrapper,
    most: usize,
    out: &mut Vec<u8>,
) -> Result<usize, Trouble> {
    let start = header(packed, wrapper)?;
    let mut stream = Stream::new(&packed[start..]);
    let before = out.len();
    let mut room = match (out.capacity() - before).saturating_sub(ROOM_BEHIND) {
        // Most streams need no more than this.
        0 => packed.len().saturating_mul(4),
        spare => spare,
    };
    loop {
        room = room.min(most).saturating_add(ROOM_BEHIND);
        // What follows the stream can be much longer than what comes out of it, so less than that may be enough.
        let mut more = room - (out.len() - before);
        while out.try_reserve(more).is_err() {
            more /= 2;
            if more < ROOM_BEHIND {
                return Err(Trouble::TooLong);
            }
        }
        let spare = out.capacity() - before;
        // SAFETY: the vector has room for so many bytes from there on, and the first ones are those that are written.
        let unpack = unsafe { Unpack::new(&mut stream, block, out.as_mut_ptr().add(before), spare) };
        let result = with_wide_vectors(Finish(unpack));
        // SAFETY: they are written now.
        unsafe { out.set_len(before + stream.written) };
        match result {
            _ if stream.written > most => {
                out.truncate(before + most);
                return Err(Trouble::TooLong);
            }
            Ok(()) => break,
            Err(Stop::Trouble(trouble)) => return Err(trouble),
            Err(Stop::Full) => room = spare.saturating_mul(2),
        }
    }
    let end = start + stream.bits.finish_byte();
    Ok(end + trailer(&packed[end..], wrapper, &out[before..])?)
}

/// How many bytes come out of a gzip file with a single stream, if its last word is right. Nobody knows that before all
/// of them are there. None if it cannot be right.
pub fn size_of_all(packed: &[u8]) -> Option<usize> {
    /// No stream becomes so many times as large.
    const LARGEST: usize = 1032;
    // The word has only the lowest bits. No byte needs more than nine bits, if whoever packed them tried at all.
    let low = u64::from(u32::from_le_bytes(*packed.last_chunk()?));
    let least = packed.len() as u64 / 8 * 7;
    let more = least.saturating_sub(low).next_multiple_of(1 << 32);
    // A small file can have more bytes around its stream than in it.
    [low + more, low]
        .into_iter()
        .filter_map(|size| usize::try_from(size).ok())
        .find(|size| size / LARGEST <= packed.len())
}

/// Go on with a stream until its end.
struct Finish<'r, 'a, U = u8>(Unpack<'r, 'a, Whole, U>);

impl<U: Unit> Work for Finish<'_, '_, U> {
    type Result = Result<(), Stop>;

    #[inline(always)]
    fn run(mut self) -> Self::Result {
        self.0.finish()
    }
}

impl Packer {
    /// The room that is always enough for so many bytes.
    pub fn most(bytes: usize) -> usize {
        bytes + bytes / 7 + 64
    }

    /// Pack all bytes. Returns how many it takes, or None when there is not enough room.
    pub fn pack(&mut self, bytes: &[u8], wrapper: Wrapper, out: &mut [u8]) -> Option<usize> {
        let start = wrapper.start();
        out.get_mut(..start.len())?.copy_from_slice(start);
        let end = self.pack_part(bytes, 0..bytes.len(), out, start.len())?;
        let (checks, words) = checks(wrapper, bytes);
        let checks = checks[..words].as_flattened();
        out.get_mut(end..end + checks.len())?.copy_from_slice(checks);
        Some(end + checks.len())
    }

    /// Pack all bytes into a file, part by part, without much more memory.
    pub fn pack_into(&mut self, bytes: &[u8], wrapper: Wrapper, mut file: impl Write) -> io::Result<()> {
        const PART: usize = 1 << 20;
        file.write_all(wrapper.start())?;
        let mut out = vec![0; Packer::most(PART.min(bytes.len()))];
        for part in 0..bytes.len().div_ceil(PART).max(1) {
            let place = part * PART..bytes.len().min((part + 1) * PART);
            let end = self.pack_part(bytes, place, &mut out, 0).ok_or(ErrorKind::WriteZero)?;
            file.write_all(&out[..end])?;
        }
        let (checks, words) = checks(wrapper, bytes);
        file.write_all(checks[..words].as_flattened())
    }

    /// Pack some bytes, which can refer to those before them, and write them to `out` from `at` on. Returns where they
    /// end.
    fn pack_part(&mut self, bytes: &[u8], place: Range<usize>, out: &mut [u8], at: usize) -> Option<usize> {
        with_wide_vectors(Pack {
            packer: self,
            bytes: &bytes[..place.end],
            start: place.start,
            is_last: place.end == bytes.len(),
            out: Writer::new(out, at),
        })
    }
}

impl Wrapper {
    /// What we write before a stream: DEFLATE with the largest window, packed fast. For gzip there is no name, time or
    /// system.
    fn start(self) -> &'static [u8] {
        match self {
            Wrapper::None => &[],
            Wrapper::Zlib => &[0x78, 0x01],
            Wrapper::Gzip => &[0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 4, 255],
        }
    }
}

/// Check what comes before the stream, and return how long it is.
fn header(packed: &[u8], wrapper: Wrapper) -> Result<usize, Trouble> {
    const CHECK: u8 = 2;
    const EXTRA: u8 = 4;
    const NAME: u8 = 8;
    const COMMENT: u8 = 16;
    const DICTIONARY: u8 = 32;
    match wrapper {
        Wrapper::None => Ok(0),
        Wrapper::Zlib => {
            let &[method, flags] = packed.first_chunk().ok_or(Trouble::Cut)?;
            // DEFLATE with a window of 32 KB or less.
            let is_right = method & 15 == 8 && method >> 4 <= 7 && u16::from_be_bytes([method, flags]) % 31 == 0;
            if is_right && flags & DICTIONARY == 0 {
                return Ok(2);
            }
            // Nobody has the dictionary, whose checksum comes next.
            Err(if is_right && packed.len() < 6 {
                Trouble::Cut
            } else {
                Trouble::Invalid
            })
        }
        Wrapper::Gzip => {
            // As in zlib, a wrong start is one also when the rest is missing.
            let is_wrong = |at: usize, right: fn([u8; 2]) -> bool| {
                packed
                    .get(at..)
                    .and_then(<[u8]>::first_chunk)
                    .is_some_and(|&bytes| !right(bytes))
            };
            if is_wrong(0, |magic| magic == [0x1f, 0x8b]) || is_wrong(2, |[method, flags]| method == 8 && flags < 0x20)
            {
                return Err(Trouble::Invalid);
            }
            let flags = packed.first_chunk::<10>().ok_or(Trouble::Cut)?[3];
            let mut at = 10;
            if flags & EXTRA != 0 {
                let size = packed[at..].first_chunk().ok_or(Trouble::Cut)?;
                at += 2 + usize::from(u16::from_le_bytes(*size));
            }
            for text in [NAME, COMMENT] {
                if flags & text != 0 {
                    let mut rest = packed.get(at..).ok_or(Trouble::Cut)?.iter();
                    at += 1 + rest.position(|&byte| byte == 0).ok_or(Trouble::Cut)?;
                }
            }
            if flags & CHECK != 0 {
                let check = packed
                    .get(at..)
                    .and_then(|rest| rest.first_chunk())
                    .ok_or(Trouble::Cut)?;
                if crc32fast::hash(&packed[..at]) as u16 != u16::from_le_bytes(*check) {
                    return Err(Trouble::Invalid);
                }
                at += 2;
            }
            if at <= packed.len() { Ok(at) } else { Err(Trouble::Cut) }
        }
    }
}

/// Compare what comes after the stream with these bytes, and return how long it is.
fn trailer(rest: &[u8], wrapper: Wrapper, bytes: &[u8]) -> Result<usize, Trouble> {
    let (right, words) = checks(wrapper, bytes);
    // A wrong checksum is one also when the number of bytes is missing.
    for (i, right) in right[..words].iter().enumerate() {
        match rest.get(4 * i..).and_then(<[u8]>::first_chunk) {
            None => return Err(Trouble::Cut),
            Some(there) if there != right => return Err(Trouble::Invalid),
            _ => {}
        }
    }
    Ok(4 * words)
}

/// What belongs after a stream of these bytes, and how many words that is.
fn checks(wrapper: Wrapper, bytes: &[u8]) -> ([[u8; 4]; 2], usize) {
    match wrapper {
        Wrapper::None => ([[0; 4]; 2], 0),
        Wrapper::Zlib => ([adler32(bytes).to_be_bytes(), [0; 4]], 1),
        Wrapper::Gzip => ([crc32fast::hash(bytes), bytes.len() as u32].map(u32::to_le_bytes), 2),
    }
}

/// The checksum of zlib.
fn adler32(bytes: &[u8]) -> u32 {
    with_wide_vectors(Adler32(bytes))
}

struct Adler32<'a>(&'a [u8]);

impl Work for Adler32<'_> {
    type Result = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        const PRIME: u64 = 65521;
        /// After so many bytes, nothing has left 64 bits yet.
        const PART: usize = 1 << 16;
        /// Bytes that are added side by side.
        const WIDTH: usize = 64;
        /// After so many rows of them, nothing has left 16 bits yet.
        const ROWS: usize = 22;
        const { assert!(ROWS * (ROWS - 1) / 2 * u8::MAX as usize <= u16::MAX as usize) };
        let (mut sum, mut sum_of_sums) = (1, 0);
        for bytes in self.0.chunks(PART) {
            let (rows, rest) = bytes.as_chunks::<WIDTH>();
            for rows in rows.chunks(ROWS) {
                // The sum of each column, and the sum of all the sums that it had before each row.
                let (mut columns, mut before) = ([0_u16; WIDTH], [0_u16; WIDTH]);
                for row in rows {
                    for i in 0..WIDTH {
                        before[i] += columns[i];
                        columns[i] += u16::from(row[i]);
                    }
                }
                let (mut all, mut all_before, mut within) = (0_u32, 0_u32, 0_u32);
                for i in 0..WIDTH {
                    all += u32::from(columns[i]);
                    all_before += u32::from(before[i]);
                    within += (WIDTH - i) as u32 * u32::from(columns[i]);
                }
                sum_of_sums += (rows.len() * WIDTH) as u64 * sum + WIDTH as u64 * u64::from(all_before);
                sum_of_sums += u64::from(within);
                sum += u64::from(all);
            }
            for &byte in rest {
                sum += u64::from(byte);
                sum_of_sums += sum;
            }
            (sum, sum_of_sums) = (sum % PRIME, sum_of_sums % PRIME);
        }
        (sum_of_sums << 16 | sum) as u32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wide::IS_PLAIN;

    /// Streams and their rooms, and what came of them.
    struct All<'a> {
        left: Vec<Job<'a, usize>>,
        results: Vec<Option<Result<(usize, usize), Trouble>>>,
    }

    impl<'a> Jobs<'a> for All<'a> {
        type Label = usize;

        fn next(&mut self) -> Option<Job<'a, usize>> {
            self.left.pop()
        }

        fn done(&mut self, job: Job<'a, usize>, result: Result<(usize, usize), Trouble>) {
            self.results[job.label] = Some(result);
        }
    }

    /// Without the instructions that only some processors have, all is the same.
    #[test]
    fn packs_and_unpacks_the_same_everywhere() {
        let mut state = 1_u64;
        let mut random = move || {
            state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            state >> 33
        };
        // Miri takes a thousand times as long.
        let (cases, longest) = if cfg!(miri) { (40, 9) } else { (120, 17) };
        let mut group = Vec::new();
        for case in 0..cases {
            let (n, noise, size) = (1 << (case % longest), 1 << (case % 13), 1 << (case % 4));
            let rare = [1, 1, 50][case % 3];
            let numbers = (0..n).map(|_| 1000 + random() % noise * u64::from(random() % rare == 0));
            let bytes: Vec<u8> = numbers
                .flat_map(|number| number.to_be_bytes().into_iter().skip(8 - size))
                .collect();
            let streams = [false, true].map(|is_plain| {
                IS_PLAIN.set(is_plain);
                let (mut stream, mut back) = (vec![0; Packer::most(bytes.len())], vec![0; bytes.len()]);
                let size = Packer::default().pack(&bytes, Wrapper::Zlib, &mut stream).unwrap();
                stream.truncate(size);
                assert_eq!(unpack(&stream, Wrapper::Zlib, &mut back), Ok((size, bytes.len())));
                assert!(back == bytes, "case {case}");
                // Nobody has written to the room of a vector.
                let mut more = Vec::new();
                assert_eq!(
                    unpack_more(&stream, Wrapper::Zlib, bytes.len() + 100, &mut more),
                    Ok(size)
                );
                assert!(more == bytes, "case {case}");
                stream
            });
            assert!(streams[0] == streams[1], "case {case}");
            let [mut stream, _] = streams;
            if random() % 4 == 0 {
                let at = random() as usize % stream.len();
                stream[at] ^= 1 << (random() % 8);
            }
            group.push((stream, bytes.len()));
            if group.len() < 1 + case % 7 {
                continue;
            }
            let results = [false, true].map(|is_plain| {
                IS_PLAIN.set(is_plain);
                let mut rooms: Vec<Vec<u8>> = group.iter().map(|(_, size)| vec![0; *size]).collect();
                let jobs = group.iter().zip(&mut rooms).enumerate();
                let mut all = All {
                    results: vec![None; group.len()],
                    left: jobs
                        .map(|(label, ((packed, _), out))| Job { packed, out, label })
                        .collect(),
                };
                Unpacker::default().unpack_each(Wrapper::Zlib, &mut all);
                let results = all.results;
                (results, rooms)
            });
            for (i, (ours, plain)) in results[0].0.iter().zip(&results[1].0).enumerate() {
                assert!(ours.is_some() && ours == plain, "case {case}, stream {i}");
                assert!(!matches!(ours, Some(Ok(_))) || results[0].1[i] == results[1].1[i]);
            }
            group.clear();
        }
        IS_PLAIN.set(false);
    }
}
