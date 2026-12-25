//! DEFLATE, bare or inside of zlib or gzip, for blocks of which all bytes are in memory. So nothing has to be set up
//! and kept, as a library for streams has to do it, and that costs as much as the work for a small tile.
//!
//! [`unpack`] takes and refuses the same streams as zlib does.

mod unpack;

use crate::kernels::{Work, with_wide_vectors};
use unpack::{Stop, Unpack, Unpacker};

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
    None,
    Zlib,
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
    let start = header(packed, wrapper)?;
    let mut unpacker = Unpacker::new(&packed[start..]);
    // SAFETY: this is all of `out`.
    let work = unsafe { Unpack::new(&mut unpacker, out.as_mut_ptr(), out.len()) };
    with_wide_vectors(work).map_err(|stop| match stop {
        Stop::Trouble(trouble) => trouble,
        Stop::Full => Trouble::TooLong,
    })?;
    let (end, written) = (start + unpacker.read(), unpacker.written);
    Ok((end + trailer(&packed[end..], wrapper, &out[..written])?, written))
}

/// Unpack a stream, and add at most `most` bytes to `out`. Returns how many bytes the stream has. When it is cut, all that
/// came out before the end is there.
pub fn unpack_more(packed: &[u8], wrapper: Wrapper, most: usize, out: &mut Vec<u8>) -> Result<usize, Trouble> {
    /// More room than anything needs, so that the end of the output is no special case.
    const SPARE: usize = 512;
    let start = header(packed, wrapper)?;
    let mut unpacker = Unpacker::new(&packed[start..]);
    let before = out.len();
    // Most streams need no more than this.
    let mut room = packed.len().saturating_mul(4);
    let result = loop {
        room = room.min(most).saturating_add(SPARE);
        if out.try_reserve(room - (out.len() - before)).is_err() {
            break Err(Trouble::TooLong);
        }
        let spare = out.capacity() - before;
        // SAFETY: the vector has room for so many bytes from there on, and the first ones are those that are written.
        let result = with_wide_vectors(unsafe { Unpack::new(&mut unpacker, out.as_mut_ptr().add(before), spare) });
        // SAFETY: they are written now.
        unsafe { out.set_len(before + unpacker.written) };
        match result {
            _ if unpacker.written > most => {
                out.truncate(before + most);
                break Err(Trouble::TooLong);
            }
            Ok(()) => break Ok(()),
            Err(Stop::Trouble(trouble)) => break Err(trouble),
            Err(Stop::Full) => room = spare.saturating_mul(2),
        }
    };
    result?;
    let end = start + unpacker.read();
    Ok(end + trailer(&packed[end..], wrapper, &out[before..])?)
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
    let (right, words) = match wrapper {
        Wrapper::None => ([[0; 4]; 2], 0),
        Wrapper::Zlib => ([adler32(bytes).to_be_bytes(), [0; 4]], 1),
        Wrapper::Gzip => (gzip_trailer(bytes), 2),
    };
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

/// The checksum of gzip, and the number of bytes.
fn gzip_trailer(bytes: &[u8]) -> [[u8; 4]; 2] {
    [crc32fast::hash(bytes), bytes.len() as u32].map(u32::to_le_bytes)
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
        /// Bytes that are added side by side.
        const WIDTH: usize = 32;
        /// After so many rows of them, nothing has left 32 bits yet.
        const ROWS: usize = 1024;
        let (mut sum, mut sum_of_sums) = (1, 0);
        for bytes in self.0.chunks(ROWS * WIDTH) {
            let (rows, rest) = bytes.as_chunks::<WIDTH>();
            // The sum of each column, and the sum of all the sums that it had before each row.
            let (mut columns, mut before) = ([0_u32; WIDTH], [0_u32; WIDTH]);
            for row in rows {
                for i in 0..WIDTH {
                    before[i] += columns[i];
                    columns[i] += u32::from(row[i]);
                }
            }
            sum_of_sums += (rows.len() * WIDTH) as u64 * sum;
            for (i, (&column, &before)) in columns.iter().zip(&before).enumerate() {
                sum += u64::from(column);
                sum_of_sums += WIDTH as u64 * u64::from(before) + (WIDTH - i) as u64 * u64::from(column);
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
