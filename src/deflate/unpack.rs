//! From DEFLATE, as [RFC 1951](https://www.rfc-editor.org/rfc/rfc1951) defines it, to bytes. The design follows
//! libdeflate, by Eric Biggers: all input is there from the start, so nothing has to be kept between calls, and the
//! fast loop only looks at the ends of the input and of the room once for several symbols.
//!
//! What libdeflate does not have: one entry of the table can stand for two literals. The noise of images makes most of
//! their streams literals, half of them with short codes.

use std::ops::Range;

use super::Trouble::{self, Cut, Invalid};
use super::{CODE_ORDER, DISTANCES, FIXED_CODES, LENGTHS, MOST_BITS};
use crate::kernels::Work;

/// So many bits of the stream are the index into a table. Longer codes go on in a table of their own behind it.
const ROOT: usize = 11;
const DISTANCE_ROOT: usize = 8;
/// A second table with 2^w entries is there for at least w + 1 codes. With 15 bits per code w is 4 at most, so each of
/// 288 symbols takes 16 / 5 entries or less. For the 32 distances w is 7, which makes 128 / 8.
const SYMBOLS_SIZE: usize = (1 << ROOT) + 1024;
const DISTANCES_SIZE: usize = (1 << DISTANCE_ROOT) + 512;

// What an entry of a table holds, from the lowest bit on:
//
// - 6 bits: how many bits of the stream it takes, with the extra ones,
// - 4 bits: how many of them are the code, or how many select an entry of the second table,
// - 4 flags,
// - 9 bits: the base of a length, or 8 for a literal and 8 more for the next one. For a distance they are 15, and also
//   for the place of the second table,
// - 8 bits: the literal before a length.
const CODE: u32 = 6;
/// Two literals, or a literal and a length.
const TWO: u32 = 1 << 10;
const LITERAL: u32 = 1 << 11;
const SPECIAL: u32 = 1 << 12;
/// Together with `SPECIAL`.
const SECOND_TABLE: u32 = 1 << 13;
const VALUE: u32 = 14;
const LENGTH: u32 = (1 << 9) - 1;
const BEFORE: u32 = VALUE + 9;
/// The end of a block. Without this value, `SPECIAL` is a code that means nothing.
const END: u32 = SPECIAL | 1 << VALUE;
/// Longer lengths have more than 4 extra bits, and do not fit behind a literal.
const SHORT_LENGTHS: Range<u16> = 257..281;

/// The fast loop reads 8 bytes twice before it looks at the end of the input again.
const INPUT_AHEAD: usize = 16;
/// It writes three entries of literals before it looks at the end of the room again, and matches look for themselves.
const ROOM_AHEAD: usize = 8;
/// Matches are copied in such pieces, and the last one can write behind the end of the match.
const PIECE: usize = 32;
/// Tables with two literals per entry pay for themselves in blocks that are longer than this, and nobody knows before
/// how long a block is. So this is the length of the rest of the stream.
const WORTH_TWO: usize = 512;

/// The entries of all symbols, without the bits of their codes.
const SYMBOL_ENTRIES: [u32; 288] = {
    let mut entries = [SPECIAL; 288];
    let mut i = 0;
    while i < 256 {
        entries[i] = LITERAL | (i as u32) << VALUE;
        i += 1;
    }
    entries[256] = END;
    i = 0;
    while i < LENGTHS.len() {
        entries[257 + i] = (LENGTHS[i].0 as u32) << VALUE | LENGTHS[i].1 as u32;
        i += 1;
    }
    entries
};
const DISTANCE_ENTRIES: [u32; 32] = {
    let mut entries = [SPECIAL; 32];
    let mut i = 0;
    while i < DISTANCES.len() {
        entries[i] = (DISTANCES[i].0 as u32) << VALUE | DISTANCES[i].1 as u32;
        i += 1;
    }
    entries
};

/// Why the decoder stops before the end of the stream.
pub enum Stop {
    Trouble(Trouble),
    /// There is more to come than the room can hold. The decoder goes on from here when it gets more.
    Full,
}

impl From<Trouble> for Stop {
    fn from(trouble: Trouble) -> Stop {
        Stop::Trouble(trouble)
    }
}

enum Block {
    /// The next one has not begun yet.
    None,
    /// So many bytes are left of one without codes.
    Stored(usize),
    Coded,
}

pub struct Unpacker<'a> {
    bits: Bits<'a>,
    block: Block,
    is_last: bool,
    has_fixed_codes: bool,
    /// How long the codes of the block are: those of all symbols, and then those of the distances. The last repetition
    /// can go too far.
    lengths: [u8; 286 + 30 + 138],
    symbols: [u32; SYMBOLS_SIZE],
    distances: [u32; DISTANCES_SIZE],
    /// A match that is not written yet: its distance and how many bytes are left.
    open: (usize, usize),
    /// How many bytes came out.
    pub written: usize,
}

impl<'a> Unpacker<'a> {
    pub fn new(stream: &'a [u8]) -> Self {
        let bits = Bits {
            stream,
            next: 0,
            ahead: 0,
            n: 0,
        };
        Unpacker {
            bits,
            block: Block::None,
            is_last: false,
            has_fixed_codes: false,
            lengths: [0; 286 + 30 + 138],
            symbols: [0; SYMBOLS_SIZE],
            distances: [0; DISTANCES_SIZE],
            open: (0, 0),
            written: 0,
        }
    }

    /// How many bytes the stream had, once it is done.
    pub fn read(&mut self) -> usize {
        self.bits.finish_byte()
    }

    #[inline(always)]
    fn begin_block(&mut self) -> Result<(), Trouble> {
        self.bits.refill();
        self.is_last = self.bits.take(1)? == 1;
        self.block = match self.bits.take(2)? {
            0 => {
                let start = self.bits.finish_byte();
                let &[a, b, c, d] = self.bits.stream[start..].first_chunk().ok_or(Cut)?;
                let size = u16::from_le_bytes([a, b]);
                if size != !u16::from_le_bytes([c, d]) {
                    return Err(Invalid);
                }
                self.bits.next += 4;
                Block::Stored(size.into())
            }
            1 => {
                if !self.has_fixed_codes {
                    self.lengths[..288].copy_from_slice(&FIXED_CODES);
                    self.lengths[288..][..32].fill(5);
                    self.build(288, 32)?;
                    self.has_fixed_codes = true;
                }
                Block::Coded
            }
            2 => {
                self.has_fixed_codes = false;
                self.read_codes()?;
                Block::Coded
            }
            _ => return Err(Invalid),
        };
        Ok(())
    }

    /// Read how long the codes of a block are. These numbers have a code of their own.
    #[inline(always)]
    fn read_codes(&mut self) -> Result<(), Trouble> {
        const ROOT: usize = 7;
        let bits = &mut self.bits;
        let (symbols, distances) = (257 + bits.take(5)?, 1 + bits.take(5)?);
        let lengths = 4 + bits.take(4)?;
        if symbols > 286 || distances > 30 {
            return Err(Invalid);
        }
        let mut code = [0; 19];
        for &i in &CODE_ORDER[..lengths] {
            bits.refill();
            code[i] = bits.take(3)? as u8;
        }
        let code = Codes::new(&code)?;
        // As in zlib, all lengths are 0 without a code, which is an error only once they are read.
        if !(code.is_complete || code.is_empty()) {
            return Err(Invalid);
        }
        let mut table = [0; 1 << ROOT];
        code.fill(&mut table, ROOT, false, |symbol| (symbol as u32) << VALUE);

        let (count, mut i) = (symbols + distances, 0);
        let lengths = &mut self.lengths;
        while i < count {
            bits.refill();
            let entry = table[bits.ahead as usize % (1 << ROOT)];
            bits.drop(entry & 63)?;
            let (length, times) = match entry >> VALUE {
                16 => {
                    let times = 3 + bits.take(2)?;
                    (*lengths[..i].last().ok_or(Invalid)?, times)
                }
                17 => (0, 3 + bits.take(3)?),
                18 => (0, 11 + bits.take(7)?),
                length => {
                    lengths[i] = length as u8;
                    i += 1;
                    continue;
                }
            };
            // Most repetitions are short, and it takes no time to write a few more.
            lengths[i..i + 16].fill(length);
            if times > 16 {
                lengths[i + 16..i + times].fill(length);
            }
            i += times;
        }
        // The end of a block needs a code.
        if i > count || lengths[256] == 0 {
            return Err(Invalid);
        }
        self.build(symbols, distances)
    }

    /// Fill the tables for so many symbols and distances, whose codes have these `lengths`. zlib takes a code that
    /// leaves bits without a meaning only when it is the only one and has one bit.
    #[inline(always)]
    fn build(&mut self, symbols: usize, distances: usize) -> Result<(), Trouble> {
        let (symbols, distances) = self.lengths[..symbols + distances].split_at(symbols);
        let (symbols, distances) = (Codes::new(symbols)?, Codes::new(distances)?);
        // A block without matches needs no code for distances.
        if !(symbols.is_complete || symbols.has_one_bit())
            || !(distances.is_complete || distances.is_empty() || distances.has_one_bit())
        {
            return Err(Invalid);
        }
        if self.bits.stream.len() - self.bits.next > WORTH_TWO {
            symbols.fill(&mut self.symbols, ROOT, true, |symbol| SYMBOL_ENTRIES[symbol]);
        } else {
            symbols.fill(&mut self.symbols, ROOT, false, |symbol| SYMBOL_ENTRIES[symbol]);
        }
        distances.fill(&mut self.distances, DISTANCE_ROOT, false, |distance| {
            DISTANCE_ENTRIES[distance]
        });
        Ok(())
    }
}

/// The stream as a row of bits, from the lowest one of each byte on.
struct Bits<'a> {
    stream: &'a [u8],
    /// The next byte that is not `ahead` yet.
    next: usize,
    /// The next `n` bits. Those above them are zeros, or the ones that follow.
    ahead: u64,
    n: u32,
}

impl Bits<'_> {
    /// Have at least 56 bits ahead, or all that there are.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(bytes) = self.stream.get(self.next..).and_then(<[u8]>::first_chunk) {
            self.ahead |= u64::from_le_bytes(*bytes) << self.n;
            self.next += (63 - self.n as usize) / 8;
            self.n |= 56;
        } else {
            while self.n < 56 && self.next < self.stream.len() {
                self.ahead |= u64::from(self.stream[self.next]) << self.n;
                self.next += 1;
                self.n += 8;
            }
        }
    }

    #[inline(always)]
    fn drop(&mut self, n: u32) -> Result<(), Trouble> {
        self.n = self.n.checked_sub(n).ok_or(Cut)?;
        self.ahead >>= n;
        Ok(())
    }

    /// The next bits as a number.
    #[inline(always)]
    fn take(&mut self, n: u32) -> Result<usize, Trouble> {
        let bits = self.ahead as usize & ((1 << n) - 1);
        self.drop(n)?;
        Ok(bits)
    }

    /// Go to the start of a byte, and return its place.
    fn finish_byte(&mut self) -> usize {
        self.next -= self.n as usize / 8;
        (self.ahead, self.n) = (0, 0);
        self.next
    }
}

/// Huffman codes, which follow from their lengths.
struct Codes {
    /// How many codes have each length.
    count: [u16; MOST_BITS + 1],
    /// The symbols in the order of their codes. Those with codes of the same length go up.
    symbols: [u16; 288],
    /// Whether all bits that can come mean something.
    is_complete: bool,
}

impl Codes {
    #[inline(always)]
    fn new(lengths: &[u8]) -> Result<Codes, Trouble> {
        // Neighbours often have the same length. To count them one after the other, each has to wait for the one before
        // it. So this looks at four parts at once.
        let part = lengths.len() / 4;
        let (four, rest) = lengths.split_at(4 * part);
        let (left, right) = four.split_at(2 * part);
        let ((a, b), (c, d)) = (left.split_at(part), right.split_at(part));
        let mut counts = [[0_u16; 4]; MOST_BITS + 1];
        let mut count_one = |at: usize, length: u8| counts[usize::from(length) & 15][at] += 1;
        for (((&a, &b), &c), &d) in a.iter().zip(b).zip(c).zip(d) {
            count_one(0, a);
            count_one(1, b);
            count_one(2, c);
            count_one(3, d);
        }
        rest.iter().for_each(|&length| count_one(3, length));

        let (mut count, mut next, mut free) = ([0; MOST_BITS + 1], 0, 1);
        for (length, counts) in counts.iter_mut().enumerate().skip(1) {
            for n in counts {
                count[length] += *n;
                (*n, next) = (next, next + *n);
            }
            free = 2 * free - i32::from(count[length]);
            if free < 0 {
                return Err(Invalid);
            }
        }
        // Symbols without a code come behind all others.
        for n in &mut counts[0] {
            (*n, next) = (next, next + *n);
        }
        let mut symbols = [0; 288];
        let mut sort_one = |at: usize, length: u8, symbol: usize| {
            let place = &mut counts[usize::from(length) & 15][at];
            symbols[usize::from(*place)] = symbol as u16;
            *place += 1;
        };
        for (i, (((&a, &b), &c), &d)) in a.iter().zip(b).zip(c).zip(d).enumerate() {
            sort_one(0, a, i);
            sort_one(1, b, part + i);
            sort_one(2, c, 2 * part + i);
            sort_one(3, d, 3 * part + i);
        }
        for (i, &length) in rest.iter().enumerate() {
            sort_one(3, length, 4 * part + i);
        }
        Ok(Codes {
            count,
            symbols,
            is_complete: free == 0,
        })
    }

    fn is_empty(&self) -> bool {
        self.count[1..] == [0; MOST_BITS]
    }

    fn has_one_bit(&self) -> bool {
        self.count[1] == 1 && self.count[2..] == [0; 14]
    }

    /// Make the table that says for each `root` bits which symbol comes next, and those behind it for longer codes.
    /// `entry` is what it holds for a symbol, without the length of the code. In a table `with_pairs`, an entry stands
    /// for a literal and what follows it when the codes of both fit into `root` bits.
    #[inline(always)]
    fn fill(&self, table: &mut [u32], root: usize, with_pairs: bool, entry: impl Fn(usize) -> u32) {
        let with_bits = |entry: u32, bits: usize| entry + (bits as u32) * (1 | 1 << CODE);
        if !self.is_complete {
            let none = with_bits(SPECIAL, 1);
            let one = if self.count[1] == 1 {
                with_bits(entry(self.symbols[0].into()), 1)
            } else {
                none
            };
            table[..1 << root].as_chunks_mut().0.fill([one, none]);
            return;
        }
        // The codes and entries for the pairs, and where those with each length are.
        let (mut literals, mut lengths) = ([(0, 0); 256], [(0, 0); 256]);
        let (mut literals_of, mut lengths_of) = ([(0, 0); MOST_BITS + 1], [(0, 0); MOST_BITS + 1]);
        let (mut n_literals, mut n_lengths) = (0, 0);
        let (mut code, mut symbols) = (0, &self.symbols[..]);
        for bits in 1..=root {
            let half = 1 << (bits - 1);
            // Shorter codes come again with the next bit, and the new ones go into the gaps between them.
            let (old, new) = table[..2 * half].split_at_mut(half);
            if let (old, []) = old.as_chunks::<16>() {
                old.iter().zip(new.as_chunks_mut().0).for_each(|(old, new)| *new = *old);
            } else {
                old.iter().zip(new).for_each(|(old, new)| *new = *old);
            }
            let (now, rest) = symbols.split_at(self.count[bits].into());
            let before = (n_literals, n_lengths);
            code *= 2;
            for &symbol in now {
                let (entry, turned) = (entry(symbol.into()), turned(code, bits));
                code += 1;
                table[turned] = with_bits(entry, bits);
                if with_pairs && symbol < 256 {
                    literals[n_literals] = (turned as u32, u32::from(symbol));
                    n_literals += 1;
                } else if with_pairs && SHORT_LENGTHS.contains(&symbol) {
                    lengths[n_lengths] = (turned as u32, entry);
                    n_lengths += 1;
                }
            }
            symbols = rest;
            if with_pairs {
                (literals_of[bits], lengths_of[bits]) = ((before.0, n_literals), (before.1, n_lengths));
                for first in 1..bits {
                    let of = |ranges: &[(usize, usize)], bits: usize| ranges[bits].0..ranges[bits].1;
                    let second = bits - first;
                    for &(code, literal) in &literals[of(&literals_of, first)] {
                        let entry = with_bits(TWO, bits);
                        for &(next_code, next) in &literals[of(&literals_of, second)] {
                            table[(code | next_code << first) as usize] =
                                entry | LITERAL | literal << VALUE | next << (VALUE + 8);
                        }
                        for &(next_code, length) in &lengths[of(&lengths_of, second)] {
                            table[(code | next_code << first) as usize] = (entry | literal << BEFORE) + length;
                        }
                    }
                }
            }
        }
        let (mut first, mut start, mut end) = (usize::MAX, 0, 1 << root);
        for bits in root + 1..=MOST_BITS {
            let (now, rest) = symbols.split_at(self.count[bits].into());
            code *= 2;
            for (i, &symbol) in now.iter().enumerate() {
                let turned = turned(code, bits);
                code += 1;
                if turned % (1 << root) != first {
                    // A new table, as wide as its longest code needs it.
                    first = turned % (1 << root);
                    let (mut width, mut codes) = (bits - root, now.len() - i);
                    while codes < 1 << width {
                        width += 1;
                        codes = 2 * codes + usize::from(self.count[root + width]);
                    }
                    (start, end) = (end, end + (1 << width));
                    table[first] =
                        (start as u32) << VALUE | SPECIAL | SECOND_TABLE | (width as u32) << CODE | root as u32;
                }
                let entry = with_bits(entry(symbol.into()), bits - root);
                for i in (start + (turned >> root)..end).step_by(1 << (bits - root)) {
                    table[i] = entry;
                }
            }
            symbols = rest;
        }
    }
}

/// In the stream a code begins with its highest bit. So this turns the bits of a code around.
#[inline(always)]
fn turned(code: usize, bits: usize) -> usize {
    const TURNED: [u8; 256] = {
        let mut turned = [0; 256];
        let mut i = 0;
        while i < 256 {
            turned[i] = (i as u8).reverse_bits();
            i += 1;
        }
        turned
    };
    let [low, high] = (code as u16).to_le_bytes().map(|byte| TURNED[usize::from(byte)]);
    usize::from(u16::from_le_bytes([high, low])) >> (16 - bits)
}

/// Go on with a stream until its end.
pub struct Unpack<'a, 'b> {
    unpacker: &'a mut Unpacker<'b>,
    out: *mut u8,
    room: usize,
}

impl<'a, 'b> Unpack<'a, 'b> {
    /// # Safety
    /// `out` points to `room` bytes, which nobody else uses as long as this lives. The first ones are those that the
    /// unpacker has written.
    pub unsafe fn new(unpacker: &'a mut Unpacker<'b>, out: *mut u8, room: usize) -> Self {
        assert!(unpacker.written <= room);
        Unpack { unpacker, out, room }
    }

    /// Write bytes that do not come out of a table.
    #[inline(always)]
    fn stored(&mut self, left: usize) -> Result<(), Stop> {
        let Unpacker { bits, written, .. } = self.unpacker;
        let rest = &bits.stream[bits.next..];
        let n = left.min(rest.len()).min(self.room - *written);
        // SAFETY: `rest` has `n` bytes, and there is room for as many behind those that are written.
        unsafe { rest.as_ptr().copy_to_nonoverlapping(self.out.add(*written), n) };
        *written += n;
        bits.next += n;
        self.unpacker.block = Block::Stored(left - n);
        match left - n {
            0 => self.unpacker.block = Block::None,
            _ if n == rest.len() => return Err(Cut.into()),
            _ => return Err(Stop::Full),
        }
        Ok(())
    }

    /// Decode one symbol, or write the rest of a match, with a look at both ends before every step. Returns whether the
    /// block is done.
    #[inline(always)]
    fn one_symbol(&mut self) -> Result<bool, Stop> {
        let Unpacker {
            bits,
            lengths,
            symbols,
            distances,
            open,
            written,
            ..
        } = self.unpacker;
        if open.1 == 0 {
            bits.refill();
            let mut entry = symbols[bits.ahead as usize % (1 << ROOT)];
            let mut start = 0;
            if entry & SECOND_TABLE != 0 {
                start = ROOT as u32;
                entry = symbols[second(entry, bits.ahead >> ROOT)];
            }
            if entry & (LITERAL | TWO) != 0 {
                // Of two symbols only the first one.
                let literal = (entry >> if entry & LITERAL != 0 { VALUE } else { BEFORE }) as u8;
                let code = lengths[usize::from(literal)].into();
                if code <= bits.n && *written == self.room {
                    return Err(Stop::Full);
                }
                bits.drop(code)?;
                // SAFETY: there is room for one more byte.
                unsafe { self.out.add(*written).write(literal) };
                *written += 1;
                return Ok(false);
            }
            let code = start + (entry >> CODE & 15);
            if code > bits.n {
                return Err(Cut.into());
            }
            if entry & SPECIAL != 0 {
                bits.drop(code)?;
                return if entry & END == END {
                    Ok(true)
                } else {
                    Err(Invalid.into())
                };
            }
            let length = with_extra(entry, bits.ahead >> start);
            bits.drop(start + (entry & 63))?;

            bits.refill();
            let mut entry = distances[bits.ahead as usize % (1 << DISTANCE_ROOT)];
            let mut start = 0;
            if entry & SECOND_TABLE != 0 {
                start = DISTANCE_ROOT as u32;
                entry = distances[second(entry, bits.ahead >> DISTANCE_ROOT)];
            }
            if start + (entry >> CODE & 15) > bits.n {
                return Err(Cut.into());
            }
            if entry & SPECIAL != 0 {
                return Err(Invalid.into());
            }
            let distance = with_extra(entry, bits.ahead >> start);
            bits.drop(start + (entry & 63))?;
            if distance > *written {
                return Err(Invalid.into());
            }
            *open = (distance, length);
        }
        let (distance, n) = (open.0, open.1.min(self.room - *written));
        let mut done = 0;
        while done < n {
            // What is copied already comes again, so each step can be twice as long.
            let step = (distance + done).min(n - done);
            // SAFETY: the distance is not longer than what is written, and there is room for `n` more bytes.
            unsafe {
                let to = self.out.add(*written);
                to.sub(distance).copy_to_nonoverlapping(to.add(done), step);
            }
            done += step;
        }
        *written += n;
        open.1 -= n;
        if open.1 > 0 { Err(Stop::Full) } else { Ok(false) }
    }

    /// Decode symbols as long as the ends of the input and of the room are far. Returns whether the block is done.
    #[inline(always)]
    fn many_symbols(&mut self) -> Result<bool, Stop> {
        let Unpacker {
            bits,
            symbols,
            distances,
            open,
            written: all_written,
            ..
        } = self.unpacker;
        let (Some(last_input), Some(last_room)) = (
            bits.stream.len().checked_sub(INPUT_AHEAD),
            self.room.checked_sub(ROOM_AHEAD),
        ) else {
            return Ok(false);
        };
        if open.1 > 0 {
            return Ok(false);
        }
        let input = bits.stream.as_ptr();
        // Only the lowest 6 bits of `n` count, so that a whole entry can be subtracted.
        let (mut next, mut ahead, mut n, mut written) = (bits.next, bits.ahead, bits.n, *all_written);
        // As `Bits::refill`.
        macro_rules! refill {
            () => {
                // SAFETY: the loop goes on only when there are `INPUT_AHEAD` bytes. It refills twice, and the first
                // time takes 7 of them at most.
                let bytes = unsafe { input.add(next).cast::<[u8; 8]>().read() };
                ahead |= u64::from_le_bytes(bytes).wrapping_shl(n);
                next += 7 - (n >> 3 & 7) as usize;
                n |= 56;
            };
        }
        macro_rules! drop {
            ($entry:expr) => {
                ahead = ahead.wrapping_shr($entry);
                n = n.wrapping_sub($entry);
            };
        }
        macro_rules! write {
            ($entry:expr) => {
                // SAFETY: the loop goes on only when there is room for `ROOM_AHEAD` bytes, and does this 3 times.
                unsafe {
                    self.out
                        .add(written)
                        .cast::<[u8; 2]>()
                        .write((($entry >> VALUE) as u16).to_le_bytes())
                };
                written += 1 + usize::from($entry & TWO != 0);
                drop!($entry);
            };
        }
        macro_rules! look_up {
            () => {
                symbols[ahead as usize % (1 << ROOT)]
            };
        }
        let mut is_done = false;
        if next > last_input || written > last_room {
            return Ok(false);
        }
        refill!();
        let mut entry = look_up!();
        // At the start there are at least 56 bits, and `entry` is what the first ones stand for. To look an entry up
        // takes the longest here, so it comes before the refill whenever there are enough bits.
        while next <= last_input && written <= last_room {
            if entry & LITERAL != 0 {
                write!(entry);
                entry = look_up!();
                if entry & LITERAL != 0 {
                    write!(entry);
                    entry = look_up!();
                    if entry & LITERAL != 0 {
                        write!(entry);
                        entry = look_up!();
                        refill!();
                        continue;
                    }
                }
            }
            if entry & SPECIAL != 0 {
                if entry & SECOND_TABLE != 0 {
                    drop!(ROOT as u32);
                    entry = symbols[second(entry, ahead)];
                    if entry & LITERAL != 0 {
                        write!(entry);
                        entry = look_up!();
                        refill!();
                        continue;
                    }
                }
                if entry & SPECIAL != 0 {
                    if entry & END != END {
                        return Err(Invalid.into());
                    }
                    drop!(entry);
                    is_done = true;
                    break;
                }
            }
            // SAFETY: there is still room for one byte. The match overwrites it when there is no literal before it.
            unsafe { self.out.add(written).write((entry >> BEFORE) as u8) };
            written += usize::from(entry & TWO != 0);
            // Two entries and a length take 22 + 20 bits at most.
            let length = with_extra(entry & ((LENGTH << VALUE) | ((1 << VALUE) - 1)), ahead);
            drop!(entry);
            let mut of_distance = distances[ahead as usize % (1 << DISTANCE_ROOT)];
            refill!();
            if of_distance & SPECIAL != 0 {
                if of_distance & SECOND_TABLE != 0 {
                    drop!(DISTANCE_ROOT as u32);
                    of_distance = distances[second(of_distance, ahead)];
                }
                if of_distance & SPECIAL != 0 {
                    return Err(Invalid.into());
                }
            }
            // A distance takes 28.
            let distance = with_extra(of_distance, ahead);
            drop!(of_distance);
            entry = look_up!();
            if distance > written {
                return Err(Invalid.into());
            }
            if length + PIECE > self.room - written {
                *open = (distance, length);
                break;
            }
            refill!();
            // SAFETY: the match begins in what is written, and there is room for it and one more piece.
            unsafe { copy_match(self.out.add(written), distance, length, written) };
            written += length;
        }
        (bits.next, bits.ahead, bits.n, *all_written) = (next, ahead, n & 63, written);
        Ok(is_done)
    }
}

impl Work for Unpack<'_, '_> {
    type Result = Result<(), Stop>;

    #[inline(always)]
    fn run(mut self) -> Self::Result {
        loop {
            match self.unpacker.block {
                Block::None if self.unpacker.is_last => return Ok(()),
                Block::None => self.unpacker.begin_block()?,
                Block::Stored(left) => self.stored(left)?,
                Block::Coded => {
                    while !(self.many_symbols()? || self.one_symbol()?) {}
                    self.unpacker.block = Block::None;
                }
            }
        }
    }
}

/// Where the entry for a longer code is. `ahead` are the bits after those that led to this entry.
#[inline(always)]
fn second(entry: u32, ahead: u64) -> usize {
    (entry >> VALUE) as usize + (ahead as usize & ((1 << (entry >> CODE & 15)) - 1))
}

/// The length or the distance that an entry stands for, with the extra bits after its code.
#[inline(always)]
fn with_extra(entry: u32, ahead: u64) -> usize {
    let bits = ahead & !u64::MAX.wrapping_shl(entry);
    (entry >> VALUE) as usize + (bits >> (entry >> CODE & 15)) as usize
}

/// Copy `length` bytes from `distance` bytes before to `to`. They can overlap, and then what is there comes again.
///
/// # Safety
/// So many bytes before `to` are `written`, and at least `distance`. Behind it there is room for `length + PIECE` ones.
#[inline(always)]
unsafe fn copy_match(mut to: *mut u8, distance: usize, length: usize, written: usize) {
    const WORD: usize = size_of::<u64>();
    const WORDS: usize = PIECE / WORD;
    // Most matches fit into the first piece, which is written without a look at the length. A branch that nobody can
    // predict takes longer.
    //
    // SAFETY: what is read was written before, because no step is longer than the distance. The last piece begins
    // before the end of the match.
    unsafe {
        let end = to.add(length);
        let copy_word = |to: *mut u8| {
            to.cast::<[u8; WORD]>()
                .write(to.sub(distance).cast::<[u8; WORD]>().read())
        };
        if distance >= WORD {
            for i in 0..WORDS {
                copy_word(to.add(i * WORD));
            }
            if length > PIECE {
                to = to.add(PIECE);
                while distance >= PIECE && to < end {
                    to.cast::<[u8; PIECE]>()
                        .write(to.sub(distance).cast::<[u8; PIECE]>().read());
                    to = to.add(PIECE);
                }
                while to < end {
                    copy_word(to);
                    to = to.add(WORD);
                }
            }
        } else if written >= WORD {
            // Fill a word with the last `distance` bytes, again and again. Such a factor moves them by one, two and
            // more times their length, and adds that up.
            const REPEAT: [u64; WORD] = {
                let mut factors = [0; WORD];
                let mut i = WORD;
                while i < WORD * WORD {
                    let (distance, byte) = (i / WORD, i % WORD);
                    if byte % distance == 0 {
                        factors[distance] |= 1 << (8 * byte);
                    }
                    i += 1;
                }
                factors
            };
            let last = u64::from_le_bytes(to.sub(WORD).cast::<[u8; WORD]>().read());
            let word = (last >> (64 - 8 * distance))
                .wrapping_mul(REPEAT[distance])
                .to_le_bytes();
            // Whole repetitions, so that the next word can begin with the same byte.
            const STEPS: [usize; WORD] = [0, 8, 8, 6, 8, 5, 6, 7];
            let step = STEPS[distance];
            for i in 0..WORDS {
                to.add(i * step).cast::<[u8; WORD]>().write(word);
            }
            to = to.add(WORDS * step);
            while to < end {
                if step == WORD {
                    to.cast::<[[u8; WORD]; WORDS]>().write([word; WORDS]);
                    to = to.add(PIECE);
                } else {
                    to.cast::<[u8; WORD]>().write(word);
                    to = to.add(step);
                }
            }
        } else {
            while to < end {
                to.write(to.sub(distance).read());
                to = to.add(1);
            }
        }
    }
}
