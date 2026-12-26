//! Tables and a loop for a stream that is alone. The design follows libdeflate, by Eric Biggers: the loop looks at the
//! ends of the input and of the room only once for several symbols.
//!
//! Here every look-up waits for the one before it, so an entry stands for as much as it can: for two literals, or for a
//! literal and the length after it. The noise of images makes most of their streams literals, half of them with short
//! codes.

use std::ops::Range;

use super::Trouble::Invalid;
use super::codes::{self, BlockCodes, Codes, SYMBOLS, double, turned};
use super::copy::{PIECE, copy_match};
use super::unpack::{Found, Stop, Tables, Unpack, What};
use super::{DISTANCES, LENGTHS, MOST_BITS};

/// So many bits of the stream are the index into a table. Longer codes go on in a table of their own behind it.
const ROOT: usize = 11;
const DISTANCE_ROOT: usize = 8;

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

/// The loop reads 8 bytes twice before it looks at the end of the input again.
const INPUT_AHEAD: usize = 16;
/// It writes three entries of literals before it looks at the end of the room again, and matches look for themselves.
const ROOM_AHEAD: usize = 8;

/// The entries of all symbols, without the bits of their codes.
const SYMBOL_ENTRIES: [u32; SYMBOLS] = {
    let mut entries = [SPECIAL; SYMBOLS];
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
const DISTANCE_ENTRIES: [u32; codes::DISTANCES] = {
    let mut entries = [SPECIAL; codes::DISTANCES];
    let mut i = 0;
    while i < DISTANCES.len() {
        entries[i] = (DISTANCES[i].0 as u32) << VALUE | DISTANCES[i].1 as u32;
        i += 1;
    }
    entries
};

pub struct Pairs {
    symbols: [u32; codes::table_size(SYMBOLS, ROOT, 0)],
    distances: [u32; codes::table_size(codes::DISTANCES, DISTANCE_ROOT, 0)],
}

impl Tables for Pairs {
    const EMPTY: Self = Pairs {
        symbols: [0; _],
        distances: [0; _],
    };

    #[inline(always)]
    fn fill(&mut self, codes: &BlockCodes, with_pairs: bool) {
        if with_pairs {
            fill_symbols::<true>(&codes.symbols, &mut self.symbols);
        } else {
            fill_symbols::<false>(&codes.symbols, &mut self.symbols);
        }
        let entry = |distance: usize, bits| with_bits(DISTANCE_ENTRIES[distance], bits);
        let second = |place, width| second_table(place, width, DISTANCE_ROOT);
        codes.distances.fill(
            &mut self.distances,
            DISTANCE_ROOT,
            0,
            with_bits(SPECIAL, 1),
            entry,
            second,
        );
    }

    #[inline(always)]
    fn symbol(&self, ahead: u64) -> Found {
        let mut entry = self.symbols[ahead as usize % (1 << ROOT)];
        let mut start = 0;
        if entry & SECOND_TABLE != 0 {
            start = ROOT;
            entry = self.symbols[second(entry, ahead >> ROOT)];
        }
        if entry & (LITERAL | TWO) != 0 {
            // Of two symbols only the first one.
            let literal = entry >> if entry & LITERAL != 0 { VALUE } else { BEFORE };
            return Found::literal(literal as u8);
        }
        let what = match entry {
            _ if entry & SPECIAL == 0 => What::Number,
            _ if entry & END == END => What::End,
            _ => What::Nothing,
        };
        found(what, entry, ahead, start)
    }

    #[inline(always)]
    fn distance(&self, ahead: u64) -> Found {
        let mut entry = self.distances[ahead as usize % (1 << DISTANCE_ROOT)];
        let mut start = 0;
        if entry & SECOND_TABLE != 0 {
            start = DISTANCE_ROOT;
            entry = self.distances[second(entry, ahead >> DISTANCE_ROOT)];
        }
        let is_there = entry & SPECIAL == 0;
        found(if is_there { What::Number } else { What::Nothing }, entry, ahead, start)
    }
}

/// What an entry stands for when `start` bits before its own ones led to it.
#[inline(always)]
fn found(what: What, entry: u32, ahead: u64, start: usize) -> Found {
    Found {
        what,
        code: start as u32 + (entry >> CODE & 15),
        bits: start as u32 + (entry & 63),
        value: with_extra(entry, ahead >> start),
    }
}

/// The entry of a symbol whose code has so many bits, or so many after those that led to its table.
#[inline(always)]
fn with_bits(entry: u32, bits: usize) -> u32 {
    entry + (bits as u32) * (1 | 1 << CODE)
}

/// The entry for longer codes, whose table is at this `place`.
#[inline(always)]
fn second_table(place: usize, width: usize, root: usize) -> u32 {
    (place as u32) << VALUE | SPECIAL | SECOND_TABLE | (width as u32) << CODE | root as u32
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

/// Fill the table for symbols. `WITH_PAIRS`, an entry stands for a literal and what follows it when the codes of both
/// fit into `ROOT` bits.
#[inline(always)]
fn fill_symbols<const WITH_PAIRS: bool>(codes: &Codes<SYMBOLS>, table: &mut [u32]) {
    let entry = |symbol: usize, bits| with_bits(SYMBOL_ENTRIES[symbol], bits);
    if codes.fill_incomplete(table, ROOT, with_bits(SPECIAL, 1), entry) {
        return;
    }
    // The codes and entries for the pairs, and where those with each length are.
    let (mut literals, mut lengths) = ([(0, 0); 256], [(0, 0); 256]);
    let (mut literals_of, mut lengths_of) = ([(0, 0); MOST_BITS + 1], [(0, 0); MOST_BITS + 1]);
    let (mut n_literals, mut n_lengths) = (0, 0);
    let mut code = 0;
    for bits in 1..=ROOT {
        double(table, bits);
        let before = (n_literals, n_lengths);
        code *= 2;
        for &symbol in codes.of(bits) {
            let (entry, turned) = (entry(symbol.into(), bits), turned(code, bits));
            code += 1;
            table[turned] = entry;
            if WITH_PAIRS && symbol < 256 {
                literals[n_literals] = (turned as u32, u32::from(symbol));
                n_literals += 1;
            } else if WITH_PAIRS && SHORT_LENGTHS.contains(&symbol) {
                lengths[n_lengths] = (turned as u32, SYMBOL_ENTRIES[usize::from(symbol)]);
                n_lengths += 1;
            }
        }
        if WITH_PAIRS {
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
    codes.fill_second(table, ROOT, 0, code, entry, |place, width| {
        second_table(place, width, ROOT)
    });
}

impl Unpack<'_, '_, Pairs> {
    /// Go on until the stream is done.
    #[inline(always)]
    pub fn finish(&mut self) -> Result<(), Stop> {
        while self.begin_symbols()? {
            while !(self.many_symbols()? || self.one_symbol()?) {}
            self.end_block();
        }
        Ok(())
    }

    /// Decode symbols as long as the ends of the input and of the room are far. Returns whether the block is done.
    #[inline(always)]
    fn many_symbols(&mut self) -> Result<bool, Stop> {
        let (room, Pairs { symbols, distances }) = (self.room, &self.block.tables);
        let (bits, open) = (&mut self.stream.bits, &mut self.stream.open);
        let (Some(last_input), Some(last_room)) =
            (bits.stream.len().checked_sub(INPUT_AHEAD), room.checked_sub(ROOM_AHEAD))
        else {
            return Ok(false);
        };
        if open.1 > 0 {
            return Ok(false);
        }
        let (input, out) = (bits.stream.as_ptr(), self.out);
        // Only the lowest 6 bits of `n` count, so that a whole entry can be subtracted.
        let (mut next, mut ahead, mut n) = (bits.next, bits.ahead, bits.n);
        let mut written = self.stream.written;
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
                    out.add(written)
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
            unsafe { out.add(written).write((entry >> BEFORE) as u8) };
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
            if length + PIECE > room - written {
                *open = (distance, length);
                break;
            }
            refill!();
            // SAFETY: the match begins in what is written, and there is room for it and one more piece.
            unsafe { copy_match(out.add(written), distance, length, written) };
            written += length;
        }
        (bits.next, bits.ahead, bits.n) = (next, ahead, n & 63);
        self.stream.written = written;
        Ok(is_done)
    }
}
