//! A table and a loop for a stream that is alone. Every look-up waits for the one before it, because nobody knows
//! earlier where the next code begins. So an entry stands for as much as fits into its bits: for two literals, for a
//! whole match with its length and its distance, or for a literal and the match behind it.
//!
//! In [`steps`] no branch depends on which of these comes next, because a wrong guess takes longer than two look-ups. A
//! literal is a match without any bytes. Where the codes of a match do not fit into one entry, or a single code does
//! not, a step goes on to another table, and is a step like all others. Only what is rare has a branch: long matches,
//! those that need their own bytes, and the end of the block. Where nearly everything is a literal, that is a good
//! guess, and [`literal_steps`] makes it.

use std::hint::assert_unchecked;
use std::mem::{MaybeUninit, offset_of};
use std::ptr;

use super::codes::{self, BlockCodes, Codes, SYMBOLS, double, turned};
use super::copy::{PIECE, copy_match};
use super::unpack::{Found, Stop, Tables, Unit, Unpack};
use super::{DISTANCES, LENGTHS, MOST_BITS};

/// The fewest bits of the stream that are the index into the first table, and the most.
const NARROWEST: usize = 9;
const WIDEST: usize = 11;
/// There can be fewer if no code is longer. For a short block, it takes longer to fill a larger table than to use it.
const NARROWEST_OF_ALL: usize = 4;
/// A block of fewer bits gets the smallest table that there can be, because to choose one takes a while as well.
const SHORT_BLOCK: usize = 1 << 10;
const DISTANCE_WIDTH: usize = 8;
/// The steps copy so many bytes for each match. Longer ones are rare.
const SHORT: usize = 32;
/// How far before the place behind a literal a step looks for a match that is not there. Bytes from there have been in
/// the cache for a while, so nothing waits for them.
const ELSEWHERE: u16 = 64;

/// The entries for distances come first, then those for symbols.
const SYMBOLS_AT: usize = codes::table_size(codes::DISTANCES, DISTANCE_WIDTH, 0);
const ENTRIES: usize = SYMBOLS_AT + {
    let (narrow, wide) = (
        codes::table_size(SYMBOLS, NARROWEST, 0),
        codes::table_size(SYMBOLS, WIDEST, 0),
    );
    if narrow > wide { narrow } else { wide }
};

/// When fewer than so many of 2^15 symbols are matches, a loop that guesses that a literal comes next is right for long
/// enough.
const MOSTLY_LITERALS: u32 = (1 << MOST_BITS) / 8;

/// The most bits that an entry can stand for: a whole match with the extra bits of its distance.
const MATCH_BITS: u32 = WIDEST as u32 + DISTANCES[DISTANCES.len() - 1].1 as u32;

/// The loop reads so many bytes at once.
const INPUT_AHEAD: usize = size_of::<u64>();
/// A step writes less than this: literals, and a match behind them.
const ROOM_AHEAD: usize = 2 + SHORT;

/// What an entry stands for.
#[derive(Clone, Copy)]
#[repr(C, align(8))]
struct Step {
    /// How many bits of the stream it takes, with the extra ones.
    bits: u8,
    /// How many of them come before the extra bits of the distance, or `OPEN` for what is not whole.
    code: u8,
    /// How many literals there are.
    count: u8,
    /// How long the match behind them is, 0 without one, or `LONGEST` or `SPECIAL`.
    length: u8,
    /// The base of the distance, or `ELSEWHERE`. For something special 0.
    base: u16,
    literals: [u8; 2],
}

/// What comes after it: how many bits are the index into the next table, in the lowest byte. The length of a match
/// whose distance comes next, or 0. And in the two highest bytes where the table begins, counted in bytes from the
/// start of the first one.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
struct Then(u32);

/// So many bits are more than any code has, and a shift by them leaves nothing.
const OPEN: u8 = 63;
/// The length 258, which does not fit into an entry.
const LONGEST: u8 = 255;
/// Something that a step cannot do. Then `count` and `literals` say more.
const SPECIAL: u8 = 254;

const _: () = assert!(size_of::<Step>() == 8 && size_of::<Then>() == 4 && ENTRIES * 8 <= 1 << 16);

/// The entries are written as numbers, because the sum of two is an entry for both.
const fn step(bits: usize, code: u8, count: u8, length: u8, base: u16, literals: [u8; 2]) -> u64 {
    let [a, b] = base.to_ne_bytes();
    u64::from_ne_bytes([bits as u8, code, count, length, a, b, literals[0], literals[1]])
}

/// Something special that has this number and so many extra bits. `value` is the base of a length, the place of a table
/// for longer distances, `END` or `NOTHING`.
const fn special(bits: usize, extra: u8, value: u16) -> u64 {
    step(bits, OPEN, extra, SPECIAL, 0, value.to_ne_bytes())
}
const NOTHING: u16 = 0;
const END: u16 = 1;

const NO_CODE: u64 = special(0, 0, NOTHING);
/// Where the codes go on in another table.
const fn part(bits: usize) -> u64 {
    step(bits, OPEN, 0, 0, ELSEWHERE, [0; 2])
}
/// What follows a literal when it does not fit.
const LATER: u64 = step(0, 0, 0, 0, ELSEWHERE, [0; 2]);
const FIRST_LITERAL: u64 = step(0, 0, 0, 0, 0, [255, 0]);

/// The entries of all symbols, without the bits of their codes. A literal is there as the first one and as the second.
const SYMBOL_STEPS: [u64; SYMBOLS] = {
    let mut steps = [NO_CODE; SYMBOLS];
    let mut i = 0;
    while i < 256 {
        steps[i] = step(0, 0, 1, 0, ELSEWHERE, [i as u8; 2]);
        i += 1;
    }
    steps[256] = special(0, 0, END);
    i = 0;
    while i < LENGTHS.len() {
        steps[257 + i] = special(0, LENGTHS[i].1, LENGTHS[i].0);
        i += 1;
    }
    steps
};
const DISTANCE_STEPS: [u64; codes::DISTANCES] = {
    let mut steps = [NO_CODE; codes::DISTANCES];
    let mut i = 0;
    while i < DISTANCES.len() {
        steps[i] = step(DISTANCES[i].1 as usize, 0, 0, 0, DISTANCES[i].0, [0; 2]);
        i += 1;
    }
    steps
};

/// The entry of something whose code has so many bits, or so many more.
#[inline(always)]
fn with_bits(entry: u64, bits: usize) -> u64 {
    // Whatever is not whole stays so.
    let code = if code_of(entry) == OPEN.into() { 0 } else { 1 };
    entry + bits as u64 * step(1, code, 0, 0, 0, [0; 2])
}

/// How many bits come before the extra ones of a distance.
#[inline(always)]
fn code_of(entry: u64) -> usize {
    entry.to_ne_bytes()[1].into()
}

/// How a length is in an entry, if it can be.
#[inline(always)]
fn in_entry(length: usize) -> Option<u8> {
    match length {
        258 => Some(LONGEST),
        _ if length < SPECIAL.into() => Some(length as u8),
        _ => None,
    }
}

/// The length that an entry has.
#[inline(always)]
fn length_of(length: usize) -> usize {
    if length == LONGEST.into() { 258 } else { length }
}

const ONE_STEP: u32 = 1 << 10;

/// How many of 2^15 symbols are of what kind, going by the lengths of the codes.
struct Shares {
    matches: u32,
    /// Literals whose codes have so many bits.
    literals: [u32; MOST_BITS + 1],
    /// Whatever fits into so many bits: literals, and matches with their distances.
    fits: [u32; MOST_BITS + 1],
    /// All of them. That is less than 2^15 if some rows of bits mean nothing.
    all: u32,
}

impl Shares {
    #[inline(always)]
    fn new(codes: &BlockCodes) -> Shares {
        const ALL: usize = MOST_BITS + 1;
        let (mut literals, mut lengths, mut distances) = ([0; ALL], [0; ALL], [0; ALL]);
        let (mut all, mut matches) = (0, 0);
        for bits in 1..=MOST_BITS {
            let symbols = codes.symbols.of(bits);
            let one = 1 << (MOST_BITS - bits);
            // Lengths come last among the codes with so many bits.
            let mut rest = symbols;
            while let [before @ .., symbol] = rest
                && let Some(length) = usize::from(*symbol).checked_sub(257)
            {
                let extra = LENGTHS.get(length).map_or(0, |length| length.1.into());
                lengths[(bits + extra).min(MOST_BITS)] += one;
                matches += one;
                rest = before;
            }
            literals[bits] = rest.len() as u32 * one;
            distances[bits] = codes.distances.of(bits).len() as u32 * one;
            all += symbols.len() as u32 * one;
        }
        let mut fits = literals;
        for first in 1..WIDEST {
            for second in 1..=WIDEST - first {
                fits[first + second] += (lengths[first] * distances[second]) >> MOST_BITS;
            }
        }
        for bits in 1..=MOST_BITS {
            fits[bits] += fits[bits - 1];
        }
        Shares {
            matches,
            literals,
            fits,
            all,
        }
    }

    /// How many steps a symbol takes with an index of so many bits, where `ONE_STEP` is one.
    #[inline(always)]
    fn steps(&self, width: usize) -> u32 {
        let two: u32 = (1..width)
            .map(|first| (self.literals[first] * self.fits[width - first]) >> MOST_BITS)
            .sum();
        // Whatever does not fit takes one step more. That is a longer code, or a match whose distance comes next.
        let more = self.all.saturating_sub(self.fits[width]);
        (self.all + more) * ONE_STEP / (self.all + two).max(1)
    }

    /// The width of the index with which a block of so many bits takes the least time. No code is longer than
    /// `longest`.
    fn best_width(&self, bits: usize, longest: usize) -> usize {
        /// How many cycles it takes to fill the tables for each entry of the first one.
        const FILL: u64 = 5;
        // A symbol takes about so many bits.
        let symbols = bits as u64 / 8;
        let time = |&width: &usize| {
            // With the widest one, not everything that a step reads stays in the first cache.
            let step = if width == WIDEST { 11 } else { 10 };
            (FILL << width) + symbols * step * u64::from(self.steps(width)) / u64::from(ONE_STEP)
        };
        let narrowest = longest.clamp(NARROWEST_OF_ALL, NARROWEST);
        (narrowest..=WIDEST).min_by_key(time).unwrap_or(WIDEST)
    }
}

#[repr(C, align(64))]
pub struct Whole {
    steps: [u64; ENTRIES],
    /// What comes after each step. The entries are half as large, but every table begins as many bytes behind the first
    /// one as it does in `steps`. So one address is enough for both.
    thens: [Then; 2 * ENTRIES],
    /// Room for what can come after a literal, which is only of use while the tables are filled.
    next_steps: [u64; 1 << (WIDEST - 1)],
    width: usize,
    /// Whether matches are so rare that it is worth it to look for a row of literals first.
    mostly_literals: bool,
    /// These two, if a test wants others than those that take the least time.
    pub chosen: Option<(usize, bool)>,
}

impl Then {
    #[inline(always)]
    const fn new(at: usize, width: usize, open: u8) -> Then {
        Then(((at * size_of::<u64>()) as u32) << 16 | (open as u32) << 8 | width as u32)
    }

    #[inline(always)]
    fn width(self) -> u32 {
        self.0 & 0xff
    }

    /// The length of a match whose distance comes next, as it is in an entry, or 0.
    #[inline(always)]
    fn open(self) -> usize {
        (self.0 >> 8 & 0xff) as usize
    }

    #[inline(always)]
    fn table(self) -> usize {
        (self.0 >> 16) as usize
    }
}

impl Tables for Whole {
    const EMPTY: Self = Whole {
        steps: [NO_CODE; _],
        thens: [Then::new(SYMBOLS_AT, WIDEST, 0); _],
        next_steps: [0; _],
        width: WIDEST,
        mostly_literals: false,
        chosen: None,
    };

    #[inline(always)]
    fn fill(&mut self, codes: &BlockCodes, bits: usize) {
        let longest = codes.symbols.longest();
        if bits < SHORT_BLOCK {
            (self.mostly_literals, self.width) = (false, longest.clamp(NARROWEST_OF_ALL, NARROWEST));
        } else {
            let shares = Shares::new(codes);
            self.mostly_literals = shares.matches < MOSTLY_LITERALS;
            self.width = shares.best_width(bits, longest);
        }
        if let Some((width, mostly_literals)) = self.chosen {
            let narrowest = longest.clamp(NARROWEST_OF_ALL, NARROWEST);
            (self.width, self.mostly_literals) = (width.clamp(narrowest, WIDEST), mostly_literals);
        }
        self.fill_distances(&codes.distances);
        self.fill_symbols(&codes.symbols);
    }

    #[inline(always)]
    fn symbol(&self, codes: &BlockCodes, ahead: u64) -> Found {
        codes.symbol(ahead)
    }

    #[inline(always)]
    fn distance(&self, codes: &BlockCodes, ahead: u64) -> Found {
        codes.distance(ahead)
    }
}

impl Whole {
    #[inline(always)]
    fn fill_distances(&mut self, codes: &Codes<{ codes::DISTANCES }>) {
        let entry = |distance: usize, bits| with_bits(DISTANCE_STEPS[distance], bits);
        codes.fill(&mut self.steps, DISTANCE_WIDTH, 0, NO_CODE, entry, |_, place, width| {
            special(DISTANCE_WIDTH, width as u8, place as u16)
        });
        self.thens[..1 << DISTANCE_WIDTH].fill(Then::new(SYMBOLS_AT, self.width, 0));
    }

    #[inline(always)]
    fn fill_symbols(&mut self, codes: &Codes<SYMBOLS>) {
        let width = self.width;
        let (distances, table) = self.steps.split_at_mut(SYMBOLS_AT);
        let distances: &[u64; 1 << DISTANCE_WIDTH] = distances.first_chunk().expect("there are more");
        let thens = &mut self.thens[2 * SYMBOLS_AT..];
        let (places, next) = (1 << width, Then::new(SYMBOLS_AT, width, 0));
        thens[..places].fill(next);

        let entry = |symbol: usize, bits| with_bits(SYMBOL_STEPS[symbol], bits);
        if codes.fill_incomplete(table, width, NO_CODE, entry) {
            return;
        }
        // The codes of the literals and of the lengths.
        let (mut literals, mut n_literals) = ([(0_u16, 0_u8, 0_u8); 256], 0);
        let (mut lengths, mut n_lengths) = ([(0_u16, 0_u8, 0_u8); LENGTHS.len()], 0);
        let mut code = 0;
        // Nobody may find what was there before where a longer code begins.
        table[0] = NO_CODE;
        for bits in 1..=width {
            double(table, bits);
            code *= 2;
            for &symbol in codes.of(bits) {
                let (turned, symbol) = (turned(code, bits), usize::from(symbol));
                code += 1;
                table[turned] = entry(symbol, bits);
                if symbol < 256 {
                    literals[n_literals] = (turned as u16, bits as u8, symbol as u8);
                    n_literals += 1;
                } else if (257..257 + LENGTHS.len()).contains(&symbol) {
                    lengths[n_lengths] = (turned as u16, bits as u8, (symbol - 257) as u8);
                    n_lengths += 1;
                }
            }
        }
        // Behind each length, with each value of its extra bits, come the distances.
        for &(code, bits, length) in &lengths[..n_lengths] {
            let (base, extra) = LENGTHS[usize::from(length)];
            let all = usize::from(bits + extra);
            if all > width {
                continue;
            }
            for more in 0..1 << extra {
                let Some(length) = in_entry(usize::from(base) + more) else {
                    continue;
                };
                let left = width - all;
                let first = with_bits(step(0, 0, 0, length, 0, [0; 2]), all);
                let start = usize::from(code) | more << bits;
                for (i, place) in (start..places).step_by(1 << all).enumerate() {
                    let distance = distances[i % (1 << DISTANCE_WIDTH)];
                    if code_of(distance) <= left {
                        table[place] = first + distance;
                    } else {
                        table[place] = part(all);
                        thens[place] = Then::new(0, DISTANCE_WIDTH, length);
                    }
                }
            }
        }
        // Behind each literal comes what fits into the bits that are left.
        let next_steps = &mut self.next_steps[..places / 2];
        next_steps.copy_from_slice(&table[..places / 2]);
        for &(code, bits, literal) in &literals[..n_literals] {
            let left = width - usize::from(bits);
            let first = with_bits(step(0, 0, 1, 0, 0, [literal, 0]), bits.into());
            let places = (usize::from(code)..places).step_by(1 << bits);
            for (place, &entry) in places.zip(&next_steps[..1 << left]) {
                let is_whole = code_of(entry) <= left;
                table[place] = first + if is_whole { entry & !FIRST_LITERAL } else { LATER };
            }
        }
        // Longer codes go on in tables of their own.
        codes.fill_second(table, width, 0, code, entry, |first, place, more| {
            thens[first] = Then::new(SYMBOLS_AT + place, more, 0);
            thens[2 * place..][..1 << more].fill(next);
            part(width)
        });
    }
}

impl<U: Unit> Unpack<'_, '_, Whole, U> {
    /// Go on until the stream is done.
    #[inline(always)]
    pub fn finish(&mut self) -> Result<(), Stop> {
        while self.begin_symbols()? {
            loop {
                self.many_steps();
                if self.one_symbol()? {
                    break;
                }
            }
            self.end_block();
        }
        Ok(())
    }

    /// Decode symbols as long as the ends of the input and of the room are far, up to one that a step cannot do. That
    /// can be the end of the block, or an error.
    #[inline(always)]
    fn many_steps(&mut self) {
        let (tables, stream) = (&self.block.tables, &mut *self.stream);
        let bits = &mut stream.bits;
        let (Some(last_input), Some(last_room)) = (
            bits.stream.len().checked_sub(INPUT_AHEAD),
            self.room.checked_sub(ROOM_AHEAD),
        ) else {
            return;
        };
        if bits.next > last_input || stream.written > last_room || stream.open.1 > 0 {
            return;
        }
        let (input, start) = (bits.stream.as_ptr(), self.out);
        // SAFETY: all of them are in the input or in the room.
        let (ends, mut at) = unsafe {
            let ends = Ends {
                last: input.add(last_input),
                start,
                last_out: start.add(last_room),
                end: start.add(self.room),
            };
            let at = At {
                next: input.add(bits.next),
                ahead: bits.ahead,
                n: bits.n,
                out: start.add(stream.written),
                then: tables.first(),
            };
            (ends, at)
        };
        // SAFETY: the bits and the room are those of this stream, and the tables are for its symbols.
        unsafe {
            if tables.mostly_literals && at.then == tables.first() {
                literal_steps(tables, &ends, &mut at);
            } else {
                steps(tables, &ends, &mut at);
            }
        }
        // SAFETY: both are in the same input and in the same room as at the start.
        unsafe {
            bits.next = at.next.offset_from_unsigned(input);
            stream.written = at.out.offset_from_unsigned(start);
        }
        (bits.ahead, bits.n) = (at.ahead, at.n & 63);
        if at.then.open() > 0 {
            stream.open = (0, length_of(at.then.open()));
        } else if at.then != tables.first() {
            // This was a part of a longer code.
            bits.go_to(bits.at() - tables.width);
        }
    }
}

/// Where the loop is.
#[derive(Clone, Copy)]
struct At<U> {
    /// As in [`Bits`](codes::Bits), but only the lowest 6 bits of `n` count.
    next: *const u8,
    ahead: u64,
    n: u32,
    out: *mut U,
    /// Where the next look-up is.
    then: Then,
}

/// How far it can go.
struct Ends<U> {
    /// The last place from which on `INPUT_AHEAD` bytes can be read.
    last: *const u8,
    /// The first byte that came out.
    start: *mut U,
    /// The last place from which on a step can write.
    last_out: *mut U,
    end: *mut U,
}

impl<U> At<U> {
    /// As `Bits::refill`.
    ///
    /// # Safety
    /// `next` is not behind the last place for it.
    #[inline(always)]
    unsafe fn refill(&mut self) {
        // SAFETY: as above.
        let bytes = unsafe { self.next.cast::<[u8; INPUT_AHEAD]>().read() };
        self.ahead |= u64::from_le_bytes(bytes).wrapping_shl(self.n);
        self.next = self.next.wrapping_add(7 - (self.n >> 3 & 7) as usize);
        self.n |= 56;
    }

    #[inline(always)]
    fn drop(&mut self, bits: u8) {
        self.ahead >>= bits & 63;
        self.n = self.n.wrapping_sub(bits.into());
    }

    /// So many of the next bits.
    #[inline(always)]
    fn low(&self, bits: u32) -> usize {
        low(self.ahead, bits) as usize
    }
}

/// Go on step by step, until something comes that only [`Unpack::one_symbol`] can do.
///
/// # Safety
/// `at` is in a stream for whose symbols the tables are, and not behind its `ends`.
#[inline(always)]
unsafe fn steps<U: Unit>(tables: &Whole, ends: &Ends<U>, state: &mut At<U>) {
    let all = (&raw const *tables).cast::<u8>();
    // The compiler can keep a copy in registers.
    let mut at = *state;
    // One step. If it `$refills`, it does so while it waits for its entry, whose place needs no more bits than are
    // left.
    macro_rules! step {
        ($next:lifetime, $refills:expr) => {
            // SAFETY: a table has entries for so many bits, and those for what comes next are as far behind them as the
            // whole tables are from each other. There is room for a step, and what it reads is written, or room.
            unsafe {
                let table = all.add(at.then.table());
                let i = low(at.ahead, at.then.0) as usize;
                let entry = table.cast::<Step>().add(i);
                let next = table.byte_add(offset_of!(Whole, thens)).cast::<u32>().add(i);
                let (bits, next) = before_all_else((*entry).bits.into(), *next);
                if $refills {
                    at.refill();
                }
                let later = at.ahead >> (bits & 63);
                let (later, _) = before_all_else(later, 0);
                at.out.cast::<[U; 2]>().write((*entry).literals.map(U::from));
                let to = at.out.add((*entry).count.into());
                let distance = distance_of(at.ahead, bits, (*entry).code, (*entry).base);
                let length = usize::from((*entry).length) + at.then.open();
                let from = to.wrapping_sub(distance);
                if from < ends.start || distance < length || length > SHORT {
                    let end = longer(ends, to, distance, length);
                    if end.is_null() {
                        *state = at;
                        if !rare(tables, ends, state) {
                            return;
                        }
                        at = *state;
                        continue $next;
                    }
                    at.out = end;
                } else {
                    // Some of it can lie behind the bytes that are written, and nobody looks at what becomes of that.
                    to.cast::<[MaybeUninit<U>; SHORT]>()
                        .write(from.cast::<[MaybeUninit<U>; SHORT]>().read());
                    at.out = to.add(length);
                }
                at.ahead = later;
                at.n = at.n.wrapping_sub(bits as u32);
                at.then = Then(next);
            }
        };
    }
    'next: while at.next <= ends.last && at.out <= ends.last_out {
        // SAFETY: this is not behind the last place for it.
        unsafe { at.refill() };
        while at.next <= ends.last && at.out <= ends.last_out {
            step!('next, false);
            if at.out > ends.last_out {
                break;
            }
            step!('next, true);
        }
        break;
    }
    *state = at;
}

/// The same for blocks that are mostly literals. This guesses that one comes next, so nothing has to wait for the entry
/// except the next look-up.
///
/// # Safety
/// As for [`steps`], and `at` is not within a match or a code.
#[inline(always)]
unsafe fn literal_steps<U: Unit>(tables: &Whole, ends: &Ends<U>, state: &mut At<U>) {
    let all = (&raw const *tables.steps.as_ptr()).cast::<Step>();
    // SAFETY: the tables are that large.
    let symbols = unsafe { all.add(SYMBOLS_AT) };
    let width = tables.width as u32;
    let mut at = *state;
    'next: while at.next <= ends.last && at.out <= ends.last_out {
        // SAFETY: a table has entries for so many bits. There is room for the literals of some steps, and for a match
        // if it is looked at. The steps for literals take at most as many bits as there are.
        unsafe {
            at.refill();
            let entry = 'other: {
                macro_rules! literals {
                    ($refills:expr) => {
                        let entry = symbols.add(at.low(width));
                        let (bits, _) = before_all_else((*entry).bits.into(), 0);
                        if $refills {
                            at.refill();
                        }
                        let count = u16::from_le((&raw const (*entry).count).cast::<u16>().read());
                        if count.wrapping_sub(1) >= 2 {
                            break 'other entry;
                        }
                        at.out
                            .cast::<[U; 2]>()
                            .write((*entry).literals.map(U::from));
                        at.out = at.out.add(count.into());
                        at.drop(bits as u8);
                    };
                }
                while at.next <= ends.last && at.out <= ends.last_out {
                    literals!(false);
                    literals!(false);
                    literals!(false);
                    literals!(true);
                }
                break 'next;
            };
            // The entry is there already, but there may be too few bits for a match, which a literal can come before.
            // Then nobody has read any since the look at the end of the input.
            if at.n & 63 < MATCH_BITS {
                at.refill();
            }
            *state = at;
            let (bits, code, base) = ((*entry).bits, (*entry).code, (*entry).base);
            if code != OPEN {
                let distance = distance_of(at.ahead, bits.into(), code, base);
                at.out.cast::<[U; 2]>().write((*entry).literals.map(U::from));
                let to = at.out.add((*entry).count.into());
                at.out = copy(ends, to, distance, length_of((*entry).length.into()));
                at.drop(bits);
                if !at.out.is_null() {
                    continue;
                }
                at = *state;
            }
            at.then = tables.first();
            if !apart(tables, ends, &mut at) {
                return;
            }
        }
    }
    *state = at;
}

/// Return these two numbers, and let nothing that stands behind this happen before they are there.
///
/// The processor reads from memory in the order in which the instructions stand, as far as it can. The next step waits
/// for these numbers alone, but the compiler does not know that, and it would put them behind all others. That makes a
/// step take half as long again.
#[inline(always)]
#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
fn before_all_else(mut a: u64, mut b: u32) -> (u64, u32) {
    // SAFETY: this is a remark, which does nothing.
    #[allow(asm_sub_register, reason = "nobody reads the names of the registers")]
    unsafe {
        std::arch::asm!("/* {} {} */", inout(reg) a, inout(reg) b, options(nostack, preserves_flags));
    }
    (a, b)
}

/// Return these two numbers. What comes first is left to the compiler here.
#[inline(always)]
#[cfg(not(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri))))]
fn before_all_else(a: u64, b: u32) -> (u64, u32) {
    (a, b)
}

/// So many of the lowest bits, of which only the lowest byte counts.
#[inline(always)]
fn low(ahead: u64, bits: u32) -> u64 {
    // SAFETY: no entry has more.
    unsafe { assert_unchecked(bits & 0xff < 64) };
    ahead & !(u64::MAX << (bits & 0xff))
}

/// The distance of an entry, with the extra bits.
#[inline(always)]
fn distance_of(ahead: u64, bits: u64, code: u8, base: u16) -> usize {
    // SAFETY: as before.
    unsafe { assert_unchecked(code < 64) };
    (low(ahead, bits as u32) >> code) as usize + usize::from(base)
}

/// Copy a match of any kind. Returns its end, or null if it is no match, or too close to one of the ends.
///
/// # Safety
/// `to` is in the room.
#[inline(always)]
unsafe fn copy<U>(ends: &Ends<U>, to: *mut U, distance: usize, length: usize) -> *mut U {
    // SAFETY: both are in the same room.
    let (written, room) = unsafe { (to.offset_from_unsigned(ends.start), ends.end.offset_from_unsigned(to)) };
    if distance == 0 || distance > written || length + PIECE > room {
        return ptr::null_mut();
    }
    // SAFETY: the match begins in what is written, and there is room for it and one more piece.
    unsafe {
        let [distance, bytes, written] = [distance, length, written].map(|n| n * size_of::<U>());
        copy_match(to.cast(), distance, bytes, written);
        to.add(length)
    }
}

/// The same for a match in `steps` that is long, or that needs its own bytes. `length` is as in an entry.
#[cold]
#[inline(never)]
unsafe fn longer<U>(ends: &Ends<U>, to: *mut U, distance: usize, length: usize) -> *mut U {
    // SAFETY: as above.
    unsafe { copy(ends, to, distance, length_of(length)) }
}

/// Go on by one symbol with a closer look at it: a longer code, or a match whose distance or extra bits do not fit into
/// an entry. Returns `false` where that is not possible, and then `at` means nothing any more.
///
/// # Safety
/// `at` is in a stream for whose symbols the tables are, with room for a step.
#[inline(always)]
unsafe fn apart<U: Unit>(tables: &Whole, ends: &Ends<U>, at: &mut At<U>) -> bool {
    let first = tables.first();
    let mut length = length_of(at.then.open());
    let mut entry;
    // SAFETY: nothing here reads behind the last place for it. Both literals and a match have room.
    unsafe {
        if length == 0 {
            if at.next > ends.last {
                return false;
            }
            at.refill();
            let i = at.low(at.then.width());
            entry = tables.entry(at.then.table(), i);
            let mut then = tables.then(at.then, i);
            if entry.length == 0 && then.open() == 0 && then != first {
                // The code goes on in another table.
                at.drop(entry.bits);
                entry = tables.entry(then.table(), at.low(then.width()));
                then = first;
            }
            at.then = first;
            if entry.length == SPECIAL {
                let value = u16::from_ne_bytes(entry.literals);
                if value <= END {
                    return false;
                }
                at.drop(entry.bits);
                length = usize::from(value) + at.low(entry.count.into());
                at.drop(entry.count);
            } else {
                at.out.cast::<[U; 2]>().write(entry.literals.map(U::from));
                at.out = at.out.add(entry.count.into());
                length = length_of(then.open());
                if length == 0 {
                    // Literals, or a match with all that belongs to it.
                    let distance = distance_of(at.ahead, entry.bits.into(), entry.code, entry.base);
                    at.drop(entry.bits);
                    if entry.length > 0 {
                        at.out = copy(ends, at.out, distance, length_of(entry.length.into()));
                    }
                    return !at.out.is_null();
                }
                at.drop(entry.bits);
            }
        }
        entry = tables.entry(0, at.low(DISTANCE_WIDTH as u32));
        if entry.length == SPECIAL {
            // The place of a table for longer codes, or nothing.
            let place = u16::from_ne_bytes(entry.literals);
            if place > 0 {
                at.drop(DISTANCE_WIDTH as u8);
                entry = tables.entry(usize::from(place) * size_of::<Step>(), at.low(entry.count.into()));
            }
            if entry.length == SPECIAL {
                return false;
            }
        }
        let distance = distance_of(at.ahead, entry.bits.into(), entry.code, entry.base);
        at.drop(entry.bits);
        at.then = first;
        at.out = copy(ends, at.out, distance, length);
        !at.out.is_null()
    }
}

/// The same for [`steps`], where it is rare. If it returns `false`, nothing has changed.
///
/// # Safety
/// As above.
#[cold]
#[inline(never)]
unsafe fn rare<U: Unit>(tables: &Whole, ends: &Ends<U>, state: &mut At<U>) -> bool {
    let mut at = *state;
    // SAFETY: as above.
    let went_on = unsafe { apart(tables, ends, &mut at) };
    if went_on {
        *state = at;
    }
    went_on
}

impl Whole {
    /// Where the first look-up for a symbol is.
    #[inline(always)]
    fn first(&self) -> Then {
        Then::new(SYMBOLS_AT, self.width, 0)
    }

    /// The entry with this number in the table that begins so many bytes from the start.
    #[inline(always)]
    fn entry(&self, table: usize, i: usize) -> Step {
        // SAFETY: every number is an entry.
        unsafe { std::mem::transmute::<u64, Step>(self.steps[table / size_of::<Step>() + i]) }
    }

    /// What comes after such an entry.
    #[inline(always)]
    fn then(&self, now: Then, i: usize) -> Then {
        self.thens[now.table() / size_of::<Then>() + i]
    }
}
