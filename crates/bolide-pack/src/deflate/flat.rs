//! Tables for the loops of [`super::turns`]. An entry holds everything that a step needs, ready for use, and in fields
//! of their own: bits to mask and to shift take instructions, and here there are never enough of them.

use super::codes::{self, BlockCodes, Codes, SYMBOLS, double, turned};
use super::unpack::{Found, Tables, What};
use super::{DISTANCES, LENGTHS, MOST_BITS};

/// So many bits of the stream are the index into a table. With one more, the tables of several streams would not leave
/// much of the first cache to anything else.
pub const ROOT: usize = 10;
pub const DISTANCE_ROOT: usize = 8;
/// Where the entries for distances begin, behind the one for everything that is no match.
pub const DISTANCES_AT: usize = 256;
/// The place of an entry that stops the loops, behind the first table.
pub const STOPS_AT: usize = DISTANCES_AT + (1 << DISTANCE_ROOT);

/// A read of the steps gives so many bits or more.
pub const READ: usize = 57;
/// The steps copy so many bytes for each match. Longer ones are rare.
pub const SHORT: usize = 32;
/// How far before the place behind a literal the steps look for a match that is not there. Bytes from there have been
/// in the cache for a while, so nothing waits for them.
pub const ELSEWHERE: usize = 64;

/// What comes next in the stream: one or two literals, a length, a literal and the length behind it, or something rare.
#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct Symbol {
    /// How many bits the literals take, and how many there are. A step for literals goes on by as many, so it stays
    /// where it is when something else comes.
    pub on: u8,
    pub count: u8,
    /// Two literals. For something rare the base of a length, and from bit `ABOVE` on the number of its extra bits, or
    /// the place of a second table, and from there on how many bits select an entry of it.
    pub value: u16,
    /// How many bits of the stream it takes, with the extra ones. For something rare only those of the code.
    pub bits: u8,
    /// The length of a match, 0 for literals, and for something rare what it is.
    pub length: u8,
    /// The bits that count of an index into the entries for distances: `MATCH`, `RARE`, or 0 for literals.
    pub mask: u16,
}

pub const MATCH: u16 = (STOPS_AT - 1) as u16;
pub const RARE: u16 = STOPS_AT as u16;
const ABOVE: usize = 12;
const NOTHING: u8 = 252;
const END: u8 = 253;
const LONG: u8 = 254;
const SECOND: u8 = 255;

/// What comes next behind a length.
#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct Distance {
    /// How many bits of the stream it takes, with the extra ones, or how many select an entry of a second table.
    pub bits: u8,
    /// How many of them are the code, or `NOWHERE` for what is no distance. That makes a distance of 0, which is
    /// shorter than any match.
    pub code: u8,
    what: u8,
    /// The base of the distance, above as many bits as the code has, or the place of the second table.
    pub base: u32,
}

const NOWHERE: u8 = 31;
const IS_THERE: u8 = 0;
const IS_NOT: u8 = 1;
const IS_SECOND: u8 = 2;

pub struct Flat {
    /// How many of 2^15 symbols are matches, going by the lengths of their codes.
    pub matches: u32,
    /// Whether one read gives enough for two symbols of any kind that is not rare.
    pub fits_twice: bool,
    pub symbols: [Symbol; codes::table_size(SYMBOLS, ROOT, 0)],
    /// The first entry is for everything that is no match, those from `DISTANCES_AT` on are the first table, the one at
    /// `STOPS_AT` is for what is rare, and then come the second tables.
    pub distances: [Distance; DISTANCES_AT + codes::table_size(codes::DISTANCES, DISTANCE_ROOT, 1)],
}

/// Entries for two symbols pay for themselves in blocks that have more bits than this.
const WORTH_TWO: usize = 4096;
/// When more than so many of 2^15 symbols are matches, it does not pay to look for literals before each of them.
const MANY_MATCHES: u32 = (1 << MOST_BITS) * 4 / 10;

/// What an entry can have behind a literal, if the bits of both are few enough.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Behind {
    Nothing,
    Literals,
    /// Literals and lengths.
    Both,
}

impl Symbol {
    const NONE: Symbol = Symbol {
        on: 0,
        count: 0,
        value: 0,
        bits: 0,
        length: NOTHING,
        mask: RARE,
    };

    #[inline(always)]
    fn literals(value: u16, count: u8, bits: usize) -> Symbol {
        Symbol {
            on: bits as u8,
            count,
            value,
            bits: bits as u8,
            length: 0,
            mask: 0,
        }
    }

    #[inline(always)]
    fn short(length: u16, bits: usize) -> Symbol {
        Symbol {
            bits: bits as u8,
            length: length as u8,
            mask: MATCH,
            ..Symbol::NONE
        }
    }

    /// A length, whose bits are the last of these, behind a literal with so many.
    #[inline(always)]
    fn short_behind(literal: u16, on: usize, length: u16, bits: usize) -> Symbol {
        Symbol {
            on: on as u8,
            count: 1,
            value: literal,
            ..Symbol::short(length, bits)
        }
    }

    /// The entry of a symbol whose code has so many bits, or so many after those that led to its table.
    #[inline(always)]
    fn new(symbol: usize, bits: usize) -> Symbol {
        let rare = |length, value| Symbol {
            bits: bits as u8,
            length,
            value,
            ..Symbol::NONE
        };
        match symbol {
            0..256 => Symbol::literals(symbol as u16, 1, bits),
            256 => rare(END, 0),
            _ => match LENGTHS.get(symbol - 257) {
                Some(&(base, extra)) => rare(LONG, base | u16::from(extra) << ABOVE),
                None => rare(NOTHING, 0),
            },
        }
    }

    /// The entry for longer codes, whose table is at this `place`.
    #[inline(always)]
    fn second(place: usize, width: usize) -> Symbol {
        Symbol {
            bits: ROOT as u8,
            length: SECOND,
            value: (place | width << ABOVE) as u16,
            ..Symbol::NONE
        }
    }

    /// What comes next when it is no literal. `start` bits before those of the entry led to it.
    #[inline(always)]
    pub fn found(self, ahead: u64, start: usize) -> Found {
        // The entry of a short length does not say how many of its bits are the code. That is only of interest when
        // some of them are missing, and then it makes no difference which.
        let code = start as u32 + u32::from(self.bits);
        let mut found = Found {
            what: What::Number,
            code,
            bits: code,
            value: self.length.into(),
        };
        match self.length {
            END => found.what = What::End,
            NOTHING => found.what = What::Nothing,
            LONG => {
                let (base, extra) = self.parts();
                found.value = base + ((ahead >> code) as usize & ((1 << extra) - 1));
                found.bits += extra as u32;
            }
            _ => {}
        }
        found
    }

    /// `value` without what is above, and that.
    #[inline(always)]
    fn parts(self) -> (usize, usize) {
        let value = usize::from(self.value);
        (value & ((1 << ABOVE) - 1), value >> ABOVE)
    }
}

impl Distance {
    /// What the steps find for a literal: no bits, and a place from which they can copy something.
    const ELSEWHERE: Distance = Distance {
        bits: 0,
        code: 0,
        what: IS_THERE,
        base: ELSEWHERE as u32,
    };

    #[inline(always)]
    const fn none(bits: usize) -> Distance {
        Distance {
            bits: bits as u8,
            code: NOWHERE,
            what: IS_NOT,
            base: 0,
        }
    }

    #[inline(always)]
    fn new(distance: usize, bits: usize) -> Distance {
        match DISTANCES.get(distance) {
            Some(&(base, extra)) => Distance {
                bits: bits as u8 + extra,
                code: bits as u8,
                what: IS_THERE,
                base: u32::from(base) << bits,
            },
            None => Distance::none(bits),
        }
    }

    #[inline(always)]
    fn second(place: usize, width: usize) -> Distance {
        Distance {
            bits: width as u8,
            what: IS_SECOND,
            base: place as u32,
            ..Distance::none(0)
        }
    }
}

impl Flat {
    /// The entry for these bits, and after how many of them its own ones begin.
    #[inline(always)]
    pub fn entry(&self, ahead: u64) -> (Symbol, usize) {
        let entry = self.symbols[ahead as usize % (1 << ROOT)];
        if entry.length != SECOND {
            return (entry, 0);
        }
        let (place, width) = entry.parts();
        (
            self.symbols[place + ((ahead >> ROOT) as usize & ((1 << width) - 1))],
            ROOT,
        )
    }
}

impl Tables for Flat {
    const EMPTY: Self = Flat {
        matches: 0,
        fits_twice: false,
        symbols: [Symbol::NONE; _],
        distances: [Distance::none(0); _],
    };

    #[inline(always)]
    fn fill(&mut self, codes: &BlockCodes, bits: usize) {
        self.matches = codes.matches();
        self.fits_twice = self.matches > MANY_MATCHES;
        let behind = match self.fits_twice {
            _ if bits <= WORTH_TWO => Behind::Nothing,
            true => Behind::Both,
            // The steps look for literals first, and then there is hardly ever another one before a length.
            false => Behind::Literals,
        };
        let most = most_bits(&codes.distances, self.fits_twice);
        fill_symbols(&codes.symbols, &mut self.symbols, behind, most);
        self.distances[0] = Distance::ELSEWHERE;
        let (none, table) = (Distance::none(1), &mut self.distances[DISTANCES_AT..]);
        codes
            .distances
            .fill(table, DISTANCE_ROOT, 1, none, Distance::new, |_, place, width| {
                Distance::second(place, width)
            });
        self.distances[STOPS_AT] = Distance::none(0);
    }

    #[inline(always)]
    fn symbol(&self, _: &BlockCodes, ahead: u64) -> Found {
        let (entry, start) = self.entry(ahead);
        if entry.count > 0 {
            // Of two symbols only the first one.
            return Found::literal(entry.value as u8);
        }
        entry.found(ahead, start)
    }

    #[inline(always)]
    fn distance(&self, _: &BlockCodes, ahead: u64) -> Found {
        self.distance_of(ahead)
    }
}

impl Flat {
    /// What comes next behind a length.
    #[inline(always)]
    pub fn distance_of(&self, mut ahead: u64) -> Found {
        let distances = &self.distances[DISTANCES_AT..];
        let mut entry = distances[ahead as usize % (1 << DISTANCE_ROOT)];
        let mut start = 0;
        if entry.what == IS_SECOND {
            start = DISTANCE_ROOT as u32;
            ahead >>= DISTANCE_ROOT;
            entry = distances[entry.base as usize + (ahead as usize & ((1 << entry.bits) - 1))];
        }
        let is_there = entry.what == IS_THERE;
        Found {
            what: if is_there { What::Number } else { What::Nothing },
            code: start + u32::from(if is_there { entry.code } else { entry.bits }),
            bits: start + u32::from(entry.bits),
            value: entry.distance(ahead),
        }
    }
}

impl Distance {
    /// The distance, with the extra bits after its code.
    #[inline(always)]
    pub fn distance(self, ahead: u64) -> usize {
        (((ahead as u32 & !(u32::MAX << (self.bits & 31))) + self.base) >> (self.code & 31)) as usize
    }
}

/// The most bits of a length that is not rare. If it `fits_twice`, two symbols of any kind fit into what one read
/// gives.
#[inline(always)]
fn most_bits(distances: &Codes<{ codes::DISTANCES }>, fits_twice: bool) -> usize {
    if !fits_twice {
        return ROOT;
    }
    // The last distance of each length of codes has the most extra bits.
    let bits = |bits: usize| {
        let last = distances.of(bits).last()?;
        Some(bits + usize::from(DISTANCES.get(usize::from(*last))?.1))
    };
    let longest = (1..=DISTANCE_ROOT).filter_map(bits).max().unwrap_or(0);
    ROOT.min((READ - 1) / 2 - longest)
}

/// Fill the table for symbols. An entry stands for a literal and what is `behind` it when all bits of both fit into
/// `ROOT` ones. A length is there with each value of its extra bits, unless it is rare. It is if it takes more bits
/// than `most`.
#[inline(always)]
fn fill_symbols(codes: &Codes<SYMBOLS>, table: &mut [Symbol], behind: Behind, most: usize) {
    /// All lengths from this symbol on are longer than `SHORT`.
    const LONG_LENGTHS: usize = {
        let mut i = 0;
        while LENGTHS[i].0 as usize <= SHORT {
            i += 1;
        }
        257 + i
    };
    let none = Symbol {
        bits: 1,
        ..Symbol::NONE
    };
    if codes.fill_incomplete(table, ROOT, none, Symbol::new) {
        return;
    }
    // The codes of the literals, and where those with each length are.
    let (mut literals, mut n_literals) = ([(0_u16, 0_u16); 256], 0);
    let mut literals_of = [(0, 0); MOST_BITS + 1];
    // The codes of lengths with extra bits, how many bits they have without and with these, and the shortest length.
    let (mut lengths, mut n_lengths) = ([(0_u16, 0_u8, 0_u8, 0_u16); LONG_LENGTHS - 257], 0);
    // Short lengths with all their bits, and where those with as many are.
    let (mut shorts, mut n_shorts) = ([(0_u16, 0_u16); SHORT], 0);
    let mut shorts_of = [(0, 0); MOST_BITS + 1];
    let mut code = 0;
    for bits in 1..=ROOT {
        double(table, bits);
        code *= 2;
        let before = (n_literals, n_shorts);
        for &symbol in codes.of(bits) {
            let (turned, symbol) = (turned(code, bits), usize::from(symbol));
            code += 1;
            table[turned] = Symbol::new(symbol, bits);
            if symbol < 256 {
                literals[n_literals] = (turned as u16, symbol as u16);
                n_literals += 1;
            } else if (257..LONG_LENGTHS).contains(&symbol) {
                let (least, extra) = LENGTHS[symbol - 257];
                let all = bits as u8 + extra;
                if usize::from(all) > most {
                    // It stays rare.
                } else if extra == 0 {
                    shorts[n_shorts] = (turned as u16, least);
                    n_shorts += 1;
                } else {
                    lengths[n_lengths] = (turned as u16, bits as u8, all, least);
                    n_lengths += 1;
                }
            }
        }
        for &(code, start, all, least) in &lengths[..n_lengths] {
            if usize::from(all) == bits {
                for more in 0..1 << (all - start) {
                    if usize::from(least + more) <= SHORT {
                        shorts[n_shorts] = (code | more << start, least + more);
                        n_shorts += 1;
                    }
                }
            }
        }
        for &(code, length) in &shorts[before.1..n_shorts] {
            table[usize::from(code)] = Symbol::short(length, bits);
        }
        literals_of[bits] = (before.0, n_literals);
        shorts_of[bits] = (before.1, n_shorts);
        if behind == Behind::Nothing {
            continue;
        }
        for first in 1..bits {
            let of = |bounds: &[(usize, usize)], bits: usize| bounds[bits].0..bounds[bits].1;
            for &(code, literal) in &literals[of(&literals_of, first)] {
                for &(next_code, next) in &literals[of(&literals_of, bits - first)] {
                    let place = usize::from(code | next_code << first);
                    table[place] = Symbol::literals(literal | next << 8, 2, bits);
                }
                if behind == Behind::Both && bits <= most {
                    for &(next_code, length) in &shorts[of(&shorts_of, bits - first)] {
                        let place = usize::from(code | next_code << first);
                        table[place] = Symbol::short_behind(literal, first, length, bits);
                    }
                }
            }
        }
    }
    codes.fill_second(table, ROOT, 0, code, Symbol::new, |_, place, width| {
        Symbol::second(place, width)
    });
}
