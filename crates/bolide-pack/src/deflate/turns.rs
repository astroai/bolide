//! Loops for several streams in turns on one core.
//!
//! In a stream every look-up waits for the one before it, because nobody knows earlier where the next code begins. That
//! takes 7 cycles or more, in which the processor could do 30 other instructions. Here it takes them from the other
//! streams. But it has to guess at every branch, and a wrong guess throws away what it has done for all of them. So no
//! branch here depends on whether a literal or a match comes next: that only changes numbers, which say how far to go
//! on in the stream and in the output, and from where to copy. Only what is rare has a branch.
//!
//! What a step is made of was chosen by measurements, with real images on processors with 4 to 6 instructions per
//! cycle.

use std::hint::assert_unchecked;
use std::ptr;

use super::MOST_BITS;
use super::copy::{PIECE, copy_match};
use super::flat::{DISTANCE_ROOT, DISTANCES_AT, Distance, Flat, READ, ROOT, SHORT, STOPS_AT, Symbol};
use super::unpack::{Block, What};
use crate::wide::Work;

/// So many streams take turns.
pub const AT_ONCE: usize = 3;

/// The most extra bits of a distance.
const EXTRA: usize = 13;
/// Literals of a step that looks for them before it takes a symbol of any kind.
const LITERALS: usize = 2;
/// Literals of a step that takes nothing else.
const ONLY_LITERALS: usize = 5;
/// If fewer than so many of 2^15 symbols are matches, it is worth it to call every match something rare.
const HARDLY_ANY: u32 = 1 << MOST_BITS >> 8;

/// A step reads the bytes from its first bit on, and `Mixed` does so again after some literals.
const INPUT_AHEAD: usize = size_of::<u64>() + (LITERALS * ROOT).div_ceil(8);
/// A step writes less than this: a few literals, and a match behind them.
const ROOM_AHEAD: usize = 40;
/// So many bytes of room behind the end of what comes out are enough for the loops to go on until the end.
pub const SPARE: usize = ROOM_AHEAD;

const _: () = {
    // What is left of a read after one symbol of any kind is enough for some literals, and the other way around. That
    // it is enough for another symbol of any kind depends on the codes.
    assert!(ROOT + DISTANCE_ROOT + EXTRA + LITERALS * ROOT < READ);
    assert!(ONLY_LITERALS * ROOT < READ);
    assert!(2 * ONLY_LITERALS <= ROOM_AHEAD && 2 * LITERALS + 2 + SHORT <= ROOM_AHEAD && PIECE <= SPARE);
};

/// Where a stream is, and where it has to stop. Bits are counted from address 0, so that one number says where to read
/// and how far to shift.
#[derive(Clone, Copy)]
pub struct Lane {
    pub at: u64,
    pub out: *mut u8,
    /// The last bit from which on a step can read.
    last_at: u64,
    /// The first byte that came out.
    start: *mut u8,
    /// The last place from which on a step can write.
    last: *mut u8,
    end: *mut u8,
}

impl Lane {
    /// For the bit `at` of a stream and the place behind `written` bytes, if there is anything to do for the loops.
    ///
    /// # Safety
    /// `out` points to `room` bytes, and `written` are not more.
    #[inline(always)]
    pub unsafe fn new(stream: &[u8], at: usize, out: *mut u8, room: usize, written: usize) -> Option<Lane> {
        let input = stream.as_ptr().expose_provenance() as u64;
        // Then no number here is too large, and no place before the output is below 0.
        if input >> 60 != 0 || out.addr() < 1 << 16 {
            return None;
        }
        let last_byte = stream.len().checked_sub(INPUT_AHEAD)?;
        let last_room = room.checked_sub(ROOM_AHEAD)?;
        // SAFETY: all of them are in the room or at its end.
        let lane = unsafe {
            Lane {
                at: 8 * input + at as u64,
                out: out.add(written),
                last_at: 8 * (input + last_byte as u64) + 7,
                start: out,
                last: out.add(last_room),
                end: out.add(room),
            }
        };
        lane.can_go_on().then_some(lane)
    }

    /// Where the stream is, as for [`Lane::new`].
    #[inline(always)]
    pub fn place(&self, stream: &[u8]) -> (usize, usize) {
        let at = self.at - 8 * stream.as_ptr().addr() as u64;
        (at as usize, self.out.addr() - self.start.addr())
    }

    #[inline(always)]
    fn can_go_on(&self) -> bool {
        self.at <= self.last_at && self.out <= self.last
    }
}

/// The next bits from this one on, at least `READ`.
///
/// # Safety
/// They are in a stream of a [`Lane`], and so are the 7 bytes behind the first one.
#[inline(always)]
unsafe fn read(at: u64) -> u64 {
    let bytes = ptr::with_exposed_provenance::<[u8; 8]>((at >> 3) as usize);
    // SAFETY: as above.
    u64::from_le_bytes(unsafe { bytes.read() }) >> (at & 7)
}

/// Streams that take turns until one of them has to stop. That is always before a symbol, or at one of its ends. The
/// result is the number of this stream.
pub struct Turns<'r, const K: usize> {
    blocks: &'r [Block<Flat>; AT_ONCE],
    which: [usize; K],
    lanes: &'r mut [Lane; K],
}

impl<'r, const K: usize> Turns<'r, K> {
    /// Every stream goes on with the symbols of `which` block. If there are as many streams as blocks, each has the one
    /// with its own number.
    ///
    /// # Safety
    /// The tables are those for what comes next in the lanes, and nobody else uses their rooms.
    pub unsafe fn new(blocks: &'r [Block<Flat>; AT_ONCE], which: [usize; K], lanes: &'r mut [Lane; K]) -> Self {
        assert!(K < AT_ONCE || which.iter().enumerate().all(|(i, &which)| i == which));
        Turns { blocks, which, lanes }
    }
}

/// A step of a loop. `word` has the next bits, as many as it needs, and the step leaves as many to the next one. It
/// returns whether that can go on.
trait Step {
    /// # Safety
    /// `tables` are those of the block, and the lane can go on.
    unsafe fn step(tables: *const Flat, lane: &mut Lane, word: &mut u64) -> bool;
}

/// One symbol of any kind, for blocks in which two fit into a read.
struct Any;
/// Some literals, and one symbol of any kind.
struct Mixed;
/// Literals, for blocks with hardly anything else.
struct Literals;

impl Step for Any {
    #[inline(always)]
    unsafe fn step(tables: *const Flat, lane: &mut Lane, word: &mut u64) -> bool {
        // SAFETY: a symbol takes no more bits than are left of the last read, and this one has enough for the next.
        unsafe {
            // This read does not have to wait for the symbol, and is done when the next step needs it.
            let next = read(lane.at);
            any(tables, lane, word, next) || rare_and_on(tables, lane, word)
        }
    }
}

impl Step for Mixed {
    #[inline(always)]
    unsafe fn step(tables: *const Flat, lane: &mut Lane, word: &mut u64) -> bool {
        // SAFETY: there are enough bits after each read, as is checked above.
        unsafe {
            let next = read(lane.at);
            let mut taken = 0;
            literals::<LITERALS>(tables, lane, word, &mut taken);
            lane.at += u64::from(taken);
            *word = next >> (taken & 63);
            let next = read(lane.at);
            any(tables, lane, word, next) || rare_and_on(tables, lane, word)
        }
    }
}

impl Step for Literals {
    #[inline(always)]
    unsafe fn step(tables: *const Flat, lane: &mut Lane, word: &mut u64) -> bool {
        // SAFETY: as above.
        unsafe {
            *word = read(lane.at);
            let mut taken = 0;
            let is_literal = literals::<ONLY_LITERALS>(tables, lane, word, &mut taken);
            lane.at += u64::from(taken);
            is_literal || rare_and_on(tables, lane, word)
        }
    }
}

/// The entry for these bits.
#[inline(always)]
unsafe fn symbol(tables: *const Flat, word: u64) -> *const Symbol {
    // SAFETY: the first table has so many entries.
    unsafe {
        (&raw const (*tables).symbols)
            .cast::<Symbol>()
            .add(word as usize & ((1 << ROOT) - 1))
    }
}

/// Up to `N` entries for literals. Where something else comes, it stays there. Returns whether the last one was for
/// literals.
#[inline(always)]
unsafe fn literals<const N: usize>(tables: *const Flat, lane: &mut Lane, word: &mut u64, taken: &mut u32) -> bool {
    let mut count = 0;
    for _ in 0..N {
        // SAFETY: there is room for all of them.
        unsafe {
            let symbol = symbol(tables, *word);
            lane.out.cast::<[u8; 2]>().write((*symbol).value.to_le_bytes());
            let on = u32::from((*symbol).on);
            count = usize::from((*symbol).count);
            lane.out = lane.out.add(count);
            *word >>= on & 63;
            *taken += on;
        }
    }
    count > 0
}

/// One entry for literals, or a match, which can have a literal before it. A literal alone is a match without any
/// bytes. After it, `word` has the bits that are left of `next`, which was read at the start. If something rare comes,
/// this returns `false`, and what it wrote does not count.
///
/// The processor can only look at so many instructions at once, so each one less makes this faster. That is why every
/// field is read for itself, and why the two checks stay apart.
#[inline(always)]
unsafe fn any(tables: *const Flat, lane: &mut Lane, word: &mut u64, next: u64) -> bool {
    // SAFETY: an entry of the first table is for no more than 2 literals and `SHORT` bytes of a match, and there is
    // room for both. The bytes of the match are read only if they are behind the start.
    unsafe {
        let symbol = symbol(tables, *word);
        let bits = u32::from((*symbol).bits);
        let rest = *word >> (bits & 63);
        lane.out.cast::<[u8; 2]>().write((*symbol).value.to_le_bytes());
        let to = lane.out.add((*symbol).count.into());

        let index = (rest as usize | DISTANCES_AT | STOPS_AT) & usize::from((*symbol).mask);
        let entry = (&raw const (*tables).distances).cast::<Distance>().add(index);
        let (more, code) = (u32::from((*entry).bits), u32::from((*entry).code));
        assert_unchecked(more < 32);
        assert_unchecked(code < 32);
        let distance = (((rest as u32 & !(u32::MAX << more)) + (*entry).base) >> code) as usize;
        let from = to.wrapping_sub(distance);
        if from < lane.start {
            return false;
        }
        to.cast::<[u8; SHORT]>().write(from.cast::<[u8; SHORT]>().read());
        let length = usize::from((*symbol).length);
        // The match would need its own bytes, or it is none.
        if distance < length {
            return false;
        }
        lane.out = to.add(length);
        lane.at += u64::from(bits + more);
        *word = next >> ((bits + more) & 63);
    }
    true
}

/// Get over something rare, and read the bits behind it. Returns whether the loop can go on.
#[inline(always)]
unsafe fn rare_and_on(tables: *const Flat, lane: &mut Lane, word: &mut u64) -> bool {
    // SAFETY: as for a step.
    unsafe {
        let can_go_on;
        (lane.at, lane.out, can_go_on) = rare(&*tables, *lane);
        if !can_go_on || lane.at > lane.last_at {
            return false;
        }
        *word = read(lane.at);
    }
    true
}

/// Go on for some symbols up to the first match, which can be of any kind. Returns where that is, and whether a symbol
/// comes there that nobody has to look at more closely: the end of a block, an error, or the last bytes.
#[cold]
#[inline(never)]
unsafe fn rare(tables: &Flat, mut lane: Lane) -> (u64, *mut u8, bool) {
    /// A wrong guess costs as much as some literals, and there can be several with long codes in a row.
    const LITERALS: usize = 2;
    for _ in 0..LITERALS {
        if !lane.can_go_on() {
            break;
        }
        // SAFETY: the lane can go on.
        let word = unsafe { read(lane.at) };
        let (entry, start) = tables.entry(word);
        if entry.count > 0 {
            // SAFETY: there is room for a step.
            unsafe {
                lane.out.cast::<[u8; 2]>().write(entry.value.to_le_bytes());
                lane.out = lane.out.add(entry.count.into());
            }
            lane.at += (start + usize::from(entry.on)) as u64;
            continue;
        }
        let length = entry.found(word, start);
        let What::Number = length.what else {
            return (lane.at, lane.out, false);
        };
        // The bits of the longest length and the longest distance are fewer than those of a read.
        let distance = tables.distance_of(word >> length.bits);
        let written = lane.out.addr() - lane.start.addr();
        let is_there = matches!(distance.what, What::Number) && distance.value <= written;
        if !is_there || length.value + PIECE > lane.end.addr() - lane.out.addr() {
            return (lane.at, lane.out, false);
        }
        // SAFETY: the match begins in what is written, and there is room for it and one more piece.
        unsafe {
            copy_match(lane.out, distance.value, length.value, written);
            lane.out = lane.out.add(length.value);
        }
        lane.at += u64::from(length.bits + distance.bits);
        if length.value <= SHORT {
            break;
        }
    }
    (lane.at, lane.out, true)
}

macro_rules! turns {
    ($k:literal: $($i:literal $lane:ident $tables:ident $word:ident)*) => {
        impl Turns<'_, $k> {
            #[inline(always)]
            fn go<S: Step>(self) -> usize {
                // Everything is in variables of its own, which the compiler can keep in registers. Of all blocks it
                // needs only one address, because it knows how far they are from each other.
                $(
                    let mut $lane = self.lanes[$i];
                    let $tables = &raw const self.blocks[if $k == AT_ONCE { $i } else { self.which[$i] }].tables;
                    // SAFETY: every lane can go on at the start.
                    let mut $word = unsafe { read($lane.at) };
                )*
                let stopped = loop {
                    // SAFETY: this looks if the lane can go on.
                    $(if !($lane.can_go_on() && unsafe { S::step($tables, &mut $lane, &mut $word) }) {
                        break $i;
                    })*
                };
                *self.lanes = [$($lane),*];
                stopped
            }
        }

        impl Work for Turns<'_, $k> {
            type Result = usize;

            #[inline(always)]
            fn run(self) -> usize {
                let tables = self.which.map(|which| &self.blocks[which].tables);
                if tables.iter().all(|tables| tables.fits_twice) {
                    self.go::<Any>()
                } else if tables.iter().all(|tables| tables.matches < HARDLY_ANY) {
                    self.go::<Literals>()
                } else {
                    self.go::<Mixed>()
                }
            }
        }
    };
}
turns!(1: 0 lane_0 tables_0 word_0);
turns!(2: 0 lane_0 tables_0 word_0 1 lane_1 tables_1 word_1);
turns!(3: 0 lane_0 tables_0 word_0 1 lane_1 tables_1 word_1 2 lane_2 tables_2 word_2);
