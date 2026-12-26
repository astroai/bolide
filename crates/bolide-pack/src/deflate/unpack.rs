//! From DEFLATE, as [RFC 1951](https://www.rfc-editor.org/rfc/rfc1951) defines it, to bytes: blocks, and single symbols
//! with a look at both ends before every step.
//!
//! All input is there from the start, so nothing has to be kept between calls. The loops that take many symbols at once
//! have tables of their own: [`super::whole`] is for a stream that is alone, and [`super::turns`] for several at once.

use super::Trouble::{self, Cut, Invalid};
use super::codes::{Bits, BlockCodes};

/// Why the decoder stops before the end of the stream.
#[derive(Clone, Copy, Debug)]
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

impl From<Stop> for Trouble {
    fn from(stop: Stop) -> Trouble {
        match stop {
            Stop::Trouble(trouble) => trouble,
            Stop::Full => Trouble::TooLong,
        }
    }
}

/// Tables that say what the next bits of a stream stand for.
pub trait Tables {
    const EMPTY: Self;

    /// Make them for the codes of a block that has about so many bits. A long one is worth more work.
    fn fill(&mut self, codes: &BlockCodes, bits: usize);
    /// What comes next when a symbol does.
    fn symbol(&self, codes: &BlockCodes, ahead: u64) -> Found;
    /// The same behind a length.
    fn distance(&self, codes: &BlockCodes, ahead: u64) -> Found;
}

/// What the next bits of a stream stand for.
pub struct Found {
    pub what: What,
    /// How many bits the code has, and how many it takes with the extra ones. For a literal nobody knows, because its
    /// entry can be for two.
    pub code: u32,
    pub bits: u32,
    pub value: usize,
}

pub enum What {
    Literal,
    /// A length or a distance.
    Number,
    End,
    Nothing,
}

impl Found {
    /// No code begins like this, and that is so from the first bit on.
    pub const NOTHING: Found = Found {
        what: What::Nothing,
        code: 1,
        bits: 1,
        value: 0,
    };

    /// A code of so many bits, for a number with this base and so many extra bits behind the code.
    #[inline(always)]
    pub fn new(what: What, ahead: u64, code: usize, base: u16, extra: u8) -> Found {
        Found {
            what,
            code: code as u32,
            bits: code as u32 + u32::from(extra),
            value: usize::from(base) + ((ahead >> code) as usize & ((1 << extra) - 1)),
        }
    }

    #[inline(always)]
    pub fn literal(value: u8) -> Found {
        Found {
            what: What::Literal,
            code: 0,
            bits: 0,
            value: value.into(),
        }
    }
}

/// What there is to know about a block with codes.
pub struct Block<T> {
    pub codes: BlockCodes,
    pub tables: T,
}

impl<T: Tables> Block<T> {
    pub const EMPTY: Self = Block {
        codes: BlockCodes::NONE,
        tables: T::EMPTY,
    };
}

/// Where a stream is.
pub struct Stream<'a> {
    pub bits: Bits<'a>,
    place: Place,
    /// Whether no other block comes after this one.
    pub is_last: bool,
    /// No block begins at this bit or behind it.
    pub stop: usize,
    /// At which bit the symbols of this block began, and how many bits those of the one before had.
    began: usize,
    before: usize,
    /// A match that is not written yet: its distance and how many bytes are left. The distance is 0 if it comes next.
    pub open: (usize, usize),
    /// How many bytes came out.
    pub written: usize,
}

#[derive(Clone, Copy)]
enum Place {
    /// The next block has not begun yet.
    Between,
    /// So many bytes are left of a block without codes.
    Stored(usize),
    Symbols,
}

impl<'a> Stream<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Stream {
            bits: Bits::new(bytes),
            place: Place::Between,
            is_last: false,
            stop: usize::MAX,
            began: 0,
            before: usize::MAX,
            open: (0, 0),
            written: 0,
        }
    }
}

/// What a byte becomes: the same byte, or a larger number, because others stand for something else.
pub trait Unit: Copy + From<u8> {
    /// Write all of these bytes.
    ///
    /// # Safety
    /// There is room for them.
    unsafe fn write_all(out: *mut Self, bytes: &[u8]);
}

impl Unit for u8 {
    #[inline(always)]
    unsafe fn write_all(out: *mut u8, bytes: &[u8]) {
        // SAFETY: as above.
        unsafe { out.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
    }
}

impl Unit for u16 {
    #[inline(always)]
    unsafe fn write_all(out: *mut u16, bytes: &[u8]) {
        for (i, &byte) in bytes.iter().enumerate() {
            // SAFETY: as above.
            unsafe { out.add(i).write(byte.into()) };
        }
    }
}

/// Goes on with a stream.
pub struct Unpack<'r, 'a, T, U = u8> {
    pub stream: &'r mut Stream<'a>,
    pub block: &'r mut Block<T>,
    pub out: *mut U,
    pub room: usize,
}

impl<'r, 'a, T: Tables, U: Unit> Unpack<'r, 'a, T, U> {
    /// # Safety
    /// `out` points to room for `room` bytes or numbers, which nobody else uses as long as this lives. The first ones are
    /// those that came out of this stream. `block` is the one that this stream was with before.
    pub unsafe fn new(stream: &'r mut Stream<'a>, block: &'r mut Block<T>, out: *mut U, room: usize) -> Self {
        assert!(stream.written <= room);
        Unpack {
            stream,
            block,
            out,
            room,
        }
    }

    /// Go on to the next symbols, and write what comes before them. Returns whether there are any more.
    #[inline(always)]
    pub fn begin_symbols(&mut self) -> Result<bool, Stop> {
        loop {
            match self.stream.place {
                Place::Between if self.stream.is_last || self.stream.bits.at() >= self.stream.stop => return Ok(false),
                Place::Between => self.begin_block()?,
                Place::Stored(left) => self.stored(left)?,
                Place::Symbols => return Ok(true),
            }
        }
    }

    pub fn end_block(&mut self) {
        self.stream.place = Place::Between;
        self.stream.before = self.stream.bits.at() - self.stream.began;
    }

    #[inline(always)]
    fn begin_block(&mut self) -> Result<(), Trouble> {
        let (
            Stream {
                bits,
                place,
                is_last,
                began,
                before,
                ..
            },
            Block { codes, tables },
        ) = (&mut *self.stream, &mut *self.block);
        bits.refill();
        *is_last = bits.take(1)? == 1;
        let has_others = match bits.take(2)? {
            0 => {
                let start = bits.finish_byte();
                let &[a, b, c, d] = bits.stream[start..].first_chunk().ok_or(Cut)?;
                let size = u16::from_le_bytes([a, b]);
                if size != !u16::from_le_bytes([c, d]) {
                    return Err(Invalid);
                }
                bits.next += 4;
                *place = Place::Stored(size.into());
                return Ok(());
            }
            1 => codes.fix(),
            2 => {
                codes.read(bits)?;
                true
            }
            _ => return Err(Invalid),
        };
        *began = bits.at();
        if has_others {
            // Nobody knows how long the block is, but most of them are as long as the one before.
            tables.fill(codes, (8 * bits.stream.len() - *began).min(*before));
        }
        *place = Place::Symbols;
        Ok(())
    }

    /// Write bytes that do not come out of a table.
    #[inline(always)]
    fn stored(&mut self, left: usize) -> Result<(), Stop> {
        let Stream {
            bits, place, written, ..
        } = &mut *self.stream;
        let rest = &bits.stream[bits.next..];
        let n = left.min(rest.len()).min(self.room - *written);
        // SAFETY: there is room for `n` more behind those that are written.
        unsafe { U::write_all(self.out.add(*written), &rest[..n]) };
        *written += n;
        bits.next += n;
        *place = Place::Stored(left - n);
        match left - n {
            0 => *place = Place::Between,
            _ if n == rest.len() => return Err(Cut.into()),
            _ => return Err(Stop::Full),
        }
        Ok(())
    }

    /// Decode one symbol, or write the rest of a match. Returns whether the block is done.
    #[inline(always)]
    pub fn one_symbol(&mut self) -> Result<bool, Stop> {
        let Stream {
            bits, open, written, ..
        } = &mut *self.stream;
        if open.1 == 0 {
            bits.refill();
            let symbol = self.block.tables.symbol(&self.block.codes, bits.ahead);
            if let What::Literal = symbol.what {
                let code = self.block.codes.length_of[symbol.value].into();
                if code <= bits.n && *written == self.room {
                    return Err(Stop::Full);
                }
                bits.drop(code)?;
                // SAFETY: there is room for one more byte.
                unsafe { self.out.add(*written).write((symbol.value as u8).into()) };
                *written += 1;
                return Ok(false);
            }
            if symbol.code > bits.n {
                return Err(Cut.into());
            }
            match symbol.what {
                What::End => {
                    bits.drop(symbol.code)?;
                    return Ok(true);
                }
                What::Nothing => return Err(Invalid.into()),
                _ => bits.drop(symbol.bits)?,
            }

            *open = (0, symbol.value);
        }
        if open.0 == 0 {
            bits.refill();
            let distance = self.block.tables.distance(&self.block.codes, bits.ahead);
            if distance.code > bits.n {
                return Err(Cut.into());
            }
            if let What::Nothing = distance.what {
                return Err(Invalid.into());
            }
            bits.drop(distance.bits)?;
            if distance.value > *written {
                return Err(Invalid.into());
            }
            open.0 = distance.value;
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
}
