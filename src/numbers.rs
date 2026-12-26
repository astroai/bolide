//! Numbers as FITS files store them, big-endian, and what a request gets for them.
//!
//! The loops are simple on purpose: the compiler turns them into vector instructions.

use bolide_pack::wide::{Work, with_wide_vectors};

use crate::fits::Header;
use crate::kernels::{Kernels, Scaling, ZERO_CODE, prefetch};
use crate::layout::Layout;
use crate::plain::{LONG_ROW, ROW_START, ROWS_AHEAD};
use crate::{Result, dither, file_error};

/// The type of a stored number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    U8,
    I16,
    I32,
    I64,
    F32,
    F64,
}

impl Kind {
    /// The type that BITPIX or ZBITPIX names.
    pub fn of_header(header: &Header, keyword: &str) -> Result<Kind> {
        Ok(match header.integer(keyword)? {
            Some(8) => Kind::U8,
            Some(16) => Kind::I16,
            Some(32) => Kind::I32,
            Some(64) => Kind::I64,
            Some(-32) => Kind::F32,
            Some(-64) => Kind::F64,
            other => return Err(file_error!("{keyword} = {} is not a type", other.unwrap_or_default())),
        })
    }

    pub fn size(self) -> usize {
        Type::from(self).size()
    }

    pub fn is_float(self) -> bool {
        Type::from(self).is_float()
    }
}

/// `bl_type`: the type of a number in memory.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Type {
    U8 = 1,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
}

impl Type {
    pub const ALL: [Type; 10] = {
        use Type::*;
        [U8, I8, U16, I16, U32, I32, U64, I64, F32, F64]
    };

    pub fn size(self) -> usize {
        match self {
            Type::U8 | Type::I8 => 1,
            Type::U16 | Type::I16 => 2,
            Type::U32 | Type::I32 | Type::F32 => 4,
            Type::U64 | Type::I64 | Type::F64 => 8,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Type::F32 | Type::F64)
    }
}

impl From<Kind> for Type {
    fn from(kind: Kind) -> Type {
        match kind {
            Kind::U8 => Type::U8,
            Kind::I16 => Type::I16,
            Kind::I32 => Type::I32,
            Kind::I64 => Type::I64,
            Kind::F32 => Type::F32,
            Kind::F64 => Type::F64,
        }
    }
}

/// BZERO of unsigned 64-bit integers, 2^63. The sum does not fit into a float64, but into a u64.
pub const UNSIGNED: f64 = 9_223_372_036_854_775_808.0;

/// What somebody wants to have for the stored numbers of an image.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub layout: &'a Layout,
    pub kernels: Kernels,
    pub to: Type,
    /// Whether BSCALE and BZERO are left out.
    pub is_raw: bool,
}

impl Request<'_> {
    pub fn writer(&self, tile: usize) -> Writer<'_> {
        Writer {
            request: self,
            tile,
            how: self.layout.scaling(tile, self.is_raw),
        }
    }
}

/// Turns the stored numbers of a tile into those that a request wants: `stored * scale + zero` in float64, rounded
/// once, and NaN for missing integers. Numbers without a scale keep all their bits when the type allows it, and
/// integers of the other sign differ from the stored ones in the highest bit only.
pub struct Writer<'a> {
    request: &'a Request<'a>,
    pub tile: usize,
    how: Scaling,
}

impl Writer<'_> {
    /// Write integers that a decoder has found. The first one is pixel number `first` of the tile.
    pub fn integers(&self, first: usize, stored: &[i32], out: &mut [u8]) -> Result<()> {
        let Writer { request, how, .. } = self;
        match request.to {
            Type::F32 => self.floats::<4>(first, stored, out, |stored, dither, exact_zero, out| {
                request.kernels.to_float32(stored, how, dither, exact_zero, out);
            }),
            Type::F64 => self.floats::<8>(first, stored, out, |stored, dither, exact_zero, out| {
                with_wide_vectors(ToFloat64 {
                    stored,
                    how: *how,
                    dither,
                    exact_zero,
                    out,
                });
            }),
            _ => return self.whole_numbers(stored, out),
        }
        Ok(())
    }

    /// Hand all of these integers to `write`, together with the random numbers of their pixels, whether 0 has a code of
    /// its own, and room for floats of `SIZE` bytes.
    #[inline(always)]
    fn floats<const SIZE: usize>(
        &self,
        first: usize,
        stored: &[i32],
        out: &mut [u8],
        write: impl Fn(&[i32], Option<&[f32]>, bool, &mut [u8]),
    ) {
        let Some(dither) = self.request.layout.dither else {
            return write(stored, None, false, out);
        };
        let mut done = 0;
        while done < stored.len() {
            let numbers = dither::numbers(dither.first + self.tile, first + done);
            let end = stored.len().min(done + numbers.len());
            let (stored, numbers) = (&stored[done..end], &numbers[..end - done]);
            let out = &mut out[done * SIZE..end * SIZE];
            write(stored, Some(numbers), dither.exact_zero, out);
            done = end;
        }
    }

    /// Whether the integers that the caller gets have another sign than the stored ones.
    fn is_flipped(&self) -> bool {
        self.request.to != self.request.layout.kind.into()
    }

    fn whole_numbers(&self, stored: &[i32], out: &mut [u8]) -> Result<()> {
        let fits = with_wide_vectors(Narrow {
            stored,
            kind: self.request.layout.kind,
            is_flipped: self.is_flipped(),
            out,
        });
        if fits {
            Ok(())
        } else {
            Err(file_error!(
                "tile {}: a number does not fit into the type of the image",
                self.tile
            ))
        }
    }

    /// Whether numbers of this kind only have to be swapped, and maybe flipped.
    pub fn keeps_bits(&self, kind: Kind) -> bool {
        let to = self.request.to;
        if to.is_float() {
            to == kind.into() && (self.how.scale, self.how.zero) == (1.0, 0.0)
        } else {
            self.request.layout.kind == kind
        }
    }

    /// Turn the bytes of numbers that keep their bits into numbers where they are.
    pub fn turn(&self, numbers: &mut [u8]) {
        let (size, is_flipped) = (self.request.to.size(), self.flips_bits());
        with_wide_vectors(SwapInPlace {
            numbers,
            size,
            is_flipped,
        });
    }

    fn flips_bits(&self) -> bool {
        !self.request.to.is_float() && self.is_flipped()
    }

    /// Write numbers of this kind as they are in the file, without random numbers.
    pub fn rows(&self, rows: Rows, kind: Kind) {
        let (to, how) = (self.request.to, self.how);
        if self.keeps_bits(kind) {
            let (size, is_flipped) = (to.size(), self.flips_bits());
            with_wide_vectors(Swap { rows, size, is_flipped });
        } else {
            with_wide_vectors(Conversion { rows, kind, how, to });
        }
    }

    /// Write numbers as they are in the file. The first one is pixel number `first` of the tile.
    pub fn bytes(&self, first: usize, bytes: &[u8], kind: Kind, out: &mut [u8]) -> Result<()> {
        let Request { layout, to, .. } = *self.request;
        let is_small = matches!(kind, Kind::U8 | Kind::I16 | Kind::I32);
        if self.keeps_bits(kind) || to.is_float() && !(is_small && layout.dither.is_some()) {
            let row = (bytes.len() / kind.size()).max(1);
            let pitch = row * kind.size();
            self.rows(
                Rows {
                    stored: bytes,
                    row,
                    pitch,
                    out,
                },
                kind,
            );
            return Ok(());
        }
        if !is_small {
            return Err(file_error!(
                "tile {}: its numbers are not of the type of the image",
                self.tile
            ));
        }
        let mut stored = vec![0; bytes.len() / kind.size()];
        integers(bytes, kind, &mut stored);
        self.integers(first, &stored, out)
    }
}

/// Rows of numbers as they are in a file, and the room for what becomes of them.
pub struct Rows<'a> {
    pub stored: &'a [u8],
    /// The numbers in each row, and the bytes from the start of a row to the start of the next one.
    pub row: usize,
    pub pitch: usize,
    pub out: &'a mut [u8],
}

impl Rows<'_> {
    /// Turn every number, which has `FROM` bytes, into an element of `out`, which has `TO` bytes.
    #[inline(always)]
    fn each<const FROM: usize, const TO: usize>(self, turn: impl Fn([u8; FROM]) -> [u8; TO]) {
        let Rows {
            stored,
            row,
            pitch,
            out,
        } = self;
        let bytes = row * FROM;
        // The rows of a cutout are far apart in memory, so the next ones are fetched early.
        let mut later = stored
            .chunks(pitch)
            .skip(if bytes <= LONG_ROW { ROWS_AHEAD } else { usize::MAX });
        for (stored, out) in stored.chunks(pitch).zip(out.chunks_exact_mut(row * TO)) {
            if let Some(later) = later.next() {
                prefetch(&later[..bytes.min(ROW_START)]);
            }
            each(numbers_of(&stored[..bytes]), out, &turn);
        }
    }
}

/// Turn every number into an element of `out`, which has `SIZE` bytes.
#[inline(always)]
fn each<const SIZE: usize, T: Copy>(numbers: &[T], out: &mut [u8], mut turn: impl FnMut(T) -> [u8; SIZE]) {
    let (out, rest) = out.as_chunks_mut();
    assert!(numbers.len() == out.len() && rest.is_empty());
    for (out, &number) in out.iter_mut().zip(numbers) {
        *out = turn(number);
    }
}

/// The big-endian numbers of `SIZE` bytes in a part of a file.
#[inline(always)]
fn numbers_of<const SIZE: usize>(bytes: &[u8]) -> &[[u8; SIZE]] {
    let (numbers, rest) = bytes.as_chunks();
    assert!(rest.is_empty());
    numbers
}

/// Integers of up to 32 bits. `kind` is one of them.
fn integers(bytes: &[u8], kind: Kind, out: &mut [i32]) {
    #[inline(always)]
    fn each<const SIZE: usize>(bytes: &[u8], out: &mut [i32], turn: impl Fn([u8; SIZE]) -> i32) {
        for (out, &number) in out.iter_mut().zip(numbers_of(bytes)) {
            *out = turn(number);
        }
    }
    match kind {
        Kind::U8 => each(bytes, out, |[byte]| byte.into()),
        Kind::I16 => each(bytes, out, |bytes| i16::from_be_bytes(bytes).into()),
        Kind::I32 => each(bytes, out, i32::from_be_bytes),
        _ => unreachable!("{kind:?} is not a small integer"),
    }
}

/// Big-endian numbers become native ones, maybe with another sign.
struct Swap<'a> {
    rows: Rows<'a>,
    size: usize,
    is_flipped: bool,
}

impl Work for Swap<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Swap { rows, size, is_flipped } = self;
        let flip = if is_flipped { 1_u64 << 63 } else { 0 };
        match size {
            1 if !is_flipped => rows.each(|byte: [u8; 1]| byte),
            1 => rows.each(|[byte]| [byte ^ 0x80]),
            2 => rows.each(|bytes| (u16::from_be_bytes(bytes) ^ (flip >> 48) as u16).to_ne_bytes()),
            4 => rows.each(|bytes| (u32::from_be_bytes(bytes) ^ (flip >> 32) as u32).to_ne_bytes()),
            _ => rows.each(|bytes| (u64::from_be_bytes(bytes) ^ flip).to_ne_bytes()),
        }
    }
}

/// The same where the numbers are.
struct SwapInPlace<'a> {
    numbers: &'a mut [u8],
    size: usize,
    is_flipped: bool,
}

impl Work for SwapInPlace<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        #[inline(always)]
        fn each<const SIZE: usize>(numbers: &mut [u8], turn: impl Fn([u8; SIZE]) -> [u8; SIZE]) {
            let (numbers, rest) = numbers.as_chunks_mut();
            assert!(rest.is_empty());
            numbers.iter_mut().for_each(|number| *number = turn(*number));
        }
        let flip = if self.is_flipped { 1_u64 << 63 } else { 0 };
        match self.size {
            1 if !self.is_flipped => {}
            1 => each(self.numbers, |[byte]| [byte ^ 0x80]),
            2 => each(self.numbers, |bytes| {
                (u16::from_be_bytes(bytes) ^ (flip >> 48) as u16).to_ne_bytes()
            }),
            4 => each(self.numbers, |bytes| {
                (u32::from_be_bytes(bytes) ^ (flip >> 32) as u32).to_ne_bytes()
            }),
            _ => each(self.numbers, |bytes| (u64::from_be_bytes(bytes) ^ flip).to_ne_bytes()),
        }
    }
}

/// Integers from a decoder become those of an image. The result says whether all of them fit.
struct Narrow<'a> {
    stored: &'a [i32],
    kind: Kind,
    is_flipped: bool,
    out: &'a mut [u8],
}

impl Work for Narrow<'_> {
    type Result = bool;

    #[inline(always)]
    fn run(self) -> bool {
        let Narrow {
            stored,
            kind,
            is_flipped,
            out,
        } = self;
        let flip = if is_flipped { 1_u64 << 63 } else { 0 };
        let mut lost = 0;
        match kind {
            Kind::U8 => each(stored, out, |number| {
                lost |= number ^ i32::from(number as u8);
                [number as u8 ^ (flip >> 56) as u8]
            }),
            Kind::I16 => each(stored, out, |number| {
                lost |= number ^ i32::from(number as i16);
                (number as u16 ^ (flip >> 48) as u16).to_ne_bytes()
            }),
            Kind::I32 => each(stored, out, |number| {
                (number as u32 ^ (flip >> 32) as u32).to_ne_bytes()
            }),
            _ => each(stored, out, |number| (i64::from(number) as u64 ^ flip).to_ne_bytes()),
        }
        lost == 0
    }
}

/// Integers from a decoder become float64. The kernel `to_float32` does the same for float32.
struct ToFloat64<'a> {
    stored: &'a [i32],
    how: Scaling,
    dither: Option<&'a [f32]>,
    exact_zero: bool,
    out: &'a mut [u8],
}

impl Work for ToFloat64<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let ToFloat64 {
            stored,
            how,
            dither,
            exact_zero,
            out,
        } = self;
        let Scaling { scale, zero, .. } = how;
        let (has_blank, blank) = how.small_blank();
        let replace = |number: i32, value: f64| {
            let value = if exact_zero & (number == ZERO_CODE) { 0.0 } else { value };
            let value = if has_blank & (number == blank) { f64::NAN } else { value };
            value.to_ne_bytes()
        };
        let Some(dither) = dither else {
            return each(stored, out, |number| replace(number, f64::from(number) * scale + zero));
        };
        let (out, _) = out.as_chunks_mut();
        assert!(stored.len() == out.len() && stored.len() == dither.len());
        for ((out, &number), &random) in out.iter_mut().zip(stored).zip(dither) {
            *out = replace(number, (f64::from(number) - f64::from(random) + 0.5) * scale + zero);
        }
    }
}

/// Numbers from a file become floats.
struct Conversion<'a> {
    rows: Rows<'a>,
    kind: Kind,
    how: Scaling,
    to: Type,
}

impl Work for Conversion<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        if self.to == Type::F32 {
            let missing = f32::NAN.to_ne_bytes();
            self.to(
                |float| (float as f32).to_ne_bytes(),
                |large| (large as f32).to_ne_bytes(),
                |large| (large as f32).to_ne_bytes(),
                missing,
            );
        } else {
            let missing = f64::NAN.to_ne_bytes();
            self.to(
                f64::to_ne_bytes,
                |large| (large as f64).to_ne_bytes(),
                |large| (large as f64).to_ne_bytes(),
                missing,
            );
        }
    }
}

impl Conversion<'_> {
    /// `real` rounds a value, and `signed` and `unsigned` do this for 64-bit integers, which do not fit into a float64.
    #[inline(always)]
    fn to<const SIZE: usize>(
        self,
        real: impl Fn(f64) -> [u8; SIZE],
        signed: impl Fn(i64) -> [u8; SIZE],
        unsigned: impl Fn(u64) -> [u8; SIZE],
        missing: [u8; SIZE],
    ) {
        let Scaling { scale, zero, .. } = self.how;
        if (scale, zero) == (1.0, 0.0) {
            return self.with(real, signed, missing);
        }
        let scaled = |number: f64| real(number * scale + zero);
        if (scale, zero) == (1.0, UNSIGNED) {
            return self.with(scaled, |large| unsigned(large as u64 ^ 1 << 63), missing);
        }
        self.with(scaled, |large| scaled(large as f64), missing);
    }

    /// `value` is for all types that fit into a float64, and `large_value` is for 64-bit integers.
    #[inline(always)]
    fn with<const SIZE: usize>(
        self,
        value: impl Fn(f64) -> [u8; SIZE],
        large_value: impl Fn(i64) -> [u8; SIZE],
        missing: [u8; SIZE],
    ) {
        let Conversion { rows, kind, how, .. } = self;
        let (has_blank, blank) = how.small_blank();
        let integer = |stored: i32| {
            let value = value(stored.into());
            if has_blank & (stored == blank) { missing } else { value }
        };
        match kind {
            Kind::U8 => rows.each(|[byte]| integer(byte.into())),
            Kind::I16 => rows.each(|bytes| integer(i16::from_be_bytes(bytes).into())),
            Kind::I32 => rows.each(|bytes| integer(i32::from_be_bytes(bytes))),
            Kind::I64 => rows.each(|bytes| match i64::from_be_bytes(bytes) {
                stored if Some(stored) == how.blank => missing,
                stored => large_value(stored),
            }),
            Kind::F32 => rows.each(|bytes| value(f32::from_be_bytes(bytes).into())),
            Kind::F64 => rows.each(|bytes| value(f64::from_be_bytes(bytes))),
        }
    }
}
