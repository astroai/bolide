//! Numbers as FITS files store them, big-endian, and the values that they stand for.
//!
//! The loops are simple on purpose: the compiler turns them into vector instructions.

use crate::fits::Header;
use crate::kernels::{Scaling, Work, with_wide_vectors};
use crate::{Result, file_error};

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
        match self {
            Kind::U8 => 1,
            Kind::I16 => 2,
            Kind::I32 | Kind::F32 => 4,
            Kind::I64 | Kind::F64 => 8,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Kind::F32 | Kind::F64)
    }
}

/// Turn every number of `bytes` into an element of `out`.
#[inline(always)]
fn each<const SIZE: usize, T>(bytes: &[u8], out: &mut [T], turn: impl Fn([u8; SIZE]) -> T) {
    let (numbers, rest) = bytes.as_chunks();
    assert!(numbers.len() == out.len() && rest.is_empty());
    for (out, &number) in out.iter_mut().zip(numbers) {
        *out = turn(number);
    }
}

/// Integers of up to 32 bits. `kind` is one of them.
pub fn integers(bytes: &[u8], kind: Kind, out: &mut [i32]) {
    match kind {
        Kind::U8 => each(bytes, out, |[byte]| byte.into()),
        Kind::I16 => each(bytes, out, |bytes| i16::from_be_bytes(bytes).into()),
        Kind::I32 => each(bytes, out, i32::from_be_bytes),
        _ => unreachable!("{kind:?} is not a small integer"),
    }
}

/// The values that numbers stand for: `stored * scale + zero` in float64, rounded to float32 once, and NaN for missing
/// integers. Without a scale, a number is only rounded, so a float keeps everything that a float32 can hold.
pub fn values(bytes: &[u8], kind: Kind, how: &Scaling, out: &mut [f32]) {
    let how = *how;
    with_wide_vectors(Conversion { bytes, kind, how, out });
}

struct Conversion<'a> {
    bytes: &'a [u8],
    kind: Kind,
    how: Scaling,
    out: &'a mut [f32],
}

impl Work for Conversion<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        let Scaling { scale, zero, .. } = self.how;
        if (scale, zero) == (1.0, 0.0) {
            return self.with(|float| float as f32, |large| large as f32);
        }
        let scaled = |number: f64| (number * scale + zero) as f32;
        if (scale, zero) == (1.0, UNSIGNED) {
            return self.with(scaled, |large| (large as u64 ^ 1 << 63) as f32);
        }
        self.with(scaled, |large| scaled(large as f64));
    }
}

/// BZERO of unsigned 64-bit integers, 2^63. The sum does not fit into a float64, but into a u64.
const UNSIGNED: f64 = 9_223_372_036_854_775_808.0;

impl Conversion<'_> {
    /// `value` is for all types that fit into a float64, and `large_value` is for 64-bit integers.
    #[inline(always)]
    fn with(self, value: impl Fn(f64) -> f32, large_value: impl Fn(i64) -> f32) {
        let Conversion { bytes, kind, how, out } = self;
        // A number that does not fit into 32 bits is no pixel's.
        let blank = how.blank.and_then(|blank| i32::try_from(blank).ok());
        let (has_blank, blank) = (blank.is_some(), blank.unwrap_or(0));
        let integer = |stored: i32| {
            let value = value(stored.into());
            if has_blank & (stored == blank) { f32::NAN } else { value }
        };
        match kind {
            Kind::U8 => each(bytes, out, |[byte]| integer(byte.into())),
            Kind::I16 => each(bytes, out, |bytes| integer(i16::from_be_bytes(bytes).into())),
            Kind::I32 => each(bytes, out, |bytes| integer(i32::from_be_bytes(bytes))),
            Kind::I64 => each(bytes, out, |bytes| match i64::from_be_bytes(bytes) {
                stored if Some(stored) == how.blank => f32::NAN,
                stored => large_value(stored),
            }),
            Kind::F32 => each(bytes, out, |bytes| value(f32::from_be_bytes(bytes).into())),
            Kind::F64 => each(bytes, out, |bytes| value(f64::from_be_bytes(bytes))),
        }
    }
}
