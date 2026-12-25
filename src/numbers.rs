//! Numbers as FITS files store them, big-endian, and the values that they stand for.
//!
//! The loops are simple on purpose: the compiler turns them into vector instructions.

use crate::fits::Header;
use crate::kernels::Scaling;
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

/// The values of floats, and of integers that are too large for the kernels: `stored * scale + zero` in float64, rounded
/// to float32 once. Numbers that are not scaled are rounded once as well, and floats keep everything that a float32 can
/// hold, such as minus zero.
pub fn values(bytes: &[u8], kind: Kind, how: &Scaling, out: &mut [f32]) {
    let &Scaling { scale, zero, blank } = how;
    let is_scaled = (scale, zero) != (1.0, 0.0);
    match kind {
        Kind::F32 if is_scaled => each(bytes, out, |bytes| {
            (f64::from(f32::from_be_bytes(bytes)) * scale + zero) as f32
        }),
        Kind::F32 => each(bytes, out, f32::from_be_bytes),
        Kind::F64 if is_scaled => each(bytes, out, |bytes| (f64::from_be_bytes(bytes) * scale + zero) as f32),
        Kind::F64 => each(bytes, out, |bytes| f64::from_be_bytes(bytes) as f32),
        Kind::I64 => {
            let value = |stored: i64| match (scale, zero) {
                (1.0, 0.0) => stored as f32,
                // This is how FITS stores unsigned integers. The sum does not fit into a float64, but into a u64.
                (1.0, UNSIGNED) => (stored as u64 ^ 1 << 63) as f32,
                _ => (stored as f64 * scale + zero) as f32,
            };
            each(bytes, out, |bytes| match i64::from_be_bytes(bytes) {
                stored if Some(stored) == blank => f32::NAN,
                stored => value(stored),
            });
        }
        _ => unreachable!("{kind:?} is a small integer"),
    }
}

/// BZERO of unsigned 64-bit integers, 2^63.
const UNSIGNED: f64 = 9_223_372_036_854_775_808.0;
