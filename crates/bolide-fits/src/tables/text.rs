//! Fields of tables that consist of text.

use bolide_base::DType;
use bolide_compat::numbers::{self, Fields};
use bolide_compat::{errors, status};

use super::cells::Cells;
use super::layout::{Column, Element, Meaning, Null};

/// How the text of a column becomes values.
#[derive(Clone, Debug)]
pub struct Field {
    element: Element,
    width: usize,
    /// A number without a decimal point has so many digits behind it.
    decimals: i32,
    null: Null,
    /// The scale and the zero of a column that has them.
    scale: Option<(f64, f64)>,
}

/// A number that the text of a field can stand for.
trait Number: numbers::Number + PartialEq {
    const MISSING: Self;
    fn read(field: &[u8], decimals: i32, room: &mut Vec<u8>) -> Option<Self>;
    fn is(self, null: i64) -> bool;
}

macro_rules! integers {
    ($($type:ty)*) => {$(
        impl Number for $type {
            const MISSING: $type = <$type>::MIN;

            fn read(field: &[u8], _decimals: i32, _room: &mut Vec<u8>) -> Option<$type> {
                let field = field.trim_ascii();
                let digits = field.strip_prefix(b"-").or_else(|| field.strip_prefix(b"+")).unwrap_or(field);
                if digits.iter().all(u8::is_ascii_digit) && !digits.is_empty() {
                    return std::str::from_utf8(field).ok()?.parse().ok();
                }
                // CFITSIO also takes blanks between the digits, a decimal point and an exponent.
                let how = Fields {
                    width: field.len(),
                    meaning: numbers::Meaning { scale: 1.0, zero: 0.0 },
                    blank: None,
                    power: 1.0,
                };
                let mut number = [0];
                let found = numbers::read_text(field, field.len(), &how, None, &mut number);
                found.is_ok_and(|found| !found.overflow).then_some(number[0])
            }

            fn is(self, null: i64) -> bool {
                i64::from(self) == null
            }
        }
    )*};
}
integers!(i16 i32 i64);

macro_rules! reals {
    ($($type:ty)*) => {$(
        impl Number for $type {
            const MISSING: $type = <$type>::NAN;

            fn read(field: &[u8], decimals: i32, room: &mut Vec<u8>) -> Option<$type> {
                spell(field, decimals, room)?;
                std::str::from_utf8(room).ok()?.parse().ok()
            }

            fn is(self, _null: i64) -> bool {
                false
            }
        }
    )*};
}
reals!(f32 f64);

/// Write a real number the way that Rust reads it, which rounds once. CFITSIO rounds up to three times, so its last
/// digit can be another one. There can be blanks anywhere, the decimal point can be a comma, and the exponent follows
/// after E or D.
fn spell(field: &[u8], decimals: i32, out: &mut Vec<u8>) -> Option<()> {
    out.clear();
    // A zero byte ends the text.
    let mut rest = field
        .iter()
        .copied()
        .take_while(|&c| c != 0)
        .filter(|&c| c != b' ')
        .peekable();
    if let Some(sign) = rest.next_if(|c| b"+-".contains(c)) {
        out.push(sign);
    }
    let start = out.len();
    let mut power = -i64::from(decimals);
    while let Some(digit) = rest.next_if(u8::is_ascii_digit) {
        out.push(digit);
    }
    if rest.next_if(|c| b".,".contains(c)).is_some() {
        power = 0;
        while let Some(digit) = rest.next_if(u8::is_ascii_digit) {
            out.push(digit);
            power -= 1;
        }
    }
    if rest.next_if(|c| b"ED".contains(c)).is_some() {
        let is_negative = rest.next_if(|c| b"+-".contains(c)) == Some(b'-');
        let mut exponent = 0;
        while let Some(digit) = rest.next_if(u8::is_ascii_digit) {
            // More digits change nothing any more.
            if exponent < 1_000_000 {
                exponent = exponent * 10 + i64::from(digit - b'0');
            }
        }
        power += if is_negative { -exponent } else { exponent };
    }
    if rest.next().is_some() {
        return None;
    }
    if out.len() == start {
        out.push(b'0');
    }
    if power != 0 {
        use std::io::Write;
        write!(out, "e{power}").ok()?;
    }
    Some(())
}

impl Field {
    pub fn new(column: &Column, decimals: i32) -> Field {
        Field {
            element: column.element,
            width: column.cell.len(),
            decimals,
            null: column.null.clone(),
            scale: match column.meaning {
                Meaning::Scaled { scale, zero } => Some((scale, zero)),
                _ => None,
            },
        }
    }

    pub fn run(&self, cells: Cells<'_>, out: &mut [u8]) -> Result<(), String> {
        match self.element {
            Element::Number(DType::Int16) => self.numbers::<i16, 2>(cells, out, i16::to_ne_bytes),
            Element::Number(DType::Int32) => self.numbers::<i32, 4>(cells, out, i32::to_ne_bytes),
            Element::Number(DType::Int64) => self.numbers::<i64, 8>(cells, out, i64::to_ne_bytes),
            Element::Number(DType::Float32) => self.numbers::<f32, 4>(cells, out, f32::to_ne_bytes),
            Element::Number(_) => self.numbers::<f64, 8>(cells, out, f64::to_ne_bytes),
            _ => {
                copy_text(cells, out);
                Ok(())
            }
        }
    }

    fn numbers<T: Number, const N: usize>(
        &self,
        cells: Cells<'_>,
        out: &mut [u8],
        bytes: impl Fn(T) -> [u8; N],
    ) -> Result<(), String> {
        let mut room = Vec::new();
        let width = self.width;
        // The number, and whether it is missing.
        let mut read = |field: &[u8]| {
            if let Null::Text(null) = &self.null
                && trimmed(field) == null
            {
                return Ok((T::MISSING, true));
            }
            let number = T::read(field, self.decimals, &mut room).filter(|_| ends(field));
            let number = number.ok_or_else(|| why_not(field))?;
            Ok::<_, String>((number, matches!(self.null, Null::Number(null) if number.is(null))))
        };
        let fields = cells.bytes.chunks(cells.stride).map(|row| &row[..width]);
        match self.scale {
            None => {
                for (field, out) in fields.zip(out.as_chunks_mut::<N>().0) {
                    *out = bytes(read(field)?.0);
                }
            }
            Some((scale, zero)) => {
                for (field, out) in fields.zip(out.as_chunks_mut::<8>().0) {
                    let (number, is_missing) = read(field)?;
                    let scaled = number.to_f64() * scale + zero;
                    *out = if is_missing { f64::NAN } else { scaled }.to_ne_bytes();
                }
            }
        }
        Ok(())
    }
}

/// Whether nothing but blanks follows the first zero byte, which ends the text. Anything else there means that the
/// field is damaged, and that its first digits are not the number.
fn ends(field: &[u8]) -> bool {
    let mut rest = field.iter().skip_while(|&&c| c != 0);
    rest.all(|&c| c == 0 || c == b' ')
}

fn why_not(field: &[u8]) -> String {
    errors::clear();
    let shown: String = field
        .iter()
        .map(|&c| if (b' '..=b'~').contains(&c) { c as char } else { '?' })
        .collect();
    // Only a number that is too large consists of digits.
    let digits = field.trim_ascii();
    let digits = digits
        .strip_prefix(b"-")
        .or(digits.strip_prefix(b"+"))
        .unwrap_or(digits);
    let is_number = !digits.is_empty() && digits.iter().all(u8::is_ascii_digit);
    let why = if is_number {
        status::NUM_OVERFLOW
    } else {
        status::BAD_C2D
    };
    format!("{}: '{shown}'", status::text(why))
}

/// Text without the blanks around it.
pub fn trimmed(text: &[u8]) -> &[u8] {
    let start = text.iter().position(|&c| c != b' ').unwrap_or(text.len());
    let end = text.iter().rposition(|&c| c != b' ').map_or(start, |last| last + 1);
    &text[start..end]
}

/// What somebody sees of the text in a cell. A zero byte ends it, and so do blanks if `strips`.
pub fn shown(cell: &[u8], strips: bool) -> &[u8] {
    let text = &cell[..cell.iter().position(|&c| c == 0).unwrap_or(cell.len())];
    let end = text.iter().rposition(|&c| !(strips && c == b' '));
    &text[..end.map_or(0, |last| last + 1)]
}

/// A zero byte ends the text, and blanks follow.
fn copy_text(cells: Cells<'_>, out: &mut [u8]) {
    let size = cells.repeat;
    for (from, to) in cells.bytes.chunks(cells.stride).zip(out.chunks_exact_mut(size)) {
        let from = &from[..size];
        let end = from.iter().position(|&c| c == 0).unwrap_or(size);
        to[..end].copy_from_slice(&from[..end]);
        to[end..].fill(b' ');
    }
}
