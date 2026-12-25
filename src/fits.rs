//! Just enough of the FITS standard 4.0 to find images and binary tables: headers, the sizes of HDUs, and columns.
//!
//! Every number comes from the file, so each one is checked before it is used as a size or a position.

use std::collections::HashMap;

use crate::disk::Disk;
use crate::numbers::Kind;
use crate::{Result, file_error};

const BLOCK: u64 = 2880;
const CARD: usize = 80;
/// The highest number that a keyword such as NAXIS or TFIELDS can have.
const MOST: u64 = 999;

pub struct Header {
    /// The cards before END, as they are in the file. Few of them are ever looked at.
    cards: Vec<[u8; CARD]>,
    /// Bytes in the file.
    pub size: u64,
}

impl Header {
    pub fn read(disk: &Disk, start: u64) -> Result<Header> {
        let mut header = Header {
            cards: Vec::new(),
            size: 0,
        };
        loop {
            let at = start + header.size;
            let block = disk.read(at..at + BLOCK)?;
            if header.size == 0 && !block.starts_with(b"SIMPLE  =") && !block.starts_with(b"XTENSION=") {
                if block.starts_with(b"\x1f\x8b") {
                    return Err(file_error!("gzip has packed the whole file, so unpack it first"));
                }
                return Err(file_error!("there is no FITS header at byte {at}"));
            }
            header.size += BLOCK;
            let (cards, _) = block.as_chunks();
            let end = cards.iter().position(|card| card.starts_with(b"END     "));
            header.cards.extend(&cards[..end.unwrap_or(cards.len())]);
            if end.is_some() {
                return Ok(header);
            }
        }
    }

    /// The value of a keyword as text, or None when it is absent or empty. When it is there twice, the first one counts.
    pub fn text(&self, name: &str) -> Option<&str> {
        let mut wanted = *b"        ";
        wanted.get_mut(..name.len())?.copy_from_slice(name.as_bytes());
        let is_wanted = |card: &&[u8; CARD]| card.first_chunk() == Some(&wanted) && card[8..].starts_with(b"= ");
        let card = self.cards.iter().find(is_wanted)?;
        Some(value(&card[10..])).filter(|text| !text.is_empty())
    }

    pub fn real(&self, name: &str) -> Result<Option<f64>> {
        let Some(text) = self.text(name) else { return Ok(None) };
        let number = text.replace(['D', 'd'], "E").parse();
        number
            .map(Some)
            .map_err(|_| file_error!("{name} should be a number, but it is {text:?}"))
    }

    pub fn integer(&self, name: &str) -> Result<Option<i64>> {
        let Some(text) = self.text(name) else { return Ok(None) };
        // Some writers put a decimal point behind whole numbers.
        let whole = |number: &f64| number.fract() == 0.0;
        let number = text
            .parse()
            .ok()
            .or_else(|| text.parse().ok().filter(whole).map(|number| number as i64));
        number
            .map(Some)
            .ok_or_else(|| file_error!("{name} should be an integer, but it is {text:?}"))
    }

    /// An integer that cannot be negative, and that must be there when it has no default.
    pub fn size(&self, name: &str, default: Option<u64>) -> Result<u64> {
        match self.integer(name)? {
            Some(number) => number.try_into().map_err(|_| file_error!("{name} is negative")),
            None => default.ok_or_else(|| file_error!("{name} is missing")),
        }
    }

    /// Bytes from the end of this header to the start of the next one.
    pub fn data_size(&self) -> Result<u64> {
        let axes = self.size("NAXIS", None)?.min(MOST);
        let mut size = Some(u64::from(axes > 0));
        for axis in 1..=axes {
            let length = self.size(&format!("NAXIS{axis}"), None)?;
            size = size.and_then(|size| size.checked_mul(length));
        }
        let (parameters, groups) = (self.size("PCOUNT", Some(0))?, self.size("GCOUNT", Some(1))?);
        let bytes = self.integer("BITPIX")?.unwrap_or(8).unsigned_abs() / 8;
        size.and_then(|size| size.checked_add(parameters)?.checked_mul(groups)?.checked_mul(bytes))
            .and_then(|size| size.checked_next_multiple_of(BLOCK))
            .ok_or_else(|| file_error!("an HDU claims to be larger than any file"))
    }

    /// The columns of a binary table by their names, in capitals.
    pub fn columns(&self) -> Result<HashMap<String, Column>> {
        let (mut columns, mut start) = (HashMap::new(), 0_usize);
        for i in 1..=self.size("TFIELDS", None)?.min(MOST) {
            let form = self.text(&format!("TFORM{i}")).unwrap_or_default();
            let (count, rest) = form.split_at(form.find(|c: char| !c.is_ascii_digit()).unwrap_or(form.len()));
            let kind = *rest.as_bytes().first().unwrap_or(&b' ');
            let width = match kind {
                b'X' | b'L' | b'B' | b'A' => 1,
                b'I' => 2,
                b'J' | b'E' => 4,
                b'K' | b'D' | b'C' | b'P' => 8,
                b'M' | b'Q' => 16,
                _ => return Err(file_error!("TFORM{i} = {form:?} is not a type")),
            };
            let count = if count.is_empty() { Some(1) } else { count.parse().ok() };
            let count = count.map(|count: usize| if kind == b'X' { count.div_ceil(8) } else { count });
            if let Some(name) = self.text(&format!("TTYPE{i}")) {
                let elements = match rest.as_bytes().get(1) {
                    Some(b'B') => Some(Kind::U8),
                    Some(b'I') => Some(Kind::I16),
                    Some(b'J') => Some(Kind::I32),
                    Some(b'K') => Some(Kind::I64),
                    Some(b'E') => Some(Kind::F32),
                    Some(b'D') => Some(Kind::F64),
                    _ => None,
                };
                columns.insert(name.to_uppercase(), Column { start, kind, elements });
            }
            let end = count.and_then(|count| count.checked_mul(width)?.checked_add(start));
            start = end.ok_or_else(|| file_error!("TFORM{i} = {form:?} is too long"))?;
        }
        Ok(columns)
    }
}

/// The value on a card: text without its quotes, and everything else without the comment.
fn value(field: &[u8]) -> &str {
    // A header holds nothing but ASCII. Whatever this is instead, it is no value that anybody knows.
    let field = std::str::from_utf8(field).unwrap_or("?");
    // Text can hold a quote, written twice. No keyword that matters here does.
    let value = match field.trim_start().strip_prefix('\'') {
        Some(text) => text.split('\'').next(),
        None => field.split('/').next(),
    };
    value.unwrap_or_default().trim()
}

/// A column of a binary table: its first byte in a row, and the letter of its type.
#[derive(Clone, Copy, Debug)]
pub struct Column {
    start: usize,
    kind: u8,
    /// What its arrays hold, when it has arrays of numbers in the heap.
    pub elements: Option<Kind>,
}

impl Column {
    /// The number in a row, or None when the column does not hold numbers.
    pub fn number(&self, row: &[u8]) -> Option<f64> {
        let bytes = row.get(self.start..)?;
        Some(match self.kind {
            b'B' => f64::from(*bytes.first()?),
            b'I' => f64::from(i16::from_be_bytes(*bytes.first_chunk()?)),
            b'J' => f64::from(i32::from_be_bytes(*bytes.first_chunk()?)),
            b'K' => i64::from_be_bytes(*bytes.first_chunk()?) as f64,
            b'E' => f64::from(f32::from_be_bytes(*bytes.first_chunk()?)),
            b'D' => f64::from_be_bytes(*bytes.first_chunk()?),
            _ => return None,
        })
    }

    /// The number of elements of an array in the heap and its first byte there, or None when the column does not hold
    /// arrays.
    pub fn descriptor(&self, row: &[u8]) -> Option<(u64, u64)> {
        let bytes = row.get(self.start..)?;
        let narrow = |at: usize| Some(u64::from(u32::from_be_bytes(*bytes.get(at..)?.first_chunk()?)));
        let wide = |at: usize| Some(u64::from_be_bytes(*bytes.get(at..)?.first_chunk()?));
        match self.kind {
            b'P' => Some((narrow(0)?, narrow(4)?)),
            b'Q' => Some((wide(0)?, wide(8)?)),
            _ => None,
        }
    }
}
