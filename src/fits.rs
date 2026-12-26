//! Just enough of the FITS standard 4.0 to find images and binary tables: headers, the sizes of HDUs, and columns.
//!
//! Every number comes from the file, so each one is checked before it is used as a size or a position.

use std::collections::HashMap;
use std::ops::RangeInclusive;

use crate::disk::Disk;
use crate::numbers::Kind;
use crate::{Result, file_error};

const BLOCK: u64 = 2880;
const CARD: usize = 80;
/// The highest number that a keyword such as NAXIS or TFIELDS can have.
const MOST: u64 = 999;
/// The search for END gives up after so many cards. A damaged file can have none, and any size.
const MOST_CARDS: usize = 1 << 20;

pub struct Header {
    /// The cards before END, as they are in the file, and the first bytes of each, where its name is. Few of them are
    /// ever looked at, and that is quicker when their names lie side by side.
    cards: Vec<[u8; CARD]>,
    names: Vec<u64>,
    /// Bytes in the file.
    pub size: u64,
}

impl Header {
    pub fn read(disk: &Disk, start: u64) -> Result<Header> {
        let mut header = Header {
            cards: Vec::new(),
            names: Vec::new(),
            size: 0,
        };
        let first: &[u8] = if start == 0 { b"SIMPLE  =" } else { b"XTENSION" };
        loop {
            let at = start + header.size;
            let block = disk.read(at..at + BLOCK)?;
            if header.size == 0 && !block.starts_with(first) {
                if block.starts_with(b"\x1f\x8b") {
                    return Err(file_error!("gzip has packed the whole file, so unpack it first"));
                }
                return Err(file_error!("there is no FITS header at byte {at}"));
            }
            header.size += BLOCK;
            let (cards, _) = block.as_chunks();
            let end = cards.iter().position(|card| card.starts_with(b"END     "));
            let cards = &cards[..end.unwrap_or(cards.len())];
            header.cards.extend(cards);
            header.names.extend(cards.iter().map(|card| first_bytes(card)));
            if end.is_some() {
                header.check()?;
                return Ok(header);
            }
            if header.cards.len() >= MOST_CARDS {
                return Err(file_error!("the header at byte {start} has no END"));
            }
        }
    }

    /// Every header begins with the same keywords. Like CFITSIO, this refuses the ones where a keyword is missing or
    /// elsewhere, or where its number is no plain integer.
    fn check(&self) -> Result<()> {
        let is_logical = |text: &&str| text.starts_with(['T', 'F']);
        if self
            .text("SIMPLE")
            .filter(is_logical)
            .or(self.text("XTENSION"))
            .is_none()
        {
            return Err(file_error!("the first card of a header has no value"));
        }
        let expect = |place: usize, name: &str, allowed: RangeInclusive<i64>| {
            let value = self.cards.get(place).and_then(|card| value(card, name));
            let number = value.and_then(|value| value.parse().ok());
            let number = number.filter(|number| allowed.contains(number));
            number.ok_or_else(|| file_error!("card {} should be {name} with a number that fits", place + 1))
        };
        let is_table = self.is_table();
        expect(1, "BITPIX", if is_table { 8..=8 } else { -64..=64 })?;
        let axes = expect(2, "NAXIS", if is_table { 2..=2 } else { 0..=MOST as i64 })? as usize;
        for axis in 1..=axes {
            expect(2 + axis, &format!("NAXIS{axis}"), 0..=i64::MAX)?;
        }
        if is_table {
            expect(5, "PCOUNT", 0..=i64::MAX)?;
            expect(6, "GCOUNT", 1..=1)?;
            expect(7, "TFIELDS", 0..=MOST as i64)?;
        }
        Ok(())
    }

    /// Whether this is the header of a table. CFITSIO takes every other extension for an image.
    pub fn is_table(&self) -> bool {
        let is_known = |name: &str| name.starts_with("TABLE") || ["BINTABLE", "A3DTABLE", "3DTABLE"].contains(&name);
        self.text("XTENSION").is_some_and(is_known)
    }

    /// What is on the cards with this keyword, in the order of the file: numbers and words without the comment, and
    /// text with its quotes.
    fn values(&self, name: &str) -> impl DoubleEndedIterator<Item = &str> {
        let (wanted, others) = (first_bytes(name.as_bytes()), 64 - 8 * name.len().min(8) as u32);
        let cards = self.names.iter().zip(&self.cards);
        let cards = cards.filter(move |(first, _)| (**first ^ wanted).checked_shr(others).unwrap_or(0) == 0);
        cards.filter_map(move |(_, card)| value(card, name))
    }

    /// Whether the first card with this name says so. CFITSIO looks only at the first letter.
    pub fn is_true(&self, name: &str) -> bool {
        self.values(name).next().is_some_and(|value| value.starts_with('T'))
    }

    /// The value of a keyword as text, or None when it is absent or empty. When it is there twice, the first one counts.
    pub fn text(&self, name: &str) -> Option<&str> {
        let value = self.values(name).next()?;
        // Text can hold a quote, written twice. No keyword that matters here does.
        let text = value
            .strip_prefix('\'')
            .map_or(value, |text| text.trim_end_matches('\''));
        Some(text.trim()).filter(|text| !text.is_empty())
    }

    /// The first number with this name, as CFITSIO reads it for compressed images. It takes `T` for 1, `F` for 0, and
    /// text that holds a number. None when there is no such card, or nothing that it can read.
    pub fn first_number(&self, name: &str) -> Option<f64> {
        let value = self.values(name).next().filter(|value| !value.is_empty())?;
        match value.as_bytes()[0] {
            b'T' => Some(1.0),
            b'F' => Some(0.0),
            _ => number(value.trim_matches('\'').trim()),
        }
    }

    /// The last number with this name, as CFITSIO reads it for plain images. It takes nothing but a number, and 0 for
    /// an empty card.
    pub fn last_number(&self, name: &str) -> Option<f64> {
        self.values(name).next_back().and_then(number)
    }

    /// The first and the last integer with this name. Neither a decimal point nor quotes are allowed.
    pub fn first_integer(&self, name: &str) -> Option<i64> {
        self.values(name).next()?.parse().ok()
    }

    pub fn last_integer(&self, name: &str) -> Option<i64> {
        self.values(name).next_back()?.parse().ok()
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

    /// PCOUNT or GCOUNT. When a header has one of them twice, the last one counts.
    pub fn count(&self, name: &str, default: u64) -> Result<u64> {
        let count = self.values(name).next_back();
        count.map_or(Ok(default), |count| {
            let number = count.parse();
            number.map_err(|_| file_error!("{name} = {count} is not a count"))
        })
    }

    /// Bytes from the end of this header to the start of the next one.
    pub fn data_size(&self) -> Result<u64> {
        let axes = self.size("NAXIS", None)?.min(MOST);
        let mut size = Some(u64::from(axes > 0));
        for axis in 1..=axes {
            let length = self.size(&format!("NAXIS{axis}"), None)?;
            // Random groups say with a first axis of 0 what they are. It does not count.
            if axis > 1 || length > 0 || !self.is_true("GROUPS") {
                size = size.and_then(|size| size.checked_mul(length));
            }
        }
        let (parameters, groups) = (self.count("PCOUNT", 0)?, self.count("GCOUNT", 1)?);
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

/// The first 8 bytes as a number, of which the first one is the highest. There can be fewer.
fn first_bytes(bytes: &[u8]) -> u64 {
    let mut first = [0; 8];
    let n = bytes.len().min(8);
    first[..n].copy_from_slice(&bytes[..n]);
    u64::from_be_bytes(first)
}

/// What a card with this name says: a number or a word without the comment, or text with its quotes. None when the card
/// has another name. A `=` belongs into the ninth column, but like CFITSIO, this takes the first one wherever it is.
fn value<'a>(card: &'a [u8; CARD], name: &str) -> Option<&'a str> {
    let rest = card.strip_prefix(name.as_bytes())?;
    if !rest.starts_with(b" ") && !rest.starts_with(b"=") {
        return None;
    }
    let equals = rest.iter().position(|&byte| byte == b'=');
    let field = equals
        .map_or(&rest[..0], |equals| &rest[equals + 1..])
        .trim_ascii_start();
    let end = match field.strip_prefix(b"'") {
        Some(text) => text.iter().position(|&byte| byte == b'\'').map(|end| end + 2),
        None => field.iter().position(|byte| b" /".contains(byte)),
    };
    // A value holds nothing but ASCII. Whatever this is instead, it is none that anybody knows.
    Some(std::str::from_utf8(&field[..end.unwrap_or(field.len())]).unwrap_or("?"))
}

/// A number, which can have a D before its exponent. Nothing at all counts as 0, as in C.
fn number(text: &str) -> Option<f64> {
    if text.is_empty() {
        return Some(0.0);
    }
    text.replacen('D', "E", 1)
        .parse()
        .ok()
        .filter(|number: &f64| number.is_finite())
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

    /// Bytes for each element of its arrays.
    pub fn size_of_elements(&self) -> u64 {
        self.elements.map_or(1, Kind::size) as u64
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_found_whatever_its_length() {
        let texts =
            "A       = 1|AB      = 2|NAXIS   = 3|NAXIS1  = 4|NAXIS12 = 5|ABCDEFGH= 6|ABCDEFGI= 7|A       = 8|NAXIS|";
        let cards: Vec<[u8; CARD]> = texts
            .split('|')
            .map(|text| format!("{text:80}").into_bytes().try_into().unwrap())
            .collect();
        let header = Header {
            names: cards.iter().map(|card| first_bytes(card)).collect(),
            cards,
            size: 0,
        };
        let values = |name| header.values(name).collect::<Vec<_>>();
        assert_eq!((values("A"), values("NAXIS")), (vec!["1", "8"], vec!["3", ""]));
        for name in "A AB ABC NAXIS NAXIS1 NAXIS12 NAXIS123 ABCDEFG ABCDEFGH ABCDEFGI ABCDEFGHI".split(' ') {
            let all: Vec<_> = header.cards.iter().filter_map(|card| value(card, name)).collect();
            assert_eq!(values(name), all, "{name}");
        }
    }
}
