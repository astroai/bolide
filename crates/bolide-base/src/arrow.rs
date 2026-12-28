//! Columns in the memory layout of Apache Arrow, which pyarrow, Polars, DuckDB and pandas take over without a copy.

use std::ops::Range;

use crate::{Array, DType, Error, Result};

/// A column, or the fields of one that has a type made of others.
#[derive(Hash)]
pub struct Column {
    /// What the column is called.
    pub name: String,
    /// The type, as the C data interface of Arrow writes it.
    pub format: String,
    /// What else there is to know about it.
    pub notes: Vec<(String, String)>,
    /// How many values it has, with those that are missing.
    pub length: usize,
    /// How many values are missing.
    pub missing: usize,
    /// First the bits that say which values are there, if any is missing. What follows depends on the type.
    pub buffers: Vec<Option<Array>>,
    /// The fields of a type that is made of others, or the values of a column of lists.
    pub children: Vec<Column>,
}

/// A column in memory that belongs to somebody else.
pub struct Lent<'a> {
    /// What the column is called.
    pub name: &'a str,
    /// Its first value has this number in the buffers.
    pub first: usize,
    /// How many values it has, with those that are missing.
    pub length: usize,
    /// One bit for each value, which says whether it is there, or None if all are.
    pub valid: Option<&'a [u8]>,
    /// The values themselves.
    pub values: Values<'a>,
}

/// Values in memory that belongs to somebody else, by how they lie there.
pub enum Values<'a> {
    /// The bytes of numbers. `Bool` has one bit for each.
    Numbers(DType, &'a [u8]),
    /// Texts, or any other bytes of different lengths.
    Texts(Texts<'a>),
    /// Lists of `size` values each. List `i` begins with number `i * size` of them, counted from the first one that the
    /// column of all values has.
    Fixed {
        /// How many values a list has.
        size: usize,
        /// The values of all lists, one list behind the other.
        items: Box<Lent<'a>>,
    },
    /// Lists that have any number of values.
    Lists {
        /// Where each list begins in `items`.
        starts: Starts<'a>,
        /// The values of all lists, one list behind the other.
        items: Box<Lent<'a>>,
    },
    /// Anything else, such as times.
    Others,
}

impl Lent<'_> {
    /// Whether the value with number `i` in the buffers is missing.
    #[inline]
    pub fn is_missing(&self, i: usize) -> bool {
        self.valid.is_some_and(|bits| !bit(bits, i))
    }
}

/// Bit `i` of a row of them, as Arrow counts: from the lowest one of each byte on.
#[inline]
pub fn bit(bits: &[u8], i: usize) -> bool {
    bits[i / 8] >> (i % 8) & 1 == 1
}

/// Texts one behind the other. If the type says that they are UTF-8, they are. Others can be any bytes.
pub struct Texts<'a> {
    /// Where each text begins in `bytes`.
    pub starts: Starts<'a>,
    /// All texts, one behind the other.
    pub bytes: &'a [u8],
    /// Whether the type of the column says that they are UTF-8.
    pub is_utf8: bool,
}

impl<'a> Texts<'a> {
    /// The bytes of a text, which are UTF-8 in any case.
    #[inline]
    pub fn get(&self, i: usize) -> Result<&'a [u8]> {
        let text = &self.bytes[self.starts.range(i, self.bytes.len())?];
        if !self.is_utf8 && str::from_utf8(text).is_err() {
            return Err(Error::Encoding("Invalid UTF8 payload".into()));
        }
        Ok(text)
    }
}

/// Where texts or lists begin in what they consist of. Each of them ends where the next one begins.
#[derive(Clone, Copy)]
pub enum Starts<'a> {
    /// As numbers of 4 bytes.
    Short(&'a [u8]),
    /// As numbers of 8 bytes.
    Long(&'a [u8]),
}

impl Starts<'_> {
    /// Where the text or the list `i` begins. None behind the last one.
    pub fn get(&self, i: usize) -> Option<usize> {
        match self {
            Starts::Short(bytes) => usize::try_from(i32::from_ne_bytes(*bytes.as_chunks().0.get(i)?)).ok(),
            Starts::Long(bytes) => usize::try_from(i64::from_ne_bytes(*bytes.as_chunks().0.get(i)?)).ok(),
        }
    }

    /// The parts of number `i`, of which there are `count` in total.
    #[inline]
    pub fn range(&self, i: usize, count: usize) -> Result<Range<usize>> {
        self.get(i)
            .zip(self.get(i + 1))
            .filter(|(start, end)| start <= end && *end <= count)
            .map(|(start, end)| start..end)
            .ok_or_else(|| Error::Argument("a text or a list ends before it begins".into()))
    }
}

/// The name that Arrow has for numbers of a type, or None for complex ones and `BFloat16`, which it lacks.
pub fn format(dtype: DType) -> Option<&'static str> {
    Some(match dtype {
        DType::Bool => "b",
        DType::UInt8 => "C",
        DType::Int8 => "c",
        DType::UInt16 => "S",
        DType::Int16 => "s",
        DType::UInt32 => "I",
        DType::Int32 => "i",
        DType::UInt64 => "L",
        DType::Int64 => "l",
        DType::Float16 => "e",
        DType::Float32 => "f",
        DType::Float64 => "g",
        DType::BFloat16 | DType::Complex64 | DType::Complex128 => return None,
    })
}

/// The type of numbers that has this name.
pub fn dtype(format: &str) -> Option<DType> {
    use DType::*;
    let all = [
        Bool, UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64, Int64, Float16, Float32, Float64,
    ];
    all.into_iter().find(|&dtype| self::format(dtype) == Some(format))
}

/// One bit for each byte, which is set unless the byte is 0. The first byte becomes the lowest bit.
pub fn pack(bytes: &[u8]) -> Result<Array> {
    let mut packed = Array::new(DType::UInt8, &[bytes.len().div_ceil(8)])?;
    let (whole, rest) = bytes.as_chunks::<8>();
    let out = packed.bytes_mut();
    for (out, bytes) in out.iter_mut().zip(whole) {
        let bytes = u64::from_le_bytes(*bytes);
        // The sum has the highest bit of each byte that has any of the lower ones.
        let ones = (((bytes & 0x7f7f_7f7f_7f7f_7f7f) + 0x7f7f_7f7f_7f7f_7f7f) | bytes) >> 7 & 0x0101_0101_0101_0101;
        // The product has the lowest bit of byte `i` at bit `56 + i`.
        *out = (ones.wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
    }
    if !rest.is_empty() {
        out[whole.len()] = rest.iter().rev().fold(0, |bits, &byte| bits << 1 | u8::from(byte != 0));
    }
    Ok(packed)
}

impl Column {
    /// Rows of columns with the same length, which is what a table consists of.
    pub fn rows(columns: Vec<Column>, length: usize) -> Column {
        Column {
            name: String::new(),
            format: "+s".into(),
            notes: Vec::new(),
            length,
            missing: 0,
            buffers: vec![None],
            children: columns,
        }
    }

    /// Lists of `size` values each, one for each row.
    pub fn in_lists_of(self, size: usize, rows: usize) -> Column {
        Column {
            name: self.name.clone(),
            format: format!("+w:{size}"),
            notes: Vec::new(),
            length: rows,
            missing: 0,
            buffers: vec![None],
            children: vec![Column {
                name: "item".into(),
                ..self
            }],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_become_bits() {
        // Any other number than 0 stands for a true value.
        let some = [0, 1, 0, 0, 255, 128, 2, 0, 0, 0, 64, 127];
        let bytes: Vec<u8> = (0..77).map(|i| some[i % some.len()]).collect();
        let packed = pack(&bytes).unwrap();
        assert_eq!(packed.shape(), [10]);
        for (i, byte) in bytes.iter().enumerate() {
            assert_eq!(bit(packed.bytes(), i), *byte != 0, "bit {i}");
        }
        assert!(pack(&[]).unwrap().bytes().is_empty());
    }
}
