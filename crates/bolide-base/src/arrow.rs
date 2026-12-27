//! Columns in the memory layout of Apache Arrow, which pyarrow, Polars, DuckDB and pandas take over without a copy.

use crate::{Array, DType, Result};

/// A column, or the fields of one that has a type made of others.
#[derive(Hash)]
pub struct Column {
    pub name: String,
    /// The type, as the C data interface of Arrow writes it.
    pub format: String,
    /// What else there is to know about it.
    pub notes: Vec<(String, String)>,
    pub length: usize,
    /// How many values are missing.
    pub missing: usize,
    /// First the bits that say which values are there, if any is missing. What follows depends on the type.
    pub buffers: Vec<Option<Array>>,
    pub children: Vec<Column>,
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

/// One bit for each byte, which is 0 or 1. The first byte becomes the lowest bit.
pub fn pack(bytes: &[u8]) -> Result<Array> {
    let mut packed = Array::new(DType::UInt8, &[bytes.len().div_ceil(8)])?;
    let (whole, rest) = bytes.as_chunks::<8>();
    let out = packed.bytes_mut();
    for (out, bytes) in out.iter_mut().zip(whole) {
        // The product has the lowest bit of byte `i` at bit `56 + i`.
        *out = (u64::from_le_bytes(*bytes).wrapping_mul(0x0102_0408_1020_4080) >> 56) as u8;
    }
    if !rest.is_empty() {
        out[whole.len()] = rest.iter().rev().fold(0, |bits, byte| bits << 1 | byte);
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
        let bytes: Vec<u8> = (0..77).map(|i| u8::from(i % 3 == 0 || i == 76)).collect();
        let packed = pack(&bytes).unwrap();
        assert_eq!(packed.shape(), [10]);
        for (i, byte) in bytes.iter().enumerate() {
            assert_eq!(packed.bytes()[i / 8] >> (i % 8) & 1, *byte, "bit {i}");
        }
        assert!(pack(&[]).unwrap().bytes().is_empty());
    }
}
