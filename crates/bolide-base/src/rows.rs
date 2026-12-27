//! Arrays with the same number of rows, which several threads fill, each of them some of the rows of all arrays.

use std::ops::Range;
use std::sync::{Mutex, PoisonError};

/// The rows of some arrays, in pieces.
pub struct Rows<'a>(Vec<Mutex<Option<Piece<'a>>>>);

/// Some rows, and the bytes that they have in each array.
pub type Piece<'a> = (Range<usize>, Vec<&'a mut [u8]>);

impl<'a> Rows<'a> {
    /// The bytes of arrays that have so many rows each. A piece has `at_once` of them, and the last one what is left.
    /// There are no pieces if there is nothing to fill, because a file can say that it has 2^63 rows without any bytes.
    ///
    /// # Panics
    /// If the bytes of an array are not a multiple of the rows.
    pub fn new(arrays: impl IntoIterator<Item = &'a mut [u8]>, rows: usize, at_once: usize) -> Rows<'a> {
        let with_size = |array: &'a mut [u8]| {
            let row = array.len().checked_div(rows).unwrap_or(0);
            assert_eq!(array.len(), rows * row, "an array has parts of a row");
            (array, row)
        };
        let mut arrays: Vec<_> = arrays.into_iter().map(with_size).collect();
        let rows = if arrays.iter().any(|&(_, row)| row > 0) {
            rows
        } else {
            0
        };
        let mut part = |rows: Range<usize>| {
            let of_array = |(array, row): &mut (&'a mut [u8], usize)| {
                array
                    .split_off_mut(..rows.len() * *row)
                    .expect("the array has these rows")
            };
            let parts = arrays.iter_mut().map(of_array).collect();
            Mutex::new(Some((rows, parts)))
        };
        let at_once = at_once.max(1);
        let starts = (0..rows).step_by(at_once);
        Rows(starts.map(|start| part(start..rows.min(start + at_once))).collect())
    }

    /// The number of pieces.
    pub fn pieces(&self) -> usize {
        self.0.len()
    }

    /// A piece. It is None if somebody has taken it already.
    pub fn take(&self, piece: usize) -> Option<Piece<'a>> {
        self.0.get(piece)?.lock().unwrap_or_else(PoisonError::into_inner).take()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pool;

    #[test]
    fn every_piece_is_taken_once() {
        let (mut bytes, mut pairs, mut none) = (vec![0; 1000], vec![0; 2000], vec![]);
        let rows = Rows::new([&mut bytes[..], &mut pairs, &mut none], 1000, 64);
        assert_eq!(rows.pieces(), 16);
        pool::run(rows.pieces(), 4, |i| {
            let (some, mut parts) = rows.take(i).unwrap();
            for (row, byte) in some.zip(&mut *parts[0]) {
                *byte = row as u8;
            }
            parts[1].fill(i as u8);
            assert!(parts[2].is_empty());
        });
        assert!(rows.take(3).is_none() && rows.take(16).is_none());
        assert!(bytes.iter().enumerate().all(|(i, &byte)| byte == i as u8));
        assert!(pairs.iter().enumerate().all(|(i, &piece)| piece == (i / 128) as u8));
        assert_eq!(Rows::new([&mut none[..]], 0, 10).pieces(), 0);
        assert_eq!(Rows::new([&mut none[..]], usize::MAX, 10).pieces(), 0);
    }
}
