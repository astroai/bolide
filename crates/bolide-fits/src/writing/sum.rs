//! The checksum of data, while threads write them.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use bolide::kernels::{Work, with_wide_vectors};

/// A sum of 32-bit numbers in which every overflow counts as one, as DATASUM has it. The order of its parts does not
/// matter.
#[derive(Debug, Default)]
pub struct Sum(AtomicU64);

impl Sum {
    /// Add bytes that are written so many bytes behind the begin of the data.
    pub fn add(&self, from: usize, bytes: &[u8]) {
        // Bytes that do not begin with a whole number are worth something else, which a rotation makes up for.
        let part = with_wide_vectors(Add(bytes)).rotate_right(from as u32 % 4 * 8);
        self.0.fetch_add(part.into(), Relaxed);
    }

    pub fn get(&self) -> u32 {
        fold(self.0.load(Relaxed))
    }
}

fn fold(mut sum: u64) -> u32 {
    while sum > u32::MAX.into() {
        sum = (sum & u64::from(u32::MAX)) + (sum >> 32);
    }
    sum as u32
}

struct Add<'a>(&'a [u8]);

impl Work for Add<'_> {
    type Result = u32;

    #[inline(always)]
    fn run(self) -> u32 {
        let (words, rest) = self.0.as_chunks::<4>();
        let mut last = [0; 4];
        last[..rest.len()].copy_from_slice(rest);
        // Fewer than 2^32 numbers cannot overflow 64 bits.
        let sum: u64 = words.iter().map(|&word| u64::from(u32::from_be_bytes(word))).sum();
        fold(sum + u64::from(u32::from_be_bytes(last)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pieces_have_the_sum_of_the_whole() {
        let bytes: Vec<u8> = (0..10_007u32).map(|i| (i * i % 251) as u8).collect();
        let whole = Sum::default();
        whole.add(0, &bytes);
        for size in [1, 3, 4, 6, 1000, 4999] {
            let sum = Sum::default();
            for (i, piece) in bytes.chunks(size).enumerate() {
                sum.add(i * size, piece);
            }
            assert_eq!(sum.get(), whole.get(), "pieces of {size} bytes");
        }
    }
}
