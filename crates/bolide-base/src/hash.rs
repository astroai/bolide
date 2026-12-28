//! A quick hasher for maps in which nobody can do harm with the keys that they choose: small numbers, or the names of a
//! few hundred files.

use std::hash::{BuildHasherDefault, Hasher};

const FACTOR: u64 = 0x9e37_79b9_7f4a_7c15;

#[derive(Default)]
pub struct Mixer(u64);

pub type Quick = BuildHasherDefault<Mixer>;

impl Hasher for Mixer {
    fn write(&mut self, bytes: &[u8]) {
        let (numbers, rest) = bytes.as_chunks();
        numbers
            .iter()
            .for_each(|&bytes| self.write_u64(u64::from_le_bytes(bytes)));
        if !rest.is_empty() {
            let mut number = [0; 8];
            number[..rest.len()].copy_from_slice(rest);
            self.write_u64(u64::from_le_bytes(number));
        }
    }

    fn write_u64(&mut self, number: u64) {
        self.0 = (self.0.rotate_left(26) ^ number).wrapping_mul(FACTOR);
    }

    fn write_u32(&mut self, number: u32) {
        self.write_u64(number.into());
    }

    fn write_usize(&mut self, number: usize) {
        self.write_u64(number as u64);
    }

    fn finish(&self) -> u64 {
        // The highest bits are the best ones, and a map takes some of both ends. The last letters of a name may have
        // changed nothing but the highest eight, so all of them are mixed once more.
        let number = (self.0 ^ self.0 >> 32).wrapping_mul(FACTOR);
        number ^ number >> 32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::ffi::OsString;
    use std::hash::{BuildHasher, Hash};

    /// How many of 1,024 places these 1,000 keys get. 638 would be usual.
    fn places<K: Hash>(key: impl Fn(u32) -> K) -> usize {
        let hashes = (0..1000).map(|i| Quick::new().hash_one(key(i)));
        let both_ends: Vec<_> = hashes.map(|hash| (hash % 1024, hash >> 54)).collect();
        let low: HashSet<_> = both_ends.iter().map(|ends| ends.0).collect();
        let high: HashSet<_> = both_ends.iter().map(|ends| ends.1).collect();
        low.len().min(high.len())
    }

    #[test]
    fn keys_that_look_alike_get_different_places() {
        for length in 0..24 {
            let start = "/".repeat(length);
            for end in ["", "s", ".fits", ".fits.fz"] {
                let places = places(|i| OsString::from(format!("{start}{i:03}{end}")));
                assert!(places > 550, "{places} for {start}000{end}");
            }
        }
        for step in [1, 2, 1 << 8, 1 << 16, 1 << 20] {
            assert!(places(|i| i * step) > 550, "{step}");
            assert!(places(|i| (u64::from(i) << 32, u64::from(step))) > 550, "{step}");
        }
    }
}
