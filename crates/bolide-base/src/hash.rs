//! A quick hasher for maps in which nobody can do harm with the keys that they choose: small numbers, or the names of a few
//! hundred files.

use std::hash::{BuildHasherDefault, Hasher};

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
        self.0 = (self.0.rotate_left(26) ^ number).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn write_u32(&mut self, number: u32) {
        self.write_u64(number.into());
    }

    fn write_usize(&mut self, number: usize) {
        self.write_u64(number as u64);
    }

    fn finish(&self) -> u64 {
        // The best bits are the highest ones, and the map takes some of both ends.
        self.0 ^ self.0 >> 32
    }
}
