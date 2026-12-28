//! Numbers of any number of bits, one after the other.

use crate::{Result, damaged};

/// Reads numbers whose highest bit comes first.
pub struct Bits<'a> {
    data: &'a [u8],
    /// The next bits, from the highest one on. Behind the first `ready` there are zeros, or bits that come again with
    /// the next word.
    next: u64,
    ready: u32,
    /// How many bits behind the end were asked for.
    missing: u64,
}

impl<'a> Bits<'a> {
    /// Starts with the highest bit of the first byte.
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            next: 0,
            ready: 0,
            missing: 0,
        }
    }

    /// After this, at least 56 bits are ready. Behind the end of the data, they are 0.
    #[inline(always)]
    fn fill(&mut self) {
        if let Some((word, _)) = self.data.split_first_chunk::<8>() {
            self.next |= u64::from_be_bytes(*word) >> self.ready;
            let bytes = (63 - self.ready) / 8;
            self.data = &self.data[bytes as usize..];
            self.ready += 8 * bytes;
        } else {
            while self.ready <= 56 {
                match self.data.split_first() {
                    Some((&byte, rest)) => {
                        self.next |= u64::from(byte) << (56 - self.ready);
                        self.data = rest;
                    }
                    None => self.missing += 8,
                }
                self.ready += 8;
            }
        }
    }

    /// The next number, of up to 64 bits.
    #[inline(always)]
    pub fn get(&mut self, bits: u32) -> u64 {
        if bits > 56 {
            let high = self.get(bits - 32);
            return high << 32 | self.get(32);
        }
        if bits == 0 {
            return 0;
        }
        if self.ready < bits {
            self.fill();
        }
        let number = self.next >> (64 - bits);
        self.next <<= bits;
        self.ready -= bits;
        number
    }

    /// How many zeros come before the next one, which is skipped as well. Without an end, there are too many.
    #[inline(always)]
    pub fn zeros(&mut self) -> u32 {
        let mut zeros = 0;
        loop {
            let here = self.next.leading_zeros();
            if here < self.ready {
                self.next = self.next << here << 1;
                self.ready -= here + 1;
                return zeros + here;
            }
            zeros += self.ready;
            (self.next, self.ready) = (0, 0);
            if self.data.is_empty() {
                self.missing += 1 << 32;
                return zeros;
            }
            self.fill();
        }
    }

    /// Whether everything that was asked for was there.
    pub fn check(&self) -> Result<()> {
        if self.missing > u64::from(self.ready) {
            return damaged("a chunk ends too early");
        }
        Ok(())
    }
}

/// Writes numbers whose highest bit comes first.
pub struct Writer<'a> {
    out: &'a mut [u8],
    at: usize,
    /// The bits that wait, from the highest one on. There are fewer than 8 between two numbers.
    next: u64,
    waiting: u32,
}

impl<'a> Writer<'a> {
    /// There has to be room for so many bytes more than there are bits for.
    pub const SPARE: usize = 8;

    /// Starts with the highest bit of the first byte.
    pub fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            at: 0,
            next: 0,
            waiting: 0,
        }
    }

    /// Writes the lowest bits of a number, of which there are up to 64. The others have to be zero.
    #[inline(always)]
    pub fn put(&mut self, number: u64, bits: u32) {
        if bits > 56 {
            self.put(number >> 32, bits - 32);
            return self.put(number & u64::from(u32::MAX), 32);
        }
        if bits == 0 {
            return;
        }
        self.next |= number << (64 - self.waiting - bits);
        self.waiting += bits;
        self.out[self.at..self.at + 8].copy_from_slice(&self.next.to_be_bytes());
        let bytes = self.waiting / 8;
        self.at += bytes as usize;
        self.next <<= 8 * bytes;
        self.waiting %= 8;
    }

    /// Writes the last bits, and zeros behind them.
    pub fn finish(self) {
        self.out[self.at..].fill(0);
        self.out[self.at] = (self.next >> 56) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_come_highest_first() {
        let data: Vec<u8> = (1..=40).collect();
        let mut bits = Bits::new(&data);
        assert_eq!((bits.get(8), bits.get(4), bits.get(12)), (1, 0, 0x203));
        assert_eq!(bits.get(64), 0x0405060708090a0b);
        assert_eq!((bits.zeros(), bits.get(3)), (4, 4));
        for byte in 13..=40 {
            assert_eq!(bits.get(8), byte);
        }
        bits.check().unwrap();
        bits.get(1);
        assert!(bits.check().is_err());
    }

    #[test]
    fn what_is_written_is_read() {
        for bits in 1..=64 {
            let numbers: Vec<u64> = (1..100u64)
                .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits))
                .collect();
            let len = (99 * bits as usize).div_ceil(8);
            let mut out = vec![0xff; len + 3 * Writer::SPARE];
            let mut writer = Writer::new(&mut out);
            numbers.iter().for_each(|&number| writer.put(number, bits));
            writer.finish();
            let mut read = Bits::new(&out);
            assert!(numbers.iter().all(|&number| read.get(bits) == number), "{bits} bits");
            // Nothing of what was there before is left.
            assert!(out[len..].iter().all(|&byte| byte == 0), "{bits} bits");
            let mut read = Bits::new(&out[..len]);
            assert!(numbers.iter().all(|&number| read.get(bits) == number), "{bits} bits");
            read.check().unwrap();
            read.get(8);
            assert!(read.check().is_err());
        }
    }

    #[test]
    fn long_rows_of_zeros_are_counted() {
        let mut data = vec![0; 20];
        data.push(0b0010_0001);
        let mut bits = Bits::new(&data);
        assert_eq!((bits.zeros(), bits.zeros()), (162, 4));
        bits.check().unwrap();
        bits.zeros();
        assert!(bits.check().is_err());
        // The data can also end where nothing else is ready.
        for len in 0..30 {
            for before in 0..=8 * len {
                let data = vec![0; len];
                let mut bits = Bits::new(&data);
                (0..before).for_each(|_| assert_eq!(bits.get(1), 0));
                bits.check().unwrap();
                bits.zeros();
                assert!(bits.check().is_err(), "{before} bits of {len} bytes");
            }
        }
    }
}
