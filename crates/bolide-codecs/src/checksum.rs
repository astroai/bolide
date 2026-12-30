//! Checksums of chunks.

use bolide_pack::wide::{Work, with_wide_vectors};

/// So many sums go on next to each other, each with every 32nd word.
const LANES: usize = 32;
/// After so many steps, the sums of sums still fit into 32 bits: 256 * 257 / 2 * 65535 < 2^32.
const STEPS: usize = 256;

/// The checksum of Fletcher over words of 16 bits with the high byte first. A byte that is left over at
/// the end is the high byte of one more word.
pub fn fletcher32(bytes: &[u8]) -> u32 {
    let (sum, sum_of_sums) = with_wide_vectors(Fletcher(bytes));
    (sum_of_sums as u32) << 16 | sum as u32
}

/// The checksum of gzip, PNG and zip files: CRC-32 as ISO 3309 has it.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut sum = libdeflater::Crc::new();
    sum.update(bytes);
    sum.sum()
}

/// The checksum of zlib.
pub fn adler32(bytes: &[u8]) -> u32 {
    let mut sum = libdeflater::Adler32::new();
    sum.update(bytes);
    sum.sum()
}

/// The checksum CRC-32C, with the polynomial of Castagnoli, for which processors have an instruction.
pub fn crc32c(bytes: &[u8]) -> u32 {
    ::crc32c::crc32c(bytes)
}

/// Gives the sum of all words, and the sum of what this was after each word. Both are less than 2^16.
struct Fletcher<'a>(&'a [u8]);

impl Work for Fletcher<'_> {
    type Result = (u64, u64);

    #[inline(always)]
    fn run(self) -> (u64, u64) {
        let (mut a, mut b) = (0, 0);
        let (words, odd) = self.0.as_chunks::<2>();
        let (steps, rest) = words.as_chunks::<LANES>();
        for steps in steps.chunks(STEPS) {
            let (mut sums, mut sums_of_sums) = ([0u32; LANES], [0u32; LANES]);
            for step in steps {
                for lane in 0..LANES {
                    sums[lane] += u32::from(u16::from_be_bytes(step[lane]));
                    sums_of_sums[lane] += sums[lane];
                }
            }
            // A word is in the sum of sums as often as there are words from it on: a whole step for each step from its
            // own on, without the lanes before its own.
            b += a * (steps.len() * LANES) as u64;
            for lane in 0..LANES {
                b += LANES as u64 * u64::from(sums_of_sums[lane]) - lane as u64 * u64::from(sums[lane]);
                a += u64::from(sums[lane]);
            }
            (a, b) = (fold(a), fold(b));
        }
        for word in rest {
            a += u64::from(u16::from_be_bytes(*word));
            b += a;
        }
        if let [last] = odd {
            a += u64::from(*last) << 8;
            b += a;
        }
        (fold(a), fold(b))
    }
}

/// The number modulo 65535 as this checksum has it, which never makes 0 of anything but 0.
#[inline(always)]
fn fold(mut sum: u64) -> u64 {
    while sum > 0xffff {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_the_same_word_by_word() {
        // Another way to say it, which nobody would call quick.
        let fold = |sum: u64| if sum == 0 { 0 } else { (sum - 1) % 0xffff + 1 };
        let one_by_one = |bytes: &[u8]| {
            let (mut a, mut b) = (0u64, 0u64);
            for word in bytes.chunks(2) {
                a = fold(a + (u64::from(word[0]) << 8 | u64::from(*word.get(1).unwrap_or(&0))));
                b = fold(b + a);
            }
            (b << 16 | a) as u32
        };
        let mut dice = 1u64;
        let mut bytes: Vec<u8> = std::iter::repeat_with(|| {
            dice = dice.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (dice >> 56) as u8
        })
        .take(70_000)
        .collect();
        for len in (0..200).chain([16_383, 16_384, 16_385, 32_770, 69_999, 70_000]) {
            assert_eq!(fletcher32(&bytes[..len]), one_by_one(&bytes[..len]), "{len} bytes");
        }
        // The largest sums that there can be.
        bytes.fill(0xff);
        assert_eq!(fletcher32(&bytes), one_by_one(&bytes));
        assert_eq!(fletcher32(&[0; 99]), 0);
        // What others say about these, for words with the low byte first.
        assert_eq!(fletcher32(b"abcde").swap_bytes(), 0xc729_f04f);
        assert_eq!(fletcher32(b"abcdefgh").swap_bytes(), 0x9591_ebe1);
    }

    #[test]
    fn the_sums_that_everybody_knows() {
        // What catalogues of such checksums say about these nine bytes.
        let bytes = b"123456789";
        assert_eq!(
            [crc32(bytes), crc32c(bytes), adler32(bytes)],
            [0xcbf4_3926, 0xe306_9283, 0x091e_01de]
        );
        assert_eq!([crc32(&[]), crc32c(&[]), adler32(&[])], [0, 0, 1]);
        // RFC 3720 has this one.
        assert_eq!(crc32c(&[0; 32]), 0x8a91_36aa);
    }
}
