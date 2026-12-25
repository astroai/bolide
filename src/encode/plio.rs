//! PLIO_1, line lists of IRAF. [`crate::plio`] describes the format and decodes it.

/// The largest number that fits into 12 bits.
const LONGEST: usize = 4095;

/// Instructions, in the highest 4 bits of a word.
const ZEROS: u16 = 0 << 12;
const SET: u16 = 1 << 12;
const ADD: u16 = 2 << 12;
const SUBTRACT: u16 = 3 << 12;
const RUN: u16 = 4 << 12;
const ZEROS_AND_ONE: u16 = 5 << 12;
/// Added to `ADD` or `SUBTRACT`: write one pixel with the new value.
const AND_ONE: u16 = 4 << 12;

/// Write a tile, as big-endian words. Negative pixels count as zeros, and only the lowest 28 bits of others are kept.
pub fn encode(pixels: &[i32]) -> Vec<u8> {
    if pixels.is_empty() {
        return Vec::new();
    }
    // The header holds its own length and that of the list, which comes last.
    let mut words = Vec::with_capacity(pixels.len() + 16);
    words.extend([0, 7, -100_i16 as u16, 0, 0, 0, 0]);
    let (mut value, mut zeros) = (1, 0);
    for run in pixels.chunk_by(|a, b| a.max(&0) == b.max(&0)) {
        let (pixel, n) = (run[0], run.len());
        if pixel <= 0 {
            zeros = n;
            continue;
        }
        let step = pixel - value;
        value = pixel;
        if step.unsigned_abs() as usize > LONGEST {
            words.extend([SET | (pixel & 0xfff) as u16, (pixel >> 12) as u16]);
        } else if step != 0 {
            let is_alone = (n, zeros) == (1, 0);
            let how = if step > 0 { ADD } else { SUBTRACT } + if is_alone { AND_ONE } else { 0 };
            words.push(how | step.unsigned_abs() as u16);
            if is_alone {
                continue;
            }
        }
        push_runs(&mut words, ZEROS, zeros);
        match words.last_mut() {
            // CFITSIO does this for a full word as well, where the number does not fit, and the pixels are lost.
            Some(last) if n == 1 && zeros % LONGEST != 0 => *last += ZEROS_AND_ONE + 1,
            _ => push_runs(&mut words, RUN, n),
        }
        zeros = 0;
    }
    push_runs(&mut words, ZEROS, zeros);
    (words[3], words[4]) = ((words.len() % 32768) as u16, (words.len() / 32768) as u16);
    let mut bytes = vec![0; words.len() * 2];
    for (bytes, word) in bytes.as_chunks_mut().0.iter_mut().zip(&words) {
        *bytes = word.to_be_bytes();
    }
    bytes
}

fn push_runs(words: &mut Vec<u16>, instruction: u16, mut n: usize) {
    while n > 0 {
        words.push(instruction | n.min(LONGEST) as u16);
        n -= n.min(LONGEST);
    }
}
