//! PLIO_1, the line lists of IRAF for masks, section 10.4.3 of the FITS standard 4.0.
//!
//! A list is a program of 16-bit words. The highest four bits are an instruction, and the rest is its number. The
//! program keeps a value, which starts at 1, and writes runs of zeros or of this value from the first pixel to the
//! last.

/// Read a word, big-endian, if there is one.
fn word(list: &[u8], at: usize) -> Option<usize> {
    let bytes = list.get(2 * at..2 * at + 2)?;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]).into())
}

/// Decode a tile of `pixels` pixels. None means that it is damaged.
pub fn decode(list: &[u8], pixels: usize) -> Option<Vec<i32>> {
    // Short lists have their length in the third word. Newer ones have a negative number there, and then the length of
    // the header in the second word and the length of the list in the fourth and fifth.
    let (first, end) = match word(list, 2)? {
        end @ 1..=0x7fff => (3, end),
        _ => (word(list, 1)?, word(list, 4)? << 15 | word(list, 3)?),
    };
    let mut out = Vec::with_capacity(pixels);
    let (mut value, mut at) = (1_i32, first);
    while at < end && out.len() < pixels {
        let (instruction, number) = (word(list, at)? >> 12, word(list, at)? & 0xfff);
        at += 1;
        let after = pixels.min(out.len() + number);
        let step = number as i32;
        match instruction {
            // a run of zeros
            0 => out.resize(after, 0),
            // the value is a new number, whose high bits are in the next word
            1 => {
                value = (word(list, at)? << 12 | number) as i32;
                at += 1;
            }
            2 => value = value.wrapping_add(step),
            3 => value = value.wrapping_sub(step),
            // a run of the value
            4 => out.resize(after, value),
            // a run of zeros that ends with the value
            5 => {
                let is_whole = after == out.len() + number && number > 0;
                out.resize(after, 0);
                if is_whole {
                    out[after - 1] = value;
                }
            }
            // the value changes and is written once
            6 | 7 => {
                value = if instruction == 6 {
                    value.wrapping_add(step)
                } else {
                    value.wrapping_sub(step)
                };
                out.push(value);
            }
            _ => return None,
        }
    }
    out.resize(pixels, 0);
    Some(out)
}
