//! Files and streams of LZ4, as its program and most libraries for it write them: blocks with a head in front.

use twox_hash::XxHash32;

use crate::lz::lz4_behind;
use crate::{Buffer, Encoder, Error, Result, damaged, unsupported};

/// The first four bytes of a frame.
const FRAME: u32 = 0x184d_2204;
/// Of one that anybody can put there for reasons of their own. The last four bits can be anything.
const OTHER: u32 = 0x184d_2a50;
/// Of one as the first versions wrote it.
const LEGACY: u32 = 0x184c_2102;
/// The bit of the length of a block that says that its bytes are not packed.
const PLAIN: u32 = 1 << 31;
/// The bytes of a block that we write, which is the most that there can be, and how a head says that.
const BLOCK: usize = 4 << 20;
const BLOCK_CODE: u8 = 7 << 4;

/// What the second part of the head says.
mod flags {
    pub const VERSION: u8 = 0b1100_0000;
    pub const VERSION_1: u8 = 0b0100_0000;
    pub const IS_INDEPENDENT: u8 = 1 << 5;
    pub const HAS_BLOCK_SUMS: u8 = 1 << 4;
    pub const HAS_SIZE: u8 = 1 << 3;
    pub const HAS_SUM: u8 = 1 << 2;
    pub const RESERVED: u8 = 1 << 1;
    pub const HAS_DICTIONARY: u8 = 1;
}

/// Reads what is in front of the blocks and between them.
struct Head<'a>(&'a [u8]);

impl<'a> Head<'a> {
    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        match self.0.split_at_checked(count) {
            Some((taken, rest)) => {
                self.0 = rest;
                Ok(taken)
            }
            None => damaged("a frame of lz4 ends too early"),
        }
    }

    fn number(&mut self) -> Result<u32> {
        let bytes = self.take(4)?;
        Ok(u32::from_le_bytes(bytes.try_into().expect("there are four")))
    }
}

fn check(sum: u32, bytes: &[u8], what: &str) -> Result<()> {
    if XxHash32::oneshot(0, bytes) == sum {
        return Ok(());
    }
    damaged(format!("the checksum of {what} of lz4 is wrong"))
}

/// Frames of LZ4, one or several behind each other, with all their checksums. Blocks can depend on those before them.
pub fn lz4_frames(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let (mut head, mut len) = (Head(packed), 0);
    loop {
        match head.number()? {
            FRAME => len += frame(&mut head, &mut out[len..])?,
            other if other & !15 == OTHER => {
                let size = head.number()?;
                head.take(size as usize)?;
            }
            LEGACY => return unsupported("this is a frame of the first versions of lz4, which nobody reads here"),
            _ => return damaged("a chunk is not what lz4 writes, because it has no frame"),
        }
        if head.0.is_empty() {
            return Ok(len);
        }
    }
}

/// The rest of a frame behind its first four bytes.
fn frame(rest: &mut Head, out: &mut [u8]) -> Result<usize> {
    let whole = rest.0;
    let about = rest.take(2)?;
    let (flags, code) = (about[0], about[1]);
    let has = |flag: u8| flags & flag != 0;
    if flags & flags::VERSION != flags::VERSION_1 || has(flags::RESERVED) || code & 0b1000_1111 != 0 || code < 4 << 4 {
        return damaged("a frame of lz4 has a head that there cannot be");
    }
    let most = 1usize << (8 + 2 * (code >> 4));
    let size = match has(flags::HAS_SIZE) {
        true => Some(u64::from_le_bytes(rest.take(8)?.try_into().expect("there are eight"))),
        false => None,
    };
    let dictionary = has(flags::HAS_DICTIONARY).then(|| rest.number()).transpose()?;
    let about = &whole[..whole.len() - rest.0.len()];
    if rest.take(1)?[0] != (XxHash32::oneshot(0, about) >> 8) as u8 {
        return damaged("the checksum of a head of lz4 is wrong");
    }
    if let Some(number) = dictionary {
        return unsupported(format!(
            "a frame of lz4 needs the dictionary {number}, which is not in it"
        ));
    }
    if size.is_some_and(|size| size > out.len() as u64) {
        return damaged("a frame of lz4 is longer than it should be");
    }
    let mut len = 0;
    loop {
        let size = rest.number()?;
        if size == 0 {
            break;
        }
        let packed = rest.take((size & !PLAIN) as usize)?;
        if has(flags::HAS_BLOCK_SUMS) {
            check(rest.number()?, packed, "a block")?;
        }
        // No block may have more bytes than the head says.
        let end = out.len().min(len + most);
        len = if size & PLAIN != 0 {
            let Some(room) = out[len..end].get_mut(..packed.len()) else {
                return damaged("a block of lz4 is longer than it should be");
            };
            room.copy_from_slice(packed);
            len + packed.len()
        } else if has(flags::IS_INDEPENDENT) {
            len + lz4_behind(packed, &mut out[len..end], 0)?
        } else {
            lz4_behind(packed, &mut out[..end], len)?
        };
    }
    if has(flags::HAS_SUM) {
        check(rest.number()?, &out[..len], "a frame")?;
    }
    if size.is_some_and(|size| size != len as u64) {
        return damaged("a frame of lz4 has not as many bytes as it says");
    }
    Ok(len)
}

impl Encoder {
    /// A frame of LZ4, as its program and other libraries read it. It says how long it is, and has blocks of 4 MB that
    /// do not depend on each other, and no checksums.
    pub fn lz4_frame(&mut self, bytes: &[u8], out: &mut Buffer) -> Result<usize> {
        let mut head = vec![flags::VERSION_1 | flags::IS_INDEPENDENT | flags::HAS_SIZE, BLOCK_CODE];
        head.extend((bytes.len() as u64).to_le_bytes());
        head.push((XxHash32::oneshot(0, &head) >> 8) as u8);
        let head = [&FRAME.to_le_bytes()[..], &head].concat();
        // A block that does not become smaller stays as it is. While it is packed, it can be a little longer.
        let room = |bytes: usize| lz4_flex::block::get_maximum_output_size(bytes.min(BLOCK));
        let whole = head.len() + bytes.len() + 4 * bytes.len().div_ceil(BLOCK) + 4;
        let out = out.sized(whole + room(bytes.len()))?;
        out[..head.len()].copy_from_slice(&head);
        let mut at = head.len();
        for block in bytes.chunks(BLOCK) {
            let place = &mut out[at + 4..];
            let len = lz4_flex::block::compress_into(block, &mut place[..room(block.len())]);
            let len = len.map_err(|error| Error::Internal(format!("lz4 failed: {error}")))?;
            let (len, plain) = if len < block.len() {
                (len, 0)
            } else {
                place[..block.len()].copy_from_slice(block);
                (block.len(), PLAIN)
            };
            out[at..at + 4].copy_from_slice(&(len as u32 | plain).to_le_bytes());
            at += 4 + len;
        }
        out[at..at + 4].fill(0);
        Ok(at + 4)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn there_and_back(bytes: &[u8]) -> Vec<u8> {
        let mut packed = Buffer::default();
        let len = Encoder::default().lz4_frame(bytes, &mut packed).unwrap();
        let packed = packed.bytes()[..len].to_vec();
        let mut back = vec![7; bytes.len()];
        assert_eq!(lz4_frames(&packed, &mut back).unwrap(), bytes.len());
        assert!(back == bytes);
        packed
    }

    #[test]
    fn frames_there_and_back() {
        let numbers: Vec<u8> = (0..1_500_000u32).flat_map(|i| (i / 3).to_le_bytes()).collect();
        let mut dice = 1u64;
        let noise = std::iter::repeat_with(|| {
            dice = dice.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (dice >> 56) as u8
        });
        for len in [0, 1, 100, BLOCK - 1, BLOCK, BLOCK + 1, numbers.len()] {
            let packed = there_and_back(&numbers[..len]);
            assert!(len < 1000 || packed.len() < len);
        }
        let noise: Vec<u8> = noise.take(BLOCK + 9).collect();
        assert_eq!(there_and_back(&noise).len(), noise.len() + 15 + 2 * 4 + 4);

        // Two frames, and something else between them.
        let first = there_and_back(&numbers[..1000]);
        let other = [&(OTHER + 3).to_le_bytes()[..], &5u32.to_le_bytes(), b"hello"].concat();
        let mut out = vec![0; 2000];
        let all = [&other[..], &first, &other, &first].concat();
        assert_eq!(lz4_frames(&all, &mut out).unwrap(), 2000);
        assert!(out[..1000] == numbers[..1000] && out[1000..] == numbers[..1000]);
        assert!(lz4_frames(&all, &mut out[1..]).is_err());
        for len in [0, 3, 7, 12, 20, all.len() - 1] {
            assert!(lz4_frames(&all[..len], &mut out).is_err(), "{len} bytes");
        }
        assert!(lz4_frames(&LEGACY.to_le_bytes(), &mut out).is_err());
    }
}
