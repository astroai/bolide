//! BZIP2, for blocks of which all bytes are in memory.

mod pack;
mod rotations;
mod together;
mod unpack;

use std::io::{self, Read};

use bzip2::bufread::BzDecoder;

pub use pack::Packer;
pub use together::{Run, unpack_together};

/// Put the content of one stream behind `out`, and say how many bytes the stream has. This is for a stream that
/// [`unpack_together`] has left: it can be from before 1997, and otherwise the error says what is wrong. If that is
/// [`UnexpectedEof`](io::ErrorKind::UnexpectedEof), the end of the stream is missing, and `out` has what came before.
pub fn unpack_more(packed: &[u8], out: &mut Vec<u8>) -> io::Result<usize> {
    let mut stream = BzDecoder::new(packed);
    read_all(&mut stream, out)?;
    Ok(packed.len() - stream.into_inner().len())
}

/// Like `read_to_end`, which ends the process when there is no memory for some of what it has read.
fn read_all(stream: &mut impl Read, out: &mut Vec<u8>) -> io::Result<()> {
    let mut some = [0; 1 << 13];
    loop {
        match stream.read(&mut some)? {
            0 => return Ok(()),
            n => {
                out.try_reserve(n)?;
                out.extend_from_slice(&some[..n]);
            }
        }
    }
}

/// Unpacks one stream after the other, in the same memory.
#[derive(Default)]
pub struct Unpacker(Vec<u32>);

impl Unpacker {
    /// Put the content of a stream into `out`, which loses what it has. None means that the stream is damaged, or that
    /// it holds more than `most` bytes.
    pub fn unpack(&mut self, packed: &[u8], most: usize, out: &mut Vec<u8>) -> Option<()> {
        out.clear();
        if unpack::usual(packed, most, &mut self.0, out).is_some() {
            return Some(());
        }
        // The library knows all kinds of streams, but it sets 464 KB to zero or more for each. That takes longer than
        // to unpack a small tile.
        out.clear();
        // One more, to see whether there are too many. Nobody has room for all that a `usize` can say.
        let one_more = (most as u64).saturating_add(1);
        read_all(&mut BzDecoder::new(packed).take(one_more), out).ok()?;
        (out.len() <= most).then_some(())
    }

    /// The memory that it keeps.
    pub fn size(&self) -> usize {
        size_of::<u32>() * self.0.capacity()
    }
}

/// The checksum of a block. It is that of gzip with all bits in the other direction.
fn checksum(bytes: &[u8]) -> u32 {
    let mut sum = crc32fast::Hasher::new();
    for bytes in bytes.chunks(1024) {
        let mut turned = [0; 1024];
        turned
            .iter_mut()
            .zip(bytes)
            .for_each(|(to, byte)| *to = byte.reverse_bits());
        sum.update(&turned[..bytes.len()]);
    }
    sum.finalize().reverse_bits()
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_checksum_is_that_of_others() {
        assert_eq!(super::checksum(b"123456789"), 0xfc89_1918);
        assert_eq!(super::checksum(b""), 0);
    }
}
