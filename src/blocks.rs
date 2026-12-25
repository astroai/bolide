//! Blocks of bytes, as compressed tables hold them: a column of some rows, or one array of variable length. Other than
//! the tiles of images, they are always wanted as a whole, and as the big-endian bytes that a file has.

use flate2::{Compress, Compression, Decompress, FlushCompress, FlushDecompress, Status};

use crate::encode;
use crate::rice::{self, Rice, State};
use crate::{Result, file_error};

/// So many numbers of RICE_1 are decoded at once.
const AT_ONCE: usize = 1 << 12;
/// The codes of so many numbers are never as long as this, and 32 bits can count its bits.
const MOST_BYTES: usize = 1 << 28;

/// Unpack gzip or zlib into exactly this room.
pub fn gunzip(packed: &[u8], out: &mut [u8]) -> Result<()> {
    let mut inflate = if packed.starts_with(&[0x1f, 0x8b]) {
        Decompress::new_gzip(15)
    } else {
        Decompress::new(true)
    };
    loop {
        let before = (inflate.total_in(), inflate.total_out());
        let (rest, room) = (&packed[before.0 as usize..], &mut out[before.1 as usize..]);
        let status = inflate.decompress(rest, room, FlushDecompress::None);
        let after = (inflate.total_in(), inflate.total_out());
        let is_full = after.1 == out.len() as u64;
        match status {
            Ok(Status::StreamEnd) if is_full => return Ok(()),
            Ok(Status::StreamEnd) => return Err(file_error!("only {} of {} bytes came out", after.1, out.len())),
            Ok(_) if after != before => {}
            Ok(_) if after.0 == packed.len() as u64 => return Err(file_error!("a gzip stream is cut off")),
            Ok(_) if is_full => return Err(file_error!("more than {} bytes come out", out.len())),
            _ => return Err(file_error!("this is no valid gzip stream")),
        }
    }
}

/// Packs one block after the other with gzip, in the same memory.
pub struct Gzip(Compress);

impl Default for Gzip {
    fn default() -> Self {
        // CFITSIO uses level 1 of zlib. That of zlib-rs makes real images 1.5 times as large.
        Gzip(Compress::new_gzip(Compression::new(2), 15))
    }
}

impl Gzip {
    /// The room that is always enough for a block.
    pub fn most(bytes: usize) -> usize {
        bytes + bytes / 7 + 64
    }

    /// Return how many bytes it takes, or None when the room is too small.
    pub fn pack(&mut self, bytes: &[u8], out: &mut [u8]) -> Option<usize> {
        let Gzip(deflate) = self;
        deflate.reset();
        loop {
            let before = (deflate.total_in(), deflate.total_out());
            let (rest, room) = (&bytes[before.0 as usize..], &mut out[before.1 as usize..]);
            // The library takes 4 GB at most at a time, and must not finish before the last ones.
            let (now, flush) = match rest.split_at_checked(u32::MAX as usize) {
                Some((now, _)) => (now, FlushCompress::None),
                None => (rest, FlushCompress::Finish),
            };
            let status = deflate.compress(now, room, flush).ok()?;
            let after = (deflate.total_in(), deflate.total_out());
            match status {
                Status::StreamEnd => return Some(after.1 as usize),
                _ if after == before => return None,
                _ => {}
            }
        }
    }
}

/// Decode as many numbers as `out` has room for. They have a `size` of 1, 2 or 4 bytes.
pub fn rice_decode(mut stream: &[u8], size: usize, out: &mut [u8]) -> Result<()> {
    let rice = Rice {
        bytepix: size as i32,
        block: encode::rice::BLOCK as i32,
    };
    let cut_off = || file_error!("a RICE_1 stream is cut off");
    if stream.len() < size {
        return Err(cut_off());
    }
    let mut state = State::first(stream, rice);
    let mut numbers = [0; AT_ONCE];
    for out in out.chunks_mut(AT_ONCE * size) {
        let numbers = &mut numbers[..out.len() / size];
        // Go on with the byte that has the next bit.
        stream = &stream[(state.bit / 8) as usize..];
        let ahead = &stream[..stream.len().min(MOST_BYTES)];
        state = rice::decode(ahead, state.later(state.bit & !7), rice, numbers);
        if u64::from(state.bit) > 8 * ahead.len() as u64 {
            return Err(cut_off());
        }
        match size {
            1 => write::<1>(numbers, out),
            2 => write::<2>(numbers, out),
            _ => write::<4>(numbers, out),
        }
    }
    Ok(())
}

/// The lowest bytes of every number.
fn write<const SIZE: usize>(numbers: &[i32], out: &mut [u8]) {
    for (out, number) in out.as_chunks_mut::<SIZE>().0.iter_mut().zip(numbers) {
        out.copy_from_slice(&number.to_be_bytes()[4 - SIZE..]);
    }
}

/// Encode numbers that have a `size` of 1, 2 or 4 bytes.
pub fn rice_encode<'a>(bytes: &[u8], size: usize, out: &'a mut encode::rice::Writer) -> &'a [u8] {
    match size {
        1 => encode::rice::encode(bytes, out),
        2 => encode::rice::encode(&numbers(bytes, i16::from_be_bytes), out),
        _ => encode::rice::encode(&numbers(bytes, i32::from_be_bytes), out),
    }
}

fn numbers<T, const SIZE: usize>(bytes: &[u8], number: fn([u8; SIZE]) -> T) -> Vec<T> {
    bytes.as_chunks().0.iter().map(|&bytes| number(bytes)).collect()
}
