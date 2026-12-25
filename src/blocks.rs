//! Blocks of bytes, as compressed tables hold them: a column of some rows, or one array of variable length. Other than
//! the tiles of images, they are always wanted as a whole, and as the big-endian bytes that a file has.

use bolide_deflate::Deflate;
use flate2::{Crc, Decompress, FlushDecompress, Status};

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
#[derive(Default)]
pub struct Gzip(Deflate);

impl Gzip {
    /// What zlib writes at its fastest level on Unix.
    const START: [u8; 10] = [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 4, 3];

    /// The room that is always enough for a block.
    pub fn most(bytes: usize) -> usize {
        Gzip::START.len() + Deflate::most(bytes) + 8
    }

    /// Return how many bytes it takes in `out`, which has [`Gzip::most`] of them.
    pub fn pack(&mut self, bytes: &[u8], out: &mut [u8]) -> usize {
        let (start, out) = out.split_at_mut(Gzip::START.len());
        start.copy_from_slice(&Gzip::START);
        let end = self.0.pack(bytes, out);
        let mut sum = Crc::new();
        sum.update(bytes);
        // The size counts up to 2^32 and then from 0 again.
        let about = [sum.sum(), bytes.len() as u32].map(u32::to_le_bytes);
        out[end..end + 8].copy_from_slice(about.as_flattened());
        start.len() + end + 8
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
