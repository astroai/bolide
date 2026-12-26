//! Blocks of bytes, as compressed tables hold them: a column of some rows, or one array of variable length. Other than
//! the tiles of images, they are always wanted as a whole, and as the big-endian bytes that a file has.

use bolide_pack::deflate::{self, Trouble, Wrapper};

use crate::encode;
use crate::rice::{self, Rice, State};
use crate::{Result, file_error};

/// So many numbers of RICE_1 are decoded at once.
const AT_ONCE: usize = 1 << 12;
/// The codes of so many numbers are never as long as this, and 32 bits can count its bits.
const MOST_BYTES: usize = 1 << 28;

/// Unpack gzip or zlib into exactly this room. Several streams of gzip in a row count as one, until the room is full.
pub fn gunzip(packed: &[u8], out: &mut [u8]) -> Result<()> {
    const GZIP: &[u8] = &[0x1f, 0x8b];
    let is_gzip = packed.starts_with(GZIP);
    let wrapper = if is_gzip { Wrapper::Gzip } else { Wrapper::Zlib };
    let (room, mut read, mut written) = (out.len(), 0, 0);
    loop {
        let done = deflate::unpack(&packed[read..], wrapper, &mut out[written..]);
        let (bytes_read, bytes_written) = done.map_err(|trouble| match trouble {
            Trouble::Cut => file_error!("a gzip stream is cut off"),
            Trouble::Invalid => file_error!("this is no valid gzip stream"),
            Trouble::TooLong => file_error!("more than {room} bytes come out"),
        })?;
        read += bytes_read;
        written += bytes_written;
        if written == room {
            return Ok(());
        }
        if !(is_gzip && packed[read..].starts_with(GZIP)) {
            return Err(file_error!("only {written} of {room} bytes came out"));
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
