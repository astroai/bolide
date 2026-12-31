//! Decoders for the chunks in which files keep arrays, and encoders. They know nothing about any format of files.
//!
//! Each decoder fills the front of `out` and says how many bytes that are. Bytes that no encoder writes are an error,
//! and so are more bytes than `out` has room for. What is behind the end of `out` was never touched, and what is in it
//! after an error can be anything.
//!
//! `README.md` has a table of the codecs, says which one is for what, and has examples.

pub mod bits;
mod blosc;
mod blosc_encode;
mod buffer;
mod checksum;
mod encode;
mod frames;
mod jpegls;
mod lz;
mod shuffle;
#[allow(unsafe_code)]
mod squares;
mod szip;
mod vbz;
pub mod zfp;

pub use blosc_encode::{Blosc, BloscCodec, Sort};
pub use bolide_base::{Error, Result};
use bolide_pack::deflate::{Trouble, Unpacker, Wrapper};
pub use buffer::Buffer;
pub use checksum::{adler32, crc32, crc32c, fletcher32};
pub use encode::{Encoder, shuffle, shuffle_bits, shuffle_bits_into};
pub use frames::lz4_frames;
pub use jpegls::jpegls;
pub use lz::{lz4, lzf};
pub use shuffle::{unshuffle, unshuffle_bits};
pub use szip::Szip;
pub use vbz::Vbz;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

/// The bytes are not what they should be.
pub(crate) fn damaged<T>(text: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("this file is damaged: {text}")))
}

pub(crate) fn unsupported<T>(text: impl Into<String>) -> Result<T> {
    Err(Error::Unsupported(text.into()))
}

/// Decoders that need memory of their own, which they use again for the next chunk. Each thread should have one.
#[derive(Default)]
pub struct Decoder {
    inflate: Option<libdeflater::Decompressor>,
    members: Unpacker,
    zstd: Option<zstd_safe::DCtx<'static>>,
    sorted: Buffer,
    room: Buffer,
}

impl Decoder {
    /// Deflate with the head and the checksum of zlib.
    pub fn zlib(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        inflated(
            self.inflate
                .get_or_insert_with(libdeflater::Decompressor::new)
                .zlib_decompress(packed, out),
        )
    }

    /// Deflate as the program gzip writes it. A file can have several members behind each other, and zeros at the end.
    pub fn gzip(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        let (mut rest, mut len) = (packed, 0);
        loop {
            let (read, written) = match self.members.unpack(rest, Wrapper::Gzip, &mut out[len..]) {
                Ok(done) => done,
                Err(Trouble::Invalid) => return damaged("a chunk is not what gzip writes"),
                Err(Trouble::Cut) => return damaged("a chunk ends too early"),
                Err(Trouble::TooLong) => return damaged("a chunk is longer than it should be"),
            };
            (rest, len) = (&rest[read..], len + written);
            if rest.iter().all(|&byte| byte == 0) {
                return Ok(len);
            }
        }
    }

    /// One frame of Zstandard, or several behind each other.
    pub fn zstd(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        let zstd = self.zstd.get_or_insert_with(zstd_safe::DCtx::create);
        zstd.decompress(out, packed)
            .or_else(|code| damaged(format!("zstd says {}", zstd_safe::get_error_name(code))))
    }

    /// One stream of bzip2, as `BZ2_bzBuffToBuffCompress` and the program write it.
    pub fn bzip2(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        let mut state = bzip2::Decompress::new(false);
        match state.decompress(packed, out) {
            Ok(bzip2::Status::StreamEnd) => Ok(state.total_out() as usize),
            _ => damaged("a chunk is not what bzip2 writes"),
        }
    }

    /// Undoes bitshuffle as [`unshuffle_bits`] does it, without new memory for each call.
    pub fn unshuffle_bits(&mut self, size: usize, sorted: &[u8], out: &mut [u8]) -> Result<usize> {
        shuffle::bits(size, sorted, out, &mut self.room)
    }

    /// Gives memory back, if it has become more than this.
    pub fn shrink(&mut self, most: usize) {
        for buffer in [&mut self.sorted, &mut self.room] {
            buffer.shrink(most);
        }
    }
}

fn inflated(answer: std::result::Result<usize, libdeflater::DecompressionError>) -> Result<usize> {
    answer.or_else(|error| match error {
        libdeflater::DecompressionError::BadData => damaged("a chunk is not what gzip writes"),
        libdeflater::DecompressionError::InsufficientSpace => damaged("a chunk is longer than it should be"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_decoder_gives_memory_back() {
        let mut decoder = Decoder::default();
        let mut out = vec![0; 1 << 16];
        decoder.unshuffle_bits(4, &vec![1; 1 << 16], &mut out).unwrap();
        let size = |decoder: &Decoder| decoder.sorted.capacity() + decoder.room.capacity();
        let before = size(&decoder);
        assert!(before > 0);
        decoder.shrink(before);
        assert_eq!(size(&decoder), before);
        decoder.shrink(0);
        assert_eq!(size(&decoder), 0);
    }
}
