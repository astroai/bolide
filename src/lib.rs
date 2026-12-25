//! The core of bolide: from a FITS image, compressed or not, to the pixels of any cutouts, as fast as the kernels
//! allow.
//!
//! Read the modules in this order: [`fits`] and [`layout`] understand the file, [`index`] remembers where decoding can
//! start, [`plan`] finds the cells that a request needs, and [`image`] carries the plan out. [`kernels`] is the border
//! to the code that decodes, and [`rice`] is the built-in decoder. [`tiles`] reads tiles that have no cells, with the
//! codecs [`plio`] and [`hcompress`], and [`numbers`] turns bytes into values. [`disk`] reads bytes, [`dither`] holds
//! the random numbers of dithered images, and `c_api` is the way in from C.
//!
//! Files and indexes are untrusted, so everything except [`kernels`] and `c_api` is safe Rust.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod c_api;
pub mod disk;
pub mod dither;
pub mod fits;
pub mod hcompress;
pub mod image;
pub mod index;
#[allow(unsafe_code)]
pub mod kernels;
pub mod layout;
pub mod numbers;
pub mod plan;
pub mod plio;
pub mod rice;
pub mod tiles;

pub use image::Image;

/// Why something could not be done.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The caller asked for something impossible.
    Argument(String),
    /// A file is missing or damaged, or holds something that is not supported.
    File(String),
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (Error::Argument(text) | Error::File(text)) = self;
        f.write_str(text)
    }
}

impl std::error::Error for Error {}

/// An [`Error::File`] with a formatted text.
macro_rules! file_error {
    ($($text:tt)*) => { $crate::Error::File(format!($($text)*)) };
}
pub(crate) use file_error;

/// FNV-1a, a checksum that notices every change of a single byte. Start with [`HASH_START`] and go on with the result.
pub(crate) fn hash(start: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(start, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}
pub(crate) const HASH_START: u64 = 0xcbf2_9ce4_8422_2325;
