//! Packs and unpacks bytes for formats that hold numbers from measurements, such as FITS and HDF5.
//!
//! These formats cut their data into blocks of some KB up to some MB, and all bytes of a block are in memory. A library
//! for streams takes as long to get ready as such a block needs, and one that was made for text and programs looks for
//! repeats that noise does not have. The packers here give about the same sizes in a fraction of the time, and any other
//! program unpacks what they write.
//!
//! - [`deflate`] is DEFLATE, bare or inside of zlib or gzip.
//! - [`bzip2`] is BZIP2.
//! - [`wide`] lets work use the instructions that only some processors have.
//!
//! What is unpacked is untrusted. Damage gives an error, and nobody gets more bytes than they ask for.
//!
//! ```
//! use bolide_pack::deflate::{Packer, Wrapper, unpack};
//!
//! let bytes = [7; 1000];
//! let mut room = [0; 2000];
//! let size = Packer::default().pack(&bytes, Wrapper::Gzip, &mut room).expect("there is room");
//! let mut out = [0; 1000];
//! assert_eq!(unpack(&room[..size], Wrapper::Gzip, &mut out), Ok((size, 1000)));
//! assert_eq!(out, bytes);
//! ```
//!
//! `README.md` has more of them: many blocks at once, and a loop for wide registers.
#![deny(unsafe_code)]

pub mod bzip2;
#[allow(unsafe_code)]
pub mod deflate;
mod huffman;
#[allow(unsafe_code)]
pub mod wide;

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;
