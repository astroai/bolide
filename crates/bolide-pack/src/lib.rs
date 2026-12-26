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
#![deny(unsafe_code)]

pub mod bzip2;
#[allow(unsafe_code)]
pub mod deflate;
mod huffman;
#[allow(unsafe_code)]
pub mod wide;
