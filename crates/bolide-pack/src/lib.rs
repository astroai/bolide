//! Packs bytes for formats that hold numbers from measurements, such as FITS and HDF5.
//!
//! Libraries that were made for text and programs take a lot of time for such data. The packers here give about the same
//! sizes in a fraction of it, in particular for blocks of some KB, which is how these formats cut their data. What they
//! write is unpacked by any other program.
mod bzip2;
mod deflate;
mod huffman;

pub use bzip2::Bzip2;
pub use deflate::Deflate;
