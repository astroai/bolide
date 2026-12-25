//! The functions of CFITSIO that torchfits calls, without CFITSIO.
//!
//! `README.md` says what they have in common and where they differ. The modules here are safe Rust, and [`c`] is the
//! way in from C, with one function for each name in `include/fitsio.h`.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
pub mod c;
pub mod cards;
pub mod cells;
pub mod compressed;
pub mod decimal;
pub mod errors;
pub mod file;
pub mod formats;
pub mod header;
pub mod heap;
pub mod images;
pub mod keys;
pub mod names;
pub mod numbers;
pub mod open;
pub mod packed;
pub mod section;
pub mod status;
pub mod storage;
pub mod structure;
pub mod tables;

/// Brings its C interface, `bl_open` and so on, into the same library.
pub use bolide;
pub use errors::{Done, Fail, fail};
