//! FITS files: headers, images and tables.
//!
//! [`names`] says which names of files are allowed and what they ask for. [`fits`] finds the HDUs of a file and
//! remembers them for as long as the file does not change. [`cut`] knows which packed files lack their end. [`guess`]
//! asks a disk for what the next file will need. [`cards`] turns a header into keywords, values and comments, and
//! [`about`] answers questions about an HDU. [`images`] reads pixels, which the crate `bolide` decodes, and [`stacks`]
//! those of many files at once. [`tables`] reads tables, [`writing`] makes files and changes them, [`checksums`] tells
//! whether they are as somebody wrote them, and [`compare`] whether two are the same.
//!
//! What a header means is decided in `bolide-compat`, which follows CFITSIO. Only for pixels, the crate `bolide` has a
//! small parser of its own, because it needs nothing else. It follows the same rules, and a test in
//! `tests/test_headers.py` compares both. With the feature `python`, there is `python::register`, which adds the
//! functions for Python to a module.
#![deny(unsafe_code)]

pub mod about;
pub mod cards;
pub mod checksums;
pub mod compare;
pub mod cut;
pub mod fits;
pub mod guess;
pub mod images;
pub mod names;
#[cfg(feature = "python")]
#[allow(unsafe_code)]
pub mod python;
mod skim;
pub mod stacks;
pub mod tables;
pub mod writing;

pub use fits::{Fits, Hdu, Held, Kind, Needs, Which};
