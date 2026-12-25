//! FITS files: headers, images and tables.
//!
//! [`names`] says which names of files are allowed and what they ask for. [`fits`] finds the HDUs of a file and
//! remembers them for as long as the file does not change. [`cards`] turns a header into keywords, values and comments,
//! and [`about`] answers questions about an HDU.
//!
//! What a header means is decided in `bolide-compat`, which follows CFITSIO. With the feature `python`, there is
//! `python::register`, which adds the functions for Python to a module.
#![deny(unsafe_code)]

pub mod about;
pub mod cards;
pub mod fits;
pub mod names;
#[cfg(feature = "python")]
#[allow(unsafe_code)]
pub mod python;

pub use fits::{Fits, Hdu, Kind};
