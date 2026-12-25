//! What a reader of any format needs, and nothing about any format.
//!
//! [`array`] has memory for numbers that PyTorch, JAX and NumPy take over without a copy. [`pool`] has the threads that
//! all readers of a process share. [`file`] reads files at an offset and knows when they have changed. [`Error`] says
//! what went wrong, and which exception that is in Python.
//!
//! With the feature `python` there is `python`, which hands arrays to other libraries and takes theirs. A crate for a
//! format has a function `register()` that adds its functions to a module, and so can go into any wheel.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
pub mod array;
mod error;
#[allow(unsafe_code)]
pub mod file;
#[allow(unsafe_code)]
pub mod pool;
#[cfg(feature = "python")]
#[allow(unsafe_code)]
pub mod python;

pub use array::{Array, DType, Element};
pub use error::{Error, Result};
pub use file::{File, Source, Version};
