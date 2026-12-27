//! What a reader of any format needs, and nothing about any format.
//!
//! [`array`](mod@array) has memory for numbers that PyTorch, JAX and NumPy take over without a copy. [`pool`] has the
//! threads that all readers of a process share. [`file`](mod@file) reads files at an offset and knows when they have
//! changed, and [`files`] keeps those open that were used last, with what is known about them. [`slow`] asks for bytes
//! ahead of time where a disk or a network takes a while to answer, and [`direct`] reads long parts of files without
//! the copy that the system keeps. [`memory`] keeps what was freed for the next array, and [`stores`] writes large
//! results past the processor's caches. [`recent`] has what was unpacked last. [`rows`] shares the rows of arrays among
//! threads, [`padding`] gives things of different sizes the same room, and [`arrow`] has columns for libraries of tables.
//! [`numbers`] are those of somebody else that go into a file. [`publish`] gives a new file its name once it is
//! complete, and [`changing`] is about files that change in their place. [`steady`](mod@steady) reads a file again if
//! another program has written to it meanwhile, and [`lost`] knows those that a disk could not show. [`lock`] is a lock
//! that a child process can open. On Linux, there is also `between` for memory that goes to another process and comes
//! back. [`Error`] says what went wrong, and which exception that is in Python.
//!
//! With the feature `python` there is `python`, which hands arrays to other libraries and takes theirs. A crate for a
//! format has a function `register()` that adds its functions to a module, and so can go into any wheel.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
pub mod array;
pub mod arrow;
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
pub mod between;
#[allow(unsafe_code)]
pub mod changing;
#[allow(unsafe_code)]
mod clock;
#[allow(unsafe_code)]
pub mod copying;
#[allow(unsafe_code)]
pub mod direct;
mod error;
#[allow(unsafe_code)]
pub mod file;
#[allow(unsafe_code)]
pub mod files;
mod hash;
#[allow(unsafe_code)]
pub mod lock;
pub mod lost;
#[allow(unsafe_code)]
pub mod memory;
#[allow(unsafe_code)]
mod mounts;
pub mod numbers;
pub mod padding;
#[allow(unsafe_code)]
pub mod pool;
#[allow(unsafe_code)]
pub mod publish;
#[cfg(feature = "python")]
#[allow(unsafe_code)]
pub mod python;
pub mod recent;
#[allow(unsafe_code)]
mod room;
#[allow(unsafe_code)]
pub mod rows;
pub mod slow;
pub mod steady;
#[allow(unsafe_code)]
pub mod stores;

pub use array::{Array, DType, Element};
pub use error::{Error, Result};
pub use file::{File, Source, Version};
pub use numbers::Numbers;
