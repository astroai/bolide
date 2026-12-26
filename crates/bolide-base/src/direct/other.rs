//! Systems that do not say what their page cache has. All reads go through it here.

use std::convert::Infallible;
use std::fs::File;
use std::ops::Range;

use super::Way;
use crate::{Error, Result};

/// Whether the page cache has the page with this byte, if the system tells.
pub fn is_cached(_file: &File, _at: u64) -> Option<bool> {
    None
}

pub fn open(_file: &File) -> Option<File> {
    None
}

/// Bytes of a range of a file. There are none, because nobody has a [`Way`].
pub struct Loaded(Infallible);

impl Loaded {
    pub fn range(&self) -> &Range<u64> {
        match self.0 {}
    }

    pub fn bytes(&self) -> &[u8] {
        match self.0 {}
    }

    pub fn and_more(&self) -> &[u8] {
        match self.0 {}
    }

    pub fn room(&self) -> usize {
        match self.0 {}
    }
}

pub fn read_into(_way: &Way, _at: u64, _out: &mut [u8], _threads: usize, _work: impl Fn(&mut [u8])) -> Result<()> {
    unreachable!("nobody can open such a file")
}

pub fn read_each<T, E: From<Error>>(
    _way: &Way,
    _jobs: Vec<(T, Vec<Range<u64>>)>,
    _threads: usize,
    _work: impl Fn(T, Vec<Loaded>) -> Result<(), E>,
) -> Result<(), E> {
    unreachable!("nobody can open such a file")
}
